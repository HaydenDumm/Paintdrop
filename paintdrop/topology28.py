"""Try local triangle pairing on an independent editable copy only.

Preserve point order. Never interpolate a rig, erase a split UV or replace
the artist's mesh. Preview performs the same dissolve and checks as commit.
"""
from uuid import uuid4
import bmesh
import bpy
import numpy as np
from mathutils import Vector

from .brush28 import _number, _vec


def _read(items, key, width=1, dtype='f'):
    data = np.empty(len(items)*width, dtype)
    items.foreach_get(key, data)
    return data.reshape(-1, width) if width > 1 else data


def stamp(obj):
    """Protect pairing inputs omitted from a clay-only review."""
    from . import live
    mesh=obj.data
    arrays=[_read(mesh.edges,'use_seam',1,'?'),_read(mesh.edges,'use_edge_sharp',1,'?')]
    for uv in mesh.uv_layers:
        arrays.extend([uv.name.encode(),_read(uv.uv,'vector',2)])
    for color in mesh.color_attributes:
        arrays.extend([color.name.encode(),_read(color.data,'color',4)])
    arrays.append(np.fromiter(((v.index,g.group,g.weight) for v in mesh.vertices
                               for g in v.groups),dtype='i4,i4,f4'))
    return live.digest(*arrays)


def _support(bm, center, radius, protected):
    """Keep only the surface island hit by the brush inside its sphere."""
    bm.verts.ensure_lookup_table()
    origin = Vector(center)
    start = min(bm.verts, key=lambda v: (v.co-origin).length_squared)
    mask = bm.verts.layers.float.get('.sculpt_mask')
    seen, region, stack = set(), set(), [start]
    while stack:
        v = stack.pop()
        if v in seen:
            continue
        seen.add(v)
        if (v.hide or v.index in protected or (mask and v[mask] > 0)
                or (v.co-origin).length > radius):
            continue
        region.add(v)
        stack.extend(e.other_vert(v) for e in v.link_edges if not e.hide)
    return region


def _quality(quad):
    """Refuse concave or near-collapsed corners, favor right angles."""
    sides = [quad[(k+1)%4]-quad[k] for k in range(4)]
    if min(s.length for s in sides) <= 1e-10:
        return None
    dirs = [s.normalized() for s in sides]
    normals = [dirs[k-1].cross(dirs[k]) for k in range(4)]
    worst = max(abs(dirs[k-1].dot(dirs[k])) for k in range(4))
    if worst > .8 or any(n.dot(normals[0]) <= 0 for n in normals):
        return None
    return worst


def _candidates(bm, region, center, radius):
    sets = bm.faces.layers.int.get('.sculpt_face_set')
    uv = list(bm.loops.layers.uv.values())
    colors = list(bm.loops.layers.color.values()) + list(bm.loops.layers.float_color.values())
    weighted = [bm.edges.layers.float.get(n) for n in ('crease_edge','bevel_weight_edge')]
    for edge in {e for v in region for e in v.link_edges}:
        if (not edge.is_manifold or not edge.is_contiguous or edge.hide or
                edge.seam or not edge.smooth or any(layer and edge[layer] for layer in weighted)):
            continue
        a,b = edge.link_faces
        if (a.hide or b.hide or len(a.verts) != 3 or len(b.verts) != 3 or
                a.material_index != b.material_index or a.smooth != b.smooth or
                (sets and a[sets] != b[sets]) or a.normal.dot(b.normal) < .966):
            continue
        corners = {v for face in (a,b) for v in face.verts}
        if len(corners) != 4 or not corners <= region:
            continue
        loops = [{l.vert: l for l in f.loops} for f in (a,b)]
        if any(tuple(loops[0][v][layer].uv) != tuple(loops[1][v][layer].uv)
               for layer in uv for v in edge.verts):
            continue
        if any(tuple(loops[0][v][layer]) != tuple(loops[1][v][layer])
               for layer in colors for v in edge.verts):
            continue
        p,q = edge.verts
        r,s = [next(v for v in f.verts if v not in edge.verts[:]) for f in (a,b)]
        quad = [p,r,q,s]
        score = _quality([v.co for v in quad])
        if score is None:
            continue
        # Distance resolves ties between equivalent pairs without preferring
        # a poor diagonal over a square quad in a triangulated grid.
        score += .1*((p.co+q.co)*.5-center).length / radius
        yield score, edge.index, edge, quad


def _pairs(bm, center, radius, protected, limit):
    region = _support(bm, center, radius, protected)
    chosen, used = [], set()
    keys = list(bm.verts.layers.shape.values())
    for _, _, edge, quad in sorted(_candidates(bm, region, Vector(center), radius)):
        if any(f in used for f in edge.link_faces):
            continue
        if any(_quality([v[layer] for v in quad]) is None for layer in keys):
            continue
        used.update(edge.link_faces)
        chosen.append(edge)
        if len(chosen) == limit:
            break
    if not chosen:
        raise ValueError('No safe adjacent triangle pairs in this unmasked region')
    return chosen


def _verify(obj, result, ids, pairs):
    source = obj.data
    n = len(source.vertices)
    if (len(result.vertices) != n or len(source.polygons)-len(result.polygons) != pairs
            or len(source.edges)-len(result.edges) != pairs
            or len(source.loops)-len(result.loops) != 2*pairs
            or not np.array_equal(_read(source.vertices,'co',3), _read(result.vertices,'co',3))):
        raise ValueError('Unexpected connectivity or point change')
    if (ids.min() < 0 or ids.max() >= len(source.loops) or
            not np.array_equal(_read(source.loops,'vertex_index',dtype='i')[ids],
                               _read(result.loops,'vertex_index',dtype='i'))):
        raise ValueError('Corner mapping changed')
    if set(source.uv_layers.keys()) != set(result.uv_layers.keys()):
        raise ValueError('UV layer count changed')
    for layer in source.uv_layers:
        if not np.array_equal(_read(layer.uv, 'vector', 2)[ids],
                              _read(result.uv_layers[layer.name].uv, 'vector', 2)):
            raise ValueError('UV transfer failed: ' + layer.name)
    for attr in source.color_attributes:
        out = result.color_attributes.get(attr.name)
        old = _read(attr.data,'color',4)
        if attr.domain == 'CORNER':
            old = old[ids]
        if out is None or not np.array_equal(old, _read(out.data,'color',4)):
            raise ValueError('Paint transfer failed: ' + attr.name)
    if '.sculpt_mask' in source.attributes:
        if '.sculpt_mask' not in result.attributes or not np.array_equal(
                _read(source.attributes['.sculpt_mask'].data,'value'),
                _read(result.attributes['.sculpt_mask'].data,'value')):
            raise ValueError('Sculpt mask changed')
    keys = source.shape_keys
    key_count = 0
    if keys:
        other = result.shape_keys
        if not other or keys == other or keys.key_blocks.keys() != other.key_blocks.keys():
            raise ValueError('Shape keys missing or shared')
        for a,b in zip(keys.key_blocks, other.key_blocks):
            if (a.relative_key.name != b.relative_key.name or a.value != b.value or
                    a.vertex_group != b.vertex_group or
                    not np.array_equal(_read(a.data,'co',3), _read(b.data,'co',3))):
                raise ValueError('Shape key transfer failed: ' + a.name)
        key_count = len(keys.key_blocks)
    if obj.vertex_groups:
        for a,b in zip(source.vertices, result.vertices):
            if ({i.group:i.weight for i in a.groups} != {i.group:i.weight for i in b.groups}):
                raise ValueError('Weight transfer failed')
    return dict(uv_layers=len(source.uv_layers), shape_keys=key_count,
                weight_layers=len(obj.vertex_groups), colors=len(source.color_attributes))


def _try_copy(obj, mesh, center, radius, protected, limit):
    # Record the old index on the temporary mesh. Corners can be reordered
    # by BMesh, and two duplicate corners disappear per removed diagonal.
    label = 'PD.corner.' + uuid4().hex
    attr = mesh.attributes.new(label, 'INT', 'CORNER')
    attr.data.foreach_set('value',np.arange(len(mesh.loops),dtype='i'))
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh, use_shape_key=False)
        bm.normal_update()
        chosen = _pairs(bm, center, radius, protected, limit)
        count = len(chosen)
        quads = [{v for f in e.link_faces for v in f.verts} for e in chosen]
        bmesh.ops.dissolve_edges(bm, edges=chosen, use_verts=False)
        for quad in quads:
            if not any(set(f.verts) == quad for f in next(iter(quad)).link_faces):
                raise ValueError('Patch would create a non-quad face')
        bm.to_mesh(mesh)
    finally:
        bm.free()
    ids = _read(mesh.attributes[label].data,'value',dtype='i')
    mesh.attributes.remove(mesh.attributes[label])
    if mesh.validate(clean_customdata=False):
        raise ValueError('Patch failed mesh validation')
    mesh.update()
    transfer = _verify(obj, mesh, ids, count)
    return dict(pairs=count, faces_before=len(obj.data.polygons),
                faces_after=len(mesh.polygons), transfer=transfer)


def patch(obj, design, confirmed=False):
    """Return a dry-run report, or link one verified copy hidden from view."""
    if (not obj or obj.type != 'MESH' or obj.mode != 'OBJECT' or obj.data.is_editmode
            or not len(obj.data.polygons)):
        raise ValueError('Choose a nonempty Object Mode mesh')
    if obj.data.has_custom_normals or any(m.type in {'MULTIRES','CLOTH','MESH_CACHE','MESH_SEQUENCE_CACHE'}
                                        for m in obj.modifiers):
        raise ValueError('Custom normals and topology-dependent caches are unsupported')
    if obj.data.shape_keys and not obj.data.shape_keys.use_relative:
        raise ValueError('Patch supports relative shape keys only')
    if not isinstance(design,dict) or design.keys()-{'center','radius','max_pairs','protected'}:
        raise ValueError('Expected center, radius and optional max_pairs, protected')
    center = _vec(design.get('center'),'center')
    radius = _number(design.get('radius'),'radius',1e-9,1e6)
    limit = design.get('max_pairs',8)
    if type(limit) is not int or not 1 <= limit <= 32:
        raise ValueError('Expected 1..32 pairs')
    protected = design.get('protected',[])
    if not isinstance(protected, list) or any(type(i) is not int or not 0 <= i < len(obj.data.vertices)
                                             for i in protected):
        raise ValueError('Invalid protected vertex indices')
    mesh = obj.data.copy()
    copy = None
    keep = False
    try:
        report = _try_copy(obj, mesh, center, radius, set(protected), limit)
        if confirmed is not True:
            return dict(state='ready', **report)
        copy = obj.copy()
        copy.data = mesh
        copy.name = 'PD | Quad trial | ' + obj.name
        mesh.name = copy.name
        copy['pd_guide_source'] = obj.name
        copy.hide_render = True
        bpy.context.scene.collection.objects.link(copy)
        copy.hide_set(True)
        keep = True
        return dict(state='applied', copy=copy.name, hidden=True, **report)
    finally:
        if not keep:
            if copy:
                bpy.data.objects.remove(copy,do_unlink=True)
            bpy.data.meshes.remove(mesh)
