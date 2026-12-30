"""One persona to a game GLB: masks, budget, pictures, weights, read-back.

Everything happens on copies in a scratch scene; the artist's objects,
materials and scene keep their names, modifiers and visibility.
"""
from pathlib import Path
import hashlib
import json
import re
import shutil
import struct
import time

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector, kdtree

METAL = 'Jewel_metal'
SEAM = .003        # metres on a 1.7 m figure
PAIRS = ('paint', 'normal', 'mask')


# ---------------------------------------------------------------- small help
def _co(mesh):
    a = np.empty(len(mesh.vertices)*3, 'f')
    mesh.vertices.foreach_get('co', a)
    return a.reshape(-1, 3)


def _tris(obj):
    obj.data.calc_loop_triangles()
    return len(obj.data.loop_triangles)


def _slug(text):
    return re.sub('[^A-Za-z0-9]+', '_', text.split(' | ')[0]).strip('_') or 'Part'


def _set(value, what):
    """A list of names, checked for the usual slip of passing one string."""
    if value is None:
        return set()
    if isinstance(value, str):
        return {value}
    if not isinstance(value, (list, tuple, set)):
        raise ValueError(f'Give {what} as a list of part names')
    return set(value)


class Stage:
    """Scratch scene plus a list of everything to delete afterwards."""
    def __init__(self):
        self.before = {k: {i.session_uid for i in getattr(bpy.data, k)}
                       for k in ('objects', 'meshes', 'materials', 'images', 'armatures',
                                 'shape_keys', 'node_groups', 'collections')}
        self.scene = bpy.data.scenes.new('PD export')
        self.layer = self.scene.view_layers[0]
        self.rig = None

    def add(self, obj):
        self.scene.collection.objects.link(obj)
        obj.hide_viewport = obj.hide_render = obj.hide_select = False
        return obj

    def context(self, active=None, selected=()):
        extra = {}
        if active:
            self.layer.update()
            for o in [o for o in self.layer.objects if o]:
                o.select_set(o in selected or o == active, view_layer=self.layer)
            self.layer.objects.active = active
            chosen = list(selected) or [active]
            extra = dict(active_object=active, object=active, selected_objects=chosen,
                         selected_editable_objects=chosen)
        return bpy.context.temp_override(scene=self.scene, view_layer=self.layer, **extra)

    def graph(self):
        self.layer.update()
        with self.context():
            return bpy.context.evaluated_depsgraph_get()

    def close(self):
        if self.rig:
            self.rig[0].pose_position = self.rig[1]
        bpy.data.scenes.remove(self.scene)
        for k in ('objects', 'meshes', 'armatures', 'materials', 'images', 'node_groups', 'collections'):
            data = getattr(bpy.data, k)
            for item in [i for i in data if i.session_uid not in self.before[k]]:
                data.remove(item)


# ------------------------------------------------------------- scope and copy
def _scope(design):
    if design.get('parts'):
        wanted = list(design['parts'])
        parts = [bpy.data.objects.get(n) for n in wanted]
        if None in parts:
            raise ValueError('Unknown part: ' + wanted[parts.index(None)])
    else:
        col = bpy.data.collections.get(design.get('collection') or '')
        if not col:
            raise ValueError('Name the persona collection')
        skip = _set(design.get('skip'), 'skip')
        parts = [o for o in col.all_objects if o.type in {'MESH', 'CURVE', 'SURFACE', 'FONT'}
                 and o.name not in skip]
    if not parts:
        raise ValueError('No parts to export')
    if design.get('rig'):
        rig = bpy.data.objects.get(design['rig'])
        if not rig or rig.type != 'ARMATURE':
            raise ValueError('Unknown rig')
    else:
        rigs = {m.object for o in parts for m in o.modifiers if m.type == 'ARMATURE' and m.object}
        rigs |= {o.parent for o in parts if o.parent and o.parent.type == 'ARMATURE'}
        if len(rigs) > 1:
            raise ValueError('Choose a rig by name')
        rig = rigs.pop() if rigs else None
    known = {o.name for o in parts}
    for field in ('keep', 'skin', 'names', 'roles', 'quality'):
        value = design.get(field)
        lost = set(value if isinstance(value, dict) else _set(value, field)) - known
        if lost:
            raise ValueError(f'{field}: unknown part ' + sorted(lost)[0])
    return parts, rig


def _masks(obj, design):
    """Names of the mask modifiers to use on this part; default is every one."""
    have = {m.name for m in obj.modifiers if m.type == 'MASK'}
    wish = design.get('masks')
    if isinstance(wish, dict):
        wish = wish.get(obj.name, [])
        if set(wish)-have:
            raise ValueError(f'{obj.name}: unknown mask ' + sorted(set(wish)-have)[0])
    return have if wish is None else have & set(wish)


def _cut(obj, mods):
    """Mask a mesh that has shape keys by deleting the points a Mask hides."""
    gone = np.zeros(len(obj.data.vertices), bool)
    for m in mods:
        group = obj.vertex_groups.get(m.vertex_group)
        if m.mode != 'VERTEX_GROUP' or not group:
            continue
        keep = np.zeros(len(gone), bool)
        for v in obj.data.vertices:
            keep[v.index] = any(g.group == group.index and g.weight > m.threshold for g in v.groups)
        gone |= keep if m.invert_vertex_group else ~keep
    if gone.any():
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.verts[i] for i in np.nonzero(gone)[0]], context='VERTS')
        bm.to_mesh(obj.data)
        bm.free()
    return int(gone.sum())


def _copies(stage, parts, rig, design, report):
    """Rest-pose copies around the rig's origin, masks on, solidify off."""
    if rig:
        stage.rig = (rig.data, rig.data.pose_position)
        rig.data.pose_position = 'REST'
    pending = []
    for o in parts:
        q = stage.add(o.copy())
        q.data = o.data.copy()
        q.animation_data_clear()
        on = _masks(o, design)
        keyed = o.type == 'MESH' and bool(o.data.shape_keys)
        used = []
        for m in q.modifiers:
            if m.type == 'MASK':
                m.show_viewport = m.name in on and not keyed
                used += [m] if m.name in on else []
            elif m.type in {'ARMATURE', 'SOLIDIFY'}:
                m.show_viewport = False
            elif keyed and m.show_viewport:
                report['warnings'].append(f'{o.name}: modifier {m.name} is not exported, the part has shape keys')
        if keyed:
            keys = q.data.shape_keys
            keys.animation_data_clear()
            for k in keys.key_blocks:
                k.value = 0
        if used:
            report['masks'][o.name] = [m.name for m in used]
        pending.append((o, q, keyed, used))
    graph = stage.graph()
    shift = Matrix.Translation(-rig.evaluated_get(graph).matrix_world.translation) if rig else Matrix()
    ready = []
    for o, q, keyed, used in pending:
        live = q.evaluated_get(graph)
        world = shift @ live.matrix_world
        mesh = None if keyed else bpy.data.meshes.new_from_object(live, preserve_all_data_layers=True, depsgraph=graph)
        ready.append((o, q, keyed, used, world, mesh))
    out = []
    for o, q, keyed, used, world, mesh in ready:
        mats = [s.material for s in o.material_slots]
        if keyed:
            _cut(q, used)
            mesh = q.data
        bone = q.parent_bone if q.parent and q.parent == rig and q.parent_type == 'BONE' else None
        groups = [g.name for g in q.vertex_groups]
        n = stage.add(bpy.data.objects.new('pdx', mesh))
        for g in groups:
            if g not in n.vertex_groups:
                n.vertex_groups.new(name=g)
        mesh.transform(world, shape_keys=True)
        if world.determinant() < 0:
            mesh.flip_normals()
        bpy.data.objects.remove(q)
        if not len(mesh.polygons):
            report['warnings'].append(o.name + ': nothing left after the masks, skipped')
            continue
        if bone:
            n.vertex_groups.clear()
            n.vertex_groups.new(name=bone).add(list(range(len(mesh.vertices))), 1, 'REPLACE')
        out.append(dict(obj=n, part=o.name, keyed=keyed, mats=mats or [None], full=_tris(n)))
    if not out:
        raise ValueError('Nothing visible to export')
    return out


# ------------------------------------------------------------ open borders
def _border(mesh):
    """Truly open edges as point pairs; split points at one place count as one."""
    co = _co(mesh)
    if not len(mesh.edges):
        return np.zeros((0, 2), 'i'), co, False
    _, weld = np.unique(np.round(co/1e-5).astype(np.int64), axis=0, return_inverse=True)
    weld = weld.ravel()
    e = np.empty(len(mesh.edges)*2, 'i')
    mesh.edges.foreach_get('vertices', e)
    e = e.reshape(-1, 2)
    li = np.empty(len(mesh.loops), 'i')
    mesh.loops.foreach_get('edge_index', li)
    count = np.bincount(li, minlength=len(e))
    pair = np.sort(weld[e], axis=1).astype(np.int64)
    _, inv = np.unique(pair[:, 0]*(len(co)+1)+pair[:, 1], return_inverse=True)
    total = np.bincount(inv.ravel(), weights=count)[inv.ravel()]
    raw = count == 1
    border = raw & (total == 1)
    return e[border], co, bool((raw & ~border).any())


def _line(border, co):
    if not len(border):
        return np.zeros((0, 3))
    a, b = co[border[:, 0]], co[border[:, 1]]
    return np.concatenate([a+(b-a)*t for t in np.linspace(0, 1, 7)])


def _tree(points):
    tree = kdtree.KDTree(max(1, len(points)))
    for i, p in enumerate(points):
        tree.insert(p, i)
    tree.balance()
    return tree


def _far(points, tree):
    return np.array([tree.find(p)[2] for p in points]) if len(points) else np.zeros(0)


def _weld(mesh):
    """Close split points (imported meshes) so reducing cannot tear them apart."""
    bm = bmesh.new()
    bm.from_mesh(mesh)
    edge = [v for v in bm.verts if v.is_boundary]
    marked = {tuple(np.round(v.co, 5)) for v in edge}
    bmesh.ops.remove_doubles(bm, verts=edge, dist=1e-5)
    for e in bm.edges:
        if len(e.link_faces) == 2 and e.calc_face_angle(0) > .8 and all(
                tuple(np.round(v.co, 5)) in marked for v in e.verts):
            e.smooth = False
    bm.to_mesh(mesh)
    bm.free()


def _reduce(stage, items, design, budget, report):
    keep = _set(design.get('keep'), 'keep')
    quality = design.get('quality', {})
    total = sum(_tris(i['obj']) for i in items)
    report['triangles_before'] = total
    if total <= budget:
        return
    free = [i for i in items if not i['keyed'] and i['part'] not in keep and _tris(i['obj']) >= 300]
    fixed = total-sum(_tris(i['obj']) for i in free)
    if fixed >= budget or not free:
        raise ValueError(f'Kept parts alone need {fixed} triangles; raise the budget or keep fewer')
    tall = max(_co(i['obj'].data)[:, 2].max() for i in items)-min(_co(i['obj'].data)[:, 2].min() for i in items)
    tol = SEAM*max(.05, float(tall)/1.7)
    lines = []
    for i in items:
        border, co, split = _border(i['obj'].data)
        if split and i in free:
            _weld(i['obj'].data)
            border, co, _ = _border(i['obj'].data)
        lines.append((border, co, _line(border, co)))
    for i in free:
        at = items.index(i)
        border, co, _ = lines[at]
        others = [l[2] for j, l in enumerate(lines) if j != at and len(l[2])]
        hem = np.unique(border)
        seam = np.zeros(0, 'i')
        if len(hem) and others:
            seam = hem[_far(co[hem], _tree(np.concatenate(others))) < tol]
        i.update(hem=hem, seam=seam, full_mesh=i['obj'].data, filled=[0, 0],
                 tree=_tree(lines[at][2]) if len(hem) else None)
    start = {id(i): _tris(i['obj']) for i in free}
    ratio = (budget-fixed)/sum(start[id(i)]*quality.get(i['part'], 1) for i in free)
    for attempt in range(6):
        for i in free:
            _collapse(stage, i, min(1, ratio*quality.get(i['part'], 1)), hems=attempt < 2)
            i['filled'] = _patch(i['obj'].data, i['tree'], tol)
        now = sum(_tris(i['obj']) for i in free)
        if now+fixed <= budget:
            break
        ratio *= max(.2, .98*(budget-fixed)/now)
    report['reduced'] = {i['part']: [start[id(i)], _tris(i['obj'])] for i in free}
    if now+fixed > budget:
        report['warnings'].append(f'{now+fixed} triangles are over the budget of {budget}')
    for i in free:
        old = i['full_mesh']
        before = lines[items.index(i)]
        border, co, _ = _border(i['obj'].data)
        line = _line(border, co)
        entry = dict(edges=[len(before[0]), len(border)], seam_points=len(i['seam']), seam_mm=0., hem_mm=0., new_mm=0.)
        if len(before[2]) and not len(line):
            entry['hem_mm'] = 999.
        elif len(line):
            tree = _tree(line)
            if len(i['seam']):
                entry['seam_mm'] = round(float(_far(before[1][i['seam']], tree).max())*1000, 3)
            entry['hem_mm'] = round(float(_far(before[2], tree).max())*1000, 2) if len(before[2]) else 0.
            entry['new_mm'] = round(float(_far(line, _tree(before[2])).max())*1000, 2) if len(before[2]) else 999.
        entry['filled'], entry['dropped'] = i['filled']
        report['borders'][i['part']] = entry
        if entry['seam_mm'] > .05:
            report['warnings'].append(f"{i['part']}: a seam moved {entry['seam_mm']} mm")
        if max(entry['hem_mm'], entry['new_mm']) > 5*tol/SEAM:
            report['warnings'].append(f"{i['part']}: an open border changed by {max(entry['hem_mm'], entry['new_mm'])} mm")
        if old != i['obj'].data:
            bpy.data.meshes.remove(old)


def _patch(mesh, tree, tol):
    """Fill small holes the reduction tore away from every old border, and
    drop lone or fin triangles left where thin cloth collapsed. Returns [filled, dropped]."""
    border, co, _ = _border(mesh)
    if not len(border):
        return [0, 0]
    far = np.ones(len(border), bool)
    if tree:
        far = np.minimum(_far(co[border[:, 0]], tree), _far(co[border[:, 1]], tree)) > tol
    if not far.any():
        return [0, 0]
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()
    edges = [e for e in (bm.edges.get((bm.verts[a], bm.verts[b])) for a, b in border[far]) if e]
    loose = set(edges)
    lone = [f for f in {f for e in edges for f in e.link_faces} if all(e in loose or len(e.link_faces) > 2 for e in f.edges)]
    bmesh.ops.delete(bm, geom=lone, context='FACES')
    edges = [e for e in edges if e.is_valid]
    new = bmesh.ops.holes_fill(bm, edges=edges, sides=12)['faces']
    new = bmesh.ops.triangulate(bm, faces=new)['faces'] if new else []
    fresh = set(new)
    for f in new:
        beside = next((g for e in f.edges for g in e.link_faces if g not in fresh), None)
        if beside:
            f.material_index, f.smooth = beside.material_index, beside.smooth
        for loop in f.loops:        # pictures and colours follow the old corner
            old = next((l for l in loop.vert.link_loops if l.face not in fresh), None)
            if old:
                loop.copy_from(old)
    bm.to_mesh(mesh)
    bm.free()
    return [len(new), len(lone)]


def _collapse(stage, item, ratio, hems):
    obj, mesh = item['obj'], item['full_mesh']
    obj.data = mesh
    if ratio >= .999:
        return
    lock = np.zeros(len(mesh.vertices), bool)
    lock[item['seam']] = True
    # One extra ring: no edge at a seam point can collapse, so it cannot move.
    e = np.empty(len(mesh.edges)*2, 'i')
    mesh.edges.foreach_get('vertices', e)
    e = e.reshape(-1, 2)
    lock[e[lock[e].any(1)].ravel()] = True
    if hems:
        lock[item['hem']] = True
    m = obj.modifiers.new('PD reduce', 'DECIMATE')
    m.ratio, m.use_collapse_triangulate = ratio, True
    group = None
    if lock.any():
        group = obj.vertex_groups.new(name='PD free')
        group.add(np.nonzero(~lock)[0].tolist(), 1, 'REPLACE')
        m.vertex_group, m.vertex_group_factor = group.name, 1000
    graph = stage.graph()
    small = bpy.data.meshes.new_from_object(obj.evaluated_get(graph), preserve_all_data_layers=True, depsgraph=graph)
    obj.modifiers.remove(m)
    if group:                       # groups live on the mesh: drop it from both
        obj.vertex_groups.remove(group)
    obj.data = small
    spare = obj.vertex_groups.get('PD free')
    if spare:
        obj.vertex_groups.remove(spare)


# --------------------------------------------------- pictures by their links
def _shader(mat):
    if not mat or not mat.node_tree:
        return None
    outs = [n for n in mat.node_tree.nodes if n.type == 'OUTPUT_MATERIAL']
    queue = [n for n in sorted(outs, key=lambda n: not n.is_active_output)][:1]
    seen = set()
    while queue:
        n = queue.pop(0)
        if n.type == 'BSDF_PRINCIPLED':
            return n
        for s in n.inputs:
            for l in s.links:
                if l.from_node.as_pointer() not in seen:
                    seen.add(l.from_node.as_pointer())
                    queue.append(l.from_node)
    return None


def _trace(socket, outer=()):
    """What feeds a socket: dict(kind, image, channel, node, plain).

    plain=True means the picture arrives unchanged. Names never matter.
    """
    if not socket.is_linked:
        return dict(kind='value')
    link = socket.links[0]
    n, out = link.from_node, link.from_socket
    if n.type == 'REROUTE':
        return _trace(n.inputs[0], outer)
    if n.type == 'TEX_IMAGE':
        if not n.image:
            return dict(kind='other', plain=False)
        mapped = n.inputs['Vector'].is_linked and n.inputs['Vector'].links[0].from_node
        uv = mapped.uv_map if mapped and mapped.type == 'UVMAP' else None
        straight = not mapped or mapped.type == 'UVMAP' or (
            mapped.type == 'TEX_COORD' and n.inputs['Vector'].links[0].from_socket.name == 'UV')
        return dict(kind='image', image=n.image, channel=3 if out.name == 'Alpha' else None,
                    node=n, plain=straight, uv=uv)
    if n.type in {'VERTEX_COLOR', 'ATTRIBUTE'}:
        name = n.layer_name if n.type == 'VERTEX_COLOR' else n.attribute_name
        return dict(kind='points', name=name, plain=out.name == 'Color')
    if n.type == 'NORMAL_MAP':
        found = _trace(n.inputs['Color'], outer)
        if not n.inputs['Strength'].is_linked:
            found['strength'] = float(n.inputs['Strength'].default_value)
        return found
    if n.type == 'BUMP':
        found = _trace(n.inputs['Normal'], outer)
        found['bump'] = True
        return found
    if n.type in {'SEPARATE_COLOR', 'SEPRGB'}:
        found = _trace(n.inputs[0], outer)
        if found['kind'] == 'image':
            found['channel'] = [s.identifier for s in n.outputs].index(out.identifier)
        return found
    if n.type == 'GROUP' and n.node_tree:
        inside = next((x for x in n.node_tree.nodes if x.type == 'GROUP_OUTPUT' and x.is_active_output), None)
        target = inside and next((s for s in inside.inputs if s.identifier == out.identifier), None)
        return _trace(target, outer+(n,)) if target else dict(kind='other', plain=False)
    if n.type == 'GROUP_INPUT' and outer:
        source = next((s for s in outer[-1].inputs if s.identifier == out.identifier), None)
        return _trace(source, outer[:-1]) if source else dict(kind='other', plain=False)
    # Anything else changes the value; still report the picture behind it,
    # taking blend factors last.
    best = dict(kind='other')
    for s in sorted(n.inputs, key=lambda s: s.name in {'Fac', 'Factor'}):
        if s.is_linked and s.enabled:
            found = _trace(s, outer)
            if found['kind'] == 'image' or best['kind'] == 'other':
                best = found
            if found['kind'] == 'image':
                break
    return dict(best, plain=False)


def _look(mat):
    """The roles of one material."""
    bsdf = _shader(mat)
    if not bsdf:
        colour = list(mat.diffuse_color[:3]) if mat else [.8, .8, .8]
        return dict(base=dict(kind='value'), colour=colour, metal=float(mat.metallic) if mat else 0.,
                    rough=float(mat.roughness) if mat else .5, inputs={})
    inputs = {k: _trace(bsdf.inputs[k]) for k in ('Normal', 'Roughness', 'Metallic', 'Alpha')}
    for n in mat.node_tree.nodes:
        if n.type == 'GROUP':
            occlusion = n.inputs.get('Occlusion')
            if occlusion and occlusion.is_linked:
                inputs['Occlusion'] = _trace(occlusion)
    return dict(base=_trace(bsdf.inputs['Base Color']), colour=list(bsdf.inputs['Base Color'].default_value[:3]),
                metal=float(bsdf.inputs['Metallic'].default_value),
                rough=float(bsdf.inputs['Roughness'].default_value), inputs=inputs)


def _srgb(c):
    c = np.clip(np.asarray(c, 'f'), 0, 1)
    return np.where(c <= .0031308, c*12.92, 1.055*c**(1/2.4)-.055)


def _pixels(image, limit):
    """RGBA rows as stored in the picture, no larger than the limit."""
    w, h = image.size
    if not w or not h:
        return None
    q = image
    if max(w, h) > limit:
        q = image.copy()
        q.scale(max(1, round(w*limit/max(w, h))), max(1, round(h*limit/max(w, h))))
    p = np.empty(q.size[0]*q.size[1]*4, 'f')
    q.pixels.foreach_get(p)
    p = p.reshape(q.size[1], q.size[0], 4)
    if image.is_float and image.colorspace_settings.name != 'Non-Color':
        p[..., :3] = _srgb(p[..., :3])
    if q is not image:
        bpy.data.images.remove(q)
    return p


def _fit(p, shape):
    """Nearest rows and columns, only to stack channels of unlike pictures."""
    if p.shape[:2] == shape:
        return p
    y = (np.arange(shape[0])+.5)*p.shape[0]/shape[0]
    x = (np.arange(shape[1])+.5)*p.shape[1]/shape[1]
    return p[y.astype(int)[:, None], x.astype(int)]


def _save(p, path, colour=False):
    h, w = p.shape[:2]
    im = bpy.data.images.new(path.stem, w, h, alpha=True)
    im.colorspace_settings.name = 'sRGB' if colour else 'Non-Color'
    im.alpha_mode = 'CHANNEL_PACKED'
    im.pixels.foreach_set(np.ascontiguousarray(np.clip(p, 0, 1), 'f').ravel())
    im.filepath_raw = str(path)
    im.file_format = 'PNG'
    im.save()
    bpy.data.images.remove(im)


def _limits(design, part):
    sizes = design.get('sizes', {})
    if isinstance(sizes, int):
        sizes = dict(paint=sizes, normal=sizes, mask=sizes)
    own = sizes.get('parts', {}).get(part)
    result = [int(own or sizes.get(k, d)) for k, d in zip(PAIRS, (2048, 1024, 1024))]
    if min(result) < 4 or max(result) > 8192:
        raise ValueError('Use picture sizes from 4 to 8192')
    return result


def _pictures(look, baked, role, toon, limits, stem, part, warn):
    """Write paint, normal and mask; returns [names, uses alpha]."""
    inputs = look['inputs']
    p = _pixels(baked or look['base'].get('image'), limits[0]) if baked or look['base'].get('image') else None
    if p is None:
        if look['base']['kind'] == 'image':
            warn(f'{part}: the colour picture cannot be read, a plain colour is used')
        p = np.ones((16, 16, 4), 'f')
        p[..., :3] = _srgb(look['colour'])
    alpha = inputs.get('Alpha', dict(kind='value'))
    clear = False
    if alpha['kind'] == 'image' and alpha.get('plain'):
        a = _pixels(alpha['image'], limits[0])
        if a is not None:
            a = _fit(a, p.shape[:2])
            p = p.copy()
            p[..., 3] = a[..., 3 if alpha['channel'] is None and alpha['image'] == look['base'].get('image')
                          else alpha['channel'] or 0]
            clear = bool(p[..., 3].min() < .99)
    else:
        p = p.copy()
        p[..., 3] = 1
        if alpha['kind'] != 'value':
            warn(part + ': transparency is not a plain picture and is left out')
    _save(p, stem.with_name(stem.name+'_paint.png'), True)
    normal = inputs.get('Normal', dict(kind='value'))
    n = _pixels(normal['image'], limits[1]) if normal['kind'] == 'image' else None
    if normal.get('bump') or normal['kind'] not in {'image', 'value'}:
        warn(part + ': bump or computed normals are left out')
    if n is None:
        n = np.tile(np.array([.5, .5, 1, 1], 'f'), (16, 16, 1))
    else:
        strength = normal.get('strength', 1)
        if abs(strength-1) > 1e-3:
            v = n[..., :3]*2-1
            v[..., :2] *= strength
            v /= np.maximum(np.linalg.norm(v, axis=2, keepdims=True), 1e-6)
            n[..., :3] = v*.5+.5
        n[..., 3] = 1
    _save(n, stem.with_name(stem.name+'_normal.png'))
    layers, sources = {}, {}
    for key, input_name, default in (('rough', 'Roughness', look['rough']), ('metal', 'Metallic', look['metal']),
                                     ('ao', 'Occlusion', 1.)):
        found = inputs.get(input_name, dict(kind='value'))
        q = _pixels(found['image'], limits[2]) if found['kind'] == 'image' else None
        if q is not None:
            sources[key] = (found['image'], found.get('channel') or 0)
            layers[key] = q[..., found.get('channel') or 0]
            if not found.get('plain'):
                warn(f'{part}: {input_name.lower()} is changed by nodes, the plain picture is exported')
        else:
            layers[key] = np.full((1, 1), default, 'f')
            if found['kind'] not in {'value', 'image'}:
                warn(f'{part}: {input_name.lower()} is computed by nodes, {default:.2f} is exported')
    r, m = sources.get('rough'), sources.get('metal')
    if 'ao' not in sources and r and m and r[0] == m[0] and (r[1], m[1]) == (1, 2):
        layers['ao'] = _pixels(r[0], limits[2])[..., 0]   # the usual packed ORM order
    shape = max((l.shape for l in layers.values()), key=lambda s: s[0]*s[1])
    if shape == (1, 1):
        shape = (16, 16)
    rough, metal, ao = (_fit(layers[k], shape) for k in ('rough', 'metal', 'ao'))
    one = np.ones(shape, 'f')
    if toon:
        mask = np.dstack([one*(role in {'skin', 'face'}), one*(role == 'hair'), np.minimum(metal, .9), .35+.65*ao])
    else:
        mask = np.dstack([ao, rough, metal, one])
    _save(mask, stem.with_name(stem.name+'_mask.png'))
    return clear


def _usable(mesh):
    """A UV map that really spreads the faces, not all points on one spot."""
    if not mesh.uv_layers:
        return False
    layer = next((u for u in mesh.uv_layers if u.active_render), mesh.uv_layers[0])
    uv = np.empty(len(mesh.loops)*2, 'f')
    layer.data.foreach_get('uv', uv)
    uv = uv.reshape(-1, 2)
    mesh.calc_loop_triangles()
    t = np.empty(len(mesh.loop_triangles)*3, 'i')
    mesh.loop_triangles.foreach_get('loops', t)
    a, b, c = uv[t.reshape(-1, 3)].transpose(1, 0, 2)
    area = np.abs((b-a)[:, 0]*(c-a)[:, 1]-(b-a)[:, 1]*(c-a)[:, 0])
    # Many faces stacked on the whole picture cannot hold a bake either.
    return bool((area > 1e-10).mean() > .5 and area.sum()/2 < 4)


def _unwrap(stage, obj):
    mesh = obj.data
    if not _usable(mesh):
        while mesh.uv_layers:
            mesh.uv_layers.remove(mesh.uv_layers[0])
        mesh.uv_layers.new(name='UVMap')
        with stage.context(obj):
            bpy.ops.object.mode_set(mode='EDIT')
            bpy.ops.mesh.select_all(action='SELECT')
            bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=.01)
            bpy.ops.object.mode_set(mode='OBJECT')


def _bake(stage, obj, mat, size, points=False):
    """Flat colour of a node material into a picture (or the points), one Cycles sample."""
    image = bpy.data.images.new('pdx bake', size, size)
    image.colorspace_settings.name = 'sRGB'
    copy = mat.copy()
    bsdf = _shader(copy)
    if not bsdf:
        raise ValueError(obj.name+': its material has no Principled shader to bake')
    tree = copy.node_tree
    for name in ('Metallic', 'Transmission Weight', 'Subsurface Weight', 'Alpha', 'Coat Weight', 'Sheen Weight'):
        s = bsdf.inputs.get(name)       # metal or glass has no diffuse colour
        if s:
            for l in list(s.links):
                tree.links.remove(l)
            s.default_value = 1 if name == 'Alpha' else 0
    node = tree.nodes.new('ShaderNodeTexImage')
    node.image = image
    for n in tree.nodes:
        n.select = n == node
    tree.nodes.active = node
    mesh = obj.data
    mesh.materials.clear()
    mesh.materials.append(copy)
    mesh.polygons.foreach_set('material_index', np.zeros(len(mesh.polygons), 'i'))
    scene = stage.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.samples, scene.cycles.device = 1, 'CPU'
    if points:
        layer = mesh.color_attributes.new(name='PD bake', type='FLOAT_COLOR', domain='CORNER')
        mesh.color_attributes.active_color = layer
    with stage.context(obj):
        status = bpy.ops.object.bake(type='DIFFUSE', pass_filter={'COLOR'}, use_clear=True,
                                     margin=12, margin_type='EXTEND',
                                     target='VERTEX_COLORS' if points else 'IMAGE_TEXTURES')
    if 'FINISHED' not in status:
        raise ValueError('Baking the colour failed')
    if points:
        return mesh.color_attributes.active_color.name
    return image


# --------------------------------------------------- split by kind of surface
def _only(stage, obj, slots):
    r = stage.add(obj.copy())
    r.data = obj.data.copy()
    bm = bmesh.new()
    bm.from_mesh(r.data)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.material_index not in slots], context='FACES')
    bm.to_mesh(r.data)
    bm.free()
    return r


def _split(stage, items, design, report):
    """One entry per node: textured surface or plain colour."""
    skin = _set(design.get('skin'), 'skin')
    roles = design.get('roles', {})
    looks, out = {}, []
    for i in items:
        obj, mats = i['obj'], i['mats']
        index = np.empty(len(obj.data.polygons), 'i')
        obj.data.polygons.foreach_get('material_index', index)
        groups = {}
        for s in np.unique(index):
            mat = mats[min(int(s), len(mats)-1)]
            groups.setdefault(mat.name_full if mat else '', (mat, []))[1].append(int(s))
        role = roles.get(i['part']) or ('face' if i['keyed'] else 'skin' if i['part'] in skin else 'cloth')
        for name, (mat, slots) in groups.items():
            look = looks.setdefault(name, _look(mat))
            base = look['base']
            part = _only(stage, obj, slots) if len(groups) > 1 else obj
            flat = _usable(part.data)
            # Skin gets a picture; other node colours go to the points, which
            # is lighter and lets small metal parts merge.
            textured = (base['kind'] == 'image' and (base['plain'] or flat) or role == 'skin'
                        or role == 'face' and flat and (base['kind'] != 'value' or len(groups) == 1))
            if base['kind'] == 'image' and not textured:
                report['warnings'].append(i['part']+': its changed picture is stored on the points, the UV map overlaps')
            out.append(dict(i, obj=part, mat=mat, look=look, role=role, textured=textured,
                            bake=base['kind'] != 'value' and not (base.get('plain') and
                                                                 (base['kind'] == 'image' or not textured))))
        if len(groups) > 1:
            bpy.data.objects.remove(obj)
    if design.get('bake') is False:
        for i in out:
            if i['bake']:
                i['bake'] = False
                report['warnings'].append(i['part']+': its node colours need a bake, which is switched off')
    return out


def _uv(obj, name, warn, part):
    layers = obj.data.uv_layers
    if not layers:
        layers.new(name='UVMap')
        return
    if name and name not in layers:
        warn(f'{part}: UV map {name} is missing')
    keep = name if name and name in layers else next((u.name for u in layers if u.active_render), layers[0].name)
    for other in [u.name for u in layers if u.name != keep]:
        layers.remove(layers[other])
    layers[0].name = 'UVMap'


def _colours(obj, values, domain='POINT'):
    """Replace every colour attribute by one called Col."""
    mesh = obj.data
    n = len(mesh.vertices) if domain == 'POINT' else len(mesh.loops)
    values = np.ascontiguousarray(np.broadcast_to(np.asarray(values, 'f'), (n, 4)))
    while len(mesh.color_attributes):
        mesh.color_attributes.remove(mesh.color_attributes[0])
    a = mesh.color_attributes.new('Col', 'FLOAT_COLOR', domain)
    a.data.foreach_set('color', values.ravel())
    mesh.color_attributes.active_color = a


def _plain(item, toon, warn):
    look, obj = item['look'], item['obj']
    rgb = np.tile(np.asarray(look['colour'], 'f'), (len(obj.data.loops), 1))
    source = item['points'] or look['base'].get('name')
    if source or look['base']['kind'] == 'points':
        a = obj.data.color_attributes.get(source or '') or obj.data.color_attributes.active_color
        if a:
            c = np.empty(len(a.data)*4, 'f')
            a.data.foreach_get('color', c)
            c = c.reshape(-1, 4)[:, :3]
            if a.domain == 'POINT':
                li = np.empty(len(obj.data.loops), 'i')
                obj.data.loops.foreach_get('vertex_index', li)
                c = c[li]
            rgb = c
        else:
            warn(item['part']+': its colour attribute is missing, the plain colour is used')
    metal = look['metal'] > .4 or look['inputs'].get('Metallic', {}).get('kind') == 'image'
    rgb = np.clip(rgb, 0, 1)
    _colours(obj, np.c_[np.sqrt(rgb) if toon else rgb, np.full(len(rgb), float(metal))], 'CORNER')
    return metal


# --------------------------------------------------------- rig and weights
def _skeleton(stage, rig, design, report):
    """Rest rig around its origin with only the bones the game knows."""
    ar = stage.add(bpy.data.objects.new('pdx rig', rig.data.copy()))
    turn = rig.matrix_world.copy()
    turn.translation = 0, 0, 0
    ar.data.transform(turn)
    ar.data.pose_position = 'REST'
    parent = {b.name: b.parent.name if b.parent else None for b in rig.data.bones}
    game = {}
    if design.get('skeleton'):
        source = design['skeleton']
        source = source if isinstance(source, dict) else json.loads(Path(source).read_text(encoding='utf-8'))
        game = {b['name']: b for b in source.get('bones', [])}
        if not game:
            raise ValueError('The skeleton file lists no bones')
    known = set(parent) & set(game) if game else set(parent)
    if not known:
        raise ValueError('The rig shares no bone name with the skeleton')
    root = next((b for b in parent if b in known), None)
    fold = {}
    for b in parent:
        q = b
        while q and q not in known:
            q = parent[q]
        fold[b] = q or root
    folded = [b for b in parent if fold[b] != b]
    if folded:
        with stage.context(ar):
            bpy.ops.object.mode_set(mode='EDIT')
            edit = ar.data.edit_bones
            for b in edit:
                if b.name in known and b.parent and b.parent.name not in known:
                    up = parent[b.name]
                    while up and up not in known:
                        up = parent[up]
                    b.use_connect = False
                    b.parent = edit.get(up) if up else None
            for b in [b for b in edit if b.name not in known]:
                edit.remove(b)
            bpy.ops.object.mode_set(mode='OBJECT')
    report['bones'] = dict(rig=len(parent), exported=len(known), folded=folded[:30])
    if game:
        missing = sorted(set(game)-set(parent))
        off = {}
        for b in ar.data.bones:
            pos = game[b.name].get('pos')
            if pos and len(pos) == 3:
                off[b.name] = (b.head_local-Vector((pos[0], -pos[2], pos[1]))).length*1000
        moved = sorted(((round(v, 1), k) for k, v in off.items() if v > 5), reverse=True)
        report['bones'].update(missing=missing[:30], moved_mm=[[k, v] for v, k in moved[:5]])
        if missing:
            report['warnings'].append(f'{len(missing)} game bones are missing in the rig, first {missing[0]}')
        if moved:
            report['warnings'].append(f'{len(moved)} bones sit more than 5 mm off the game skeleton, most {moved[0][1]}')
        wrong = [b.name for b in ar.data.bones if 'parent' in game[b.name] and
                 (game[b.name]['parent'] or None) != (b.parent.name if b.parent else None)
                 and not isinstance(game[b.name]['parent'], int)]
        if wrong:
            report['warnings'].append(f'{len(wrong)} bones have another parent in the game, first {wrong[0]}')
    return ar, fold, root


def _weights(obj, part, fold, root, report):
    """Fold, keep the four strongest, normalise; bare points copy a neighbour."""
    names = [g.name for g in obj.vertex_groups]
    table, bare = [], []
    for v in obj.data.vertices:
        w = {}
        for g in v.groups:
            bone = fold.get(names[g.group]) if g.group < len(names) and g.weight > 0 else None
            if bone:
                w[bone] = w.get(bone, 0)+g.weight
        top = sorted(w.items(), key=lambda t: (-t[1], t[0]))[:4]
        total = sum(x for _, x in top)
        if total <= 1e-8:
            bare.append(v.index)
        table.append([(k, x/total) for k, x in top] if total > 1e-8 else None)
    if bare:
        good = [i for i, t in enumerate(table) if t]
        if good:
            tree = kdtree.KDTree(len(good))
            for i in good:
                tree.insert(obj.data.vertices[i].co, i)
            tree.balance()
        for i in bare:
            table[i] = table[tree.find(obj.data.vertices[i].co)[1]] if good else [(root, 1.)]
        report['warnings'].append(f'{part}: {len(bare)} points had no bone weight, ' +
                                  ('taken from their neighbours' if good else f'all put on {root}'))
    obj.vertex_groups.clear()
    groups = {}
    for i, row in enumerate(table):
        for bone, w in row:
            if bone not in groups:
                groups[bone] = obj.vertex_groups.new(name=bone)
            groups[bone].add([i], w, 'REPLACE')


# ------------------------------------------------------------ GLB in and out
def _read(path):
    data = path.read_bytes()
    if data[:4] != b'glTF':
        raise ValueError('Not a GLB file')
    size = struct.unpack_from('<I', data, 12)[0]
    return json.loads(data[20:20+size]), data[20+size:]


def _rename(path, names, clear):
    """Give scratch nodes their game names without touching the artist's."""
    doc, rest = _read(path)
    for n in doc.get('nodes', []):
        old = n.get('name')
        if old in names:
            n['name'] = names[old]
            if 'mesh' in n:
                doc['meshes'][n['mesh']]['name'] = names[old]
    for s in doc.get('skins', []):
        s['name'] = names.get(s.get('name'), s.get('name'))
    for m in doc.get('materials', []):
        name = names.get(m.get('name'), m.get('name'))
        if m.get('name') in clear:
            m.update(alphaMode='MASK', alphaCutoff=.5)
        else:
            m.pop('alphaMode', None)
        packed = m.get('pbrMetallicRoughness', {}).get('metallicRoughnessTexture')
        if packed:                  # our mask keeps occlusion in its red channel
            m['occlusionTexture'] = dict(packed)
        m['name'] = name
    for s in doc.get('scenes', []):
        s['name'] = 'Scene'
    head = json.dumps(doc, separators=(',', ':')).encode()
    head += b' '*(-len(head) % 4)
    path.write_bytes(struct.pack('<4sII', b'glTF', 2, 20+len(head)+len(rest)) +
                     struct.pack('<I4s', len(head), b'JSON') + head + rest)


def _array(doc, rest, index):
    a = doc['accessors'][index]
    kind = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}[a['componentType']]
    width = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}[a['type']]
    if 'bufferView' not in a:
        return np.zeros((a['count'], width), 'f')
    view = doc['bufferViews'][a['bufferView']]
    start = 8+view.get('byteOffset', 0)+a.get('byteOffset', 0)
    step = view.get('byteStride') or np.dtype(kind).itemsize*width
    raw = np.frombuffer(rest, 'u1', step*(a['count']-1)+np.dtype(kind).itemsize*width, start)
    rows = np.lib.stride_tricks.as_strided(raw, (a['count'], np.dtype(kind).itemsize*width), (step, 1))
    values = np.frombuffer(rows.tobytes(), kind).reshape(a['count'], width)
    if a.get('normalized'):
        values = values/np.iinfo(np.dtype(kind)).max
    return values


def _png(path):
    head = path.read_bytes()[:26]
    if head[:8] != b'\x89PNG\r\n\x1a\n':
        raise ValueError(path.name+' is not a PNG')
    return list(struct.unpack('>II', head[16:24]))


def _verify(path, expected, sets, toon, limits, skinned):
    """Read the file itself; every False here is a fault of the export."""
    doc, rest = _read(path)
    found, notes = {}, []
    checks = dict(nodes=True, triangles=True, weights=True, keys=True, colours=True, bounds=True, textures=True)

    def fail(check, text):
        checks[check] = False
        notes.append(text)
    for n in doc.get('nodes', []):
        if 'mesh' not in n:
            continue
        mesh = doc['meshes'][n['mesh']]
        want = expected.get(n['name'])
        prims = mesh['primitives']
        count = sum(doc['accessors'][p['indices'] if 'indices' in p else p['attributes']['POSITION']]['count']
                    for p in prims)//3
        found[n['name']] = count
        if not want:
            continue
        if count != want['triangles']:
            fail('triangles', f"{n['name']}: {count} triangles, expected {want['triangles']}")
        keys = mesh.get('extras', {}).get('targetNames', [])
        if keys != want['keys'] or any(len(p.get('targets', [])) != len(keys) for p in prims):
            fail('keys', f"{n['name']}: shape keys differ")
        low = np.min([doc['accessors'][p['attributes']['POSITION']]['min'] for p in prims], 0)
        high = np.max([doc['accessors'][p['attributes']['POSITION']]['max'] for p in prims], 0)
        if not np.allclose([low, high], want['bounds'], atol=1e-4):
            fail('bounds', n['name']+': position or size differs')
        for p in prims:
            a = p['attributes']
            if want['colours'] and 'COLOR_0' not in a:
                fail('colours', n['name']+': vertex colours are missing')
            if skinned:
                if 'JOINTS_0' not in a or 'JOINTS_1' in a or 'skin' not in n:
                    fail('weights', n['name']+': needs exactly one set of four weights')
                    continue
                w = _array(doc, rest, a['WEIGHTS_0'])
                if not np.isfinite(w).all() or np.abs(w.sum(1)-1).max() > .01:
                    fail('weights', n['name']+': weights do not add up to 1')
    if set(found) != set(expected):
        fail('nodes', 'Nodes differ: '+', '.join(sorted(set(found) ^ set(expected))))
    pictures = {}
    for node, prefix in sets.items():
        for k, limit in zip(PAIRS, limits[node]):
            file = path.with_name(f'{prefix}_{k}.png')
            if not file.is_file():
                fail('textures', file.name+' is missing')
                continue
            pictures[file.name] = _png(file)
            if max(pictures[file.name]) > limit:
                fail('textures', file.name+' is over its size limit')
    if toon and (doc.get('materials') or doc.get('images')):
        fail('textures', 'A toon GLB must not carry materials')
    if not toon:
        for n in doc['nodes']:
            if n.get('name') in sets:
                for p in doc['meshes'][n['mesh']]['primitives']:
                    m = doc['materials'][p['material']] if 'material' in p else {}
                    if 'baseColorTexture' not in m.get('pbrMetallicRoughness', {}) or 'normalTexture' not in m:
                        fail('textures', n['name']+': its material lacks pictures')
    return checks, notes, found, pictures


def _material(name, prefix, folder, clear):
    mat = bpy.data.materials.new(name)
    if not mat.node_tree:
        mat.use_nodes = True
    tree = mat.node_tree
    bsdf = next(n for n in tree.nodes if n.type == 'BSDF_PRINCIPLED')
    link = tree.links.new

    def picture(kind):
        n = tree.nodes.new('ShaderNodeTexImage')
        n.image = bpy.data.images.load(str(folder/f'{prefix}_{kind}.png'))
        n.image.colorspace_settings.name = 'sRGB' if kind == 'paint' else 'Non-Color'
        return n
    paint = picture('paint')
    link(paint.outputs['Color'], bsdf.inputs['Base Color'])
    if clear:
        link(paint.outputs['Alpha'], bsdf.inputs['Alpha'])
    bump = tree.nodes.new('ShaderNodeNormalMap')
    link(picture('normal').outputs['Color'], bump.inputs['Color'])
    link(bump.outputs['Normal'], bsdf.inputs['Normal'])
    parts = tree.nodes.new('ShaderNodeSeparateColor')
    link(picture('mask').outputs['Color'], parts.inputs[0])
    link(parts.outputs[1], bsdf.inputs['Roughness'])
    link(parts.outputs[2], bsdf.inputs['Metallic'])
    return mat


def _pointmat(name, metal, rough):
    mat = bpy.data.materials.new(name)
    if not mat.node_tree:
        mat.use_nodes = True
    tree = mat.node_tree
    bsdf = next(n for n in tree.nodes if n.type == 'BSDF_PRINCIPLED')
    n = tree.nodes.new('ShaderNodeVertexColor')
    n.layer_name = 'Col'
    tree.links.new(n.outputs['Color'], bsdf.inputs['Base Color'])
    bsdf.inputs['Metallic'].default_value = float(metal)
    bsdf.inputs['Roughness'].default_value = rough
    return mat


def _threes(mesh):
    """Tangents need faces of three or four corners."""
    if max((p.loop_total for p in mesh.polygons), default=0) > 4:
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
        bm.to_mesh(mesh)
        bm.free()


def _write(stage, path, toon):
    options = dict(filepath=str(path), export_format='GLB', use_selection=False, use_active_scene=True,
                   export_yup=True, export_apply=False, export_animations=False, export_skins=True,
                   export_def_bones=False, export_rest_position_armature=True, export_morph=True,
                   export_morph_normal=False, export_materials='NONE' if toon else 'EXPORT',
                   export_vertex_color='NAME', export_vertex_color_name='Col', export_tangents=toon,
                   export_normals=True, export_texcoords=True, export_influence_nb=4,
                   export_all_influences=False, export_extras=False, export_cameras=False, export_lights=False)
    have = bpy.ops.export_scene.gltf.get_rna_type().properties.keys()
    with stage.context():
        status = bpy.ops.export_scene.gltf(**{k: v for k, v in options.items() if k in have})
    if 'FINISHED' not in status or not path.is_file():
        raise ValueError('Writing the GLB failed')


# ------------------------------------------------------------------ install
def _digest(path):
    return hashlib.blake2s(path.read_bytes()).hexdigest()


def _install_plan(design):
    """Check the folders before the long work starts."""
    plan = design.get('install')
    if not plan:
        return None
    if not isinstance(plan, dict) or not plan.get('to') or not plan.get('backup'):
        raise ValueError("Give install as {'to': folder, 'backup': folder}")
    to, backup = Path(plan['to']).resolve(), Path(plan['backup']).resolve()
    if not to.is_dir():
        raise ValueError('The install folder does not exist')
    if to == backup or to in backup.parents:
        raise ValueError('Keep the backup outside the install folder')
    return to, backup


def _install(files, plan, key):
    """Copy the present game files away first; no backup, no install."""
    to, backup = plan
    old = [to/f.name for f in files if (to/f.name).exists()]
    place = backup/(key+time.strftime('_%Y%m%d_%H%M%S'))
    try:
        number = 1
        while place.exists():
            number += 1
            place = place.with_name(re.sub(r'(-\d+)?$', f'-{number}', place.name, count=1))
        place.mkdir(parents=True)
        for f in old:
            shutil.copy2(f, place/f.name)
            if _digest(f) != _digest(place/f.name):
                raise OSError('copy differs')
    except OSError as exc:
        raise ValueError(f'Nothing installed: the backup could not be made ({exc})')
    done = []
    try:
        for f in files:
            done.append(f.name)
            shutil.copy2(f, to/f.name)
    except OSError as exc:
        for name in done:
            if (place/name).exists():
                shutil.copy2(place/name, to/name)
        raise ValueError(f'Install stopped, the old files are back ({exc})')
    return dict(to=str(to), backup=str(place), copied=len(done), backed_up=len(old))


# --------------------------------------------------------------------- run
def _name(item, design, taken):
    wish = design.get('names', {}).get(item['part'])
    base = wish or _slug(item['part'])
    name, k = base, 1
    while name in taken:
        k += 1
        name = f'{base}_{k}'
    taken.add(name)
    return name


def _export(stage, design, report):
    clock = time.time()
    toon = design.get('format', 'glb') == 'toon'
    if design.get('format', 'glb') not in {'glb', 'toon'}:
        raise ValueError("Use format 'glb' or 'toon'")
    key = str(design.get('key') or '')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', key):
        raise ValueError('Give a key of letters, digits, _ or - for the file names')
    if not design.get('out'):
        raise ValueError('Name the output folder')
    budget = int(design.get('budget', 110000))
    if budget < 100:
        raise ValueError('Give the budget in triangles')
    plan = _install_plan(design)
    folder = Path(design['out'])
    warn = report['warnings'].append
    parts, rig = _scope(design)
    items = _copies(stage, parts, rig, design, report)
    ar = None
    if rig:
        ar, fold, root = _skeleton(stage, rig, design, report)
    folder.mkdir(parents=True, exist_ok=True)
    surfaces = _split(stage, items, design, report)
    for i in surfaces:              # bake from the full mesh
        i['picture'] = None
        i['points'] = None
        if i['textured'] and (i['bake'] or not i['obj'].data.uv_layers):
            if i['look']['base']['kind'] == 'image' and not i['obj'].data.uv_layers:
                warn(i['part']+': has a picture but no UV map')
            _unwrap(stage, i['obj'])
        if i['bake'] and not i['textured']:
            i['points'] = _bake(stage, i['obj'], i['mat'], 16, True)
        elif i['bake']:
            i['picture'] = _bake(stage, i['obj'], i['mat'], _limits(design, i['part'])[0])
        if i['bake']:
            report['baked'].append(i['part'])
    items = surfaces
    _reduce(stage, items, design, budget, report)
    report['seconds']['prepared'] = round(time.time()-clock, 1)
    faces = [_line(*_border(i['obj'].data)[:2]) for i in items if i['role'] == 'face']
    faces = [f for f in faces if len(f)]
    neck = _tree(np.concatenate(faces)) if faces else None
    taken, names, sets, limits, clear, metal, made = {METAL}, {}, {}, {}, set(), [], []
    done = {}
    for i in items:
        obj = i['obj']
        if ar:
            _weights(obj, i['part'], fold, root, report)
        _uv(obj, None if i['picture'] else i['look']['base'].get('uv'), warn, i['part'])
        i['metal'] = False
        if not i['textured']:
            i['metal'] = _plain(i, toon, warn)
            if not i['keyed']:
                metal.append(i)
                continue
        i['node'] = _name(i, design, taken)
        if i['textured']:
            share = (i['mat'].name_full if i['mat'] else '', i['role'], tuple(_limits(design, i['part'])))
            if i['picture'] or share not in done:
                stem = folder/f"{key}_{i['node'].lower()}"
                holes = _pictures(i['look'], i['picture'], i['role'], toon, _limits(design, i['part']), stem, i['part'], warn)
                if i['picture']:
                    share = (i['node'],)
                done[share] = (stem.name, holes)
            sets[i['node']], holes = done[share]
            limits[i['node']] = _limits(design, i['part'])
            if toon:
                value = np.zeros((len(obj.data.vertices), 4), 'f')
                value[:, 3] = 1
                if i['role'] in {'face', 'eye'}:
                    value[:, 0] = 1
                    value[:, 2] = i['role'] == 'eye'
                elif i['role'] == 'skin' and neck:
                    # Soft hand-over of the face shading below the neck seam.
                    t = np.clip(1-_far(_co(obj.data), neck)/.05, 0, 1)
                    value[:, 0] = t*t*(3-2*t)
                _colours(obj, value)
            else:
                while len(obj.data.color_attributes):
                    obj.data.color_attributes.remove(obj.data.color_attributes[0])
        made.append(i)
    mats = {}
    for i in items:
        mesh = i['obj'].data
        mesh.materials.clear()
        if not toon:
            if i['textured']:
                prefix, holes = sets[i['node']], any(v == (sets[i['node']], True) for v in done.values())
                if prefix not in mats:
                    mats[prefix] = _material('pdx '+prefix, prefix, folder, holes)
                    names[mats[prefix].name] = prefix
                    if holes:
                        clear.add(mats[prefix].name)
                mesh.materials.append(mats[prefix])
            else:
                tag = 'metal' if i['metal'] else 'plain'
                if tag not in mats:
                    mats[tag] = _pointmat('pdx '+tag, i['metal'], i['look']['rough'])
                    names[mats[tag].name] = f'{key}_{tag}'
                mesh.materials.append(mats[tag])
        mesh.polygons.foreach_set('material_index', np.zeros(len(mesh.polygons), 'i'))
    if metal:
        first = metal[0]['obj']
        if len(metal) > 1:
            with stage.context(first, [m['obj'] for m in metal]):
                bpy.ops.object.join()
        made.append(dict(metal[0], node=METAL, obj=first))
        report['merged'] = sorted({m['part'] for m in metal})
    expected = {}
    for n, i in enumerate(made):
        obj = i['obj']
        _threes(obj.data)
        obj.name = f'pdx node {n}'
        names[obj.name] = i['node']
        if ar:
            obj.parent = ar
            obj.modifiers.new('Skin', 'ARMATURE').object = ar
        co = _co(obj.data)
        used = np.empty(len(obj.data.loops), 'i')
        obj.data.loops.foreach_get('vertex_index', used)
        co = np.stack([co[:, 0], co[:, 2], -co[:, 1]], 1)[np.unique(used)]
        keys = obj.data.shape_keys
        expected[i['node']] = dict(triangles=_tris(obj), bounds=[co.min(0), co.max(0)],
                                   keys=[k.name for k in keys.key_blocks[1:]] if keys else [],
                                   colours=toon or not i['textured'])
    if ar:
        names[ar.name] = design.get('rig_name') or key+'_rig'
    path = folder/(key+'.glb')
    _write(stage, path, toon)
    _rename(path, names, clear)
    checks, notes, found, pictures = _verify(path, expected, sets, toon, limits, bool(ar))
    report['warnings'] += notes
    side = folder/(key+'_sets.json')
    side.write_text(json.dumps(dict(format='toon' if toon else 'glb', sets=sets,
                                    keys={k: v['keys'] for k, v in expected.items() if v['keys']}), indent=1),
                    encoding='utf-8')
    files = [path, side]+[folder/n for n in sorted(pictures)]
    report.update(triangles=sum(found.values()), budget=budget, nodes=found, sets=sets, pictures=pictures,
                  keys={k: len(v['keys']) for k, v in expected.items() if v['keys']}, checks=checks,
                  files=[str(f) for f in files], file=str(path), megabytes=round(path.stat().st_size/1e6, 2))
    checks['budget'] = report['triangles'] <= budget
    report['ok'] = all(checks.values())
    if plan:
        if report['ok']:
            report['installed'] = _install(files, plan, key)
        else:
            report['warnings'].append('Not installed because a check failed')
    report['seconds']['total'] = round(time.time()-clock, 1)


def run(action, design):
    if action != 'game_export':
        raise ValueError('Unknown export action')
    if isinstance(design.get('names'), (list, tuple)):     # a list names the parts themselves
        design = dict(design, parts=design['names'], names={})
    report = dict(ok=False, created=[], warnings=[], masks={}, baked=[], borders={}, seconds={})
    stage = Stage()
    try:
        _export(stage, design, report)
    finally:
        stage.close()
    return report
