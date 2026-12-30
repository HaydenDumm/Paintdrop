"""Wardrobe delivery and fixed review. Only run on a disposable background file."""
from pathlib import Path
import hashlib
import json
import math
import re
import struct

import bpy
import numpy as np
from mathutils import Euler, Matrix

from . import clothing, forms, projection, vision


def _scope(spec):
    collection = bpy.data.collections.get(spec['collection'])
    if collection is None:
        raise ValueError('Unknown persona collection')
    members = list(collection.all_objects)
    parts = [o for o in members if o.type in {'MESH', 'CURVE', 'FONT', 'SURFACE'}
             and not o.get(clothing.OWNER)]
    rigs = [o for o in members if o.type == 'ARMATURE']
    if spec.get('rig'):
        rig = bpy.data.objects.get(spec['rig'])
        if not rig or rig.type != 'ARMATURE':
            raise ValueError('Unknown rig')
    else:
        if len(rigs) > 1:
            raise ValueError('Choose a rig by name')
        rig = rigs[0] if rigs else None
    if not parts:
        raise ValueError('No parts in persona collection')
    # A direct link to the scratch scene makes an excluded outfit evaluable
    # without showing other personas or depending on the artist's visibility.
    scene = bpy.context.scene
    for obj in parts + ([rig] if rig else []):
        if obj.name not in scene.collection.objects:
            scene.collection.objects.link(obj)
        obj.hide_viewport = obj.hide_select = False
    bpy.context.view_layer.update()
    for obj in parts + ([rig] if rig else []):
        obj.hide_set(False)
    return parts, rig


def _pose(rig, correction):
    if not rig:
        if correction:
            raise ValueError('A pose requires a rig')
        return
    rig.data.pose_position = 'POSE' if correction else 'REST'
    if correction:
        if any(k not in rig.pose.bones for k in correction):
            raise ValueError('Unknown bone in pose')
        rig.animation_data_clear()
        for b in rig.pose.bones:
            angles = correction.get(b.name, [0, 0, 0])
            if len(angles) != 3 or not np.isfinite(angles).all():
                raise ValueError('Provide XYZ degrees per bone')
            b.matrix_basis = Euler(np.radians(angles), 'XYZ').to_matrix().to_4x4()
    bpy.context.view_layer.update()


def _weights(obj, rig):
    """Keep artist masks and other non-bone groups intact."""
    bones = {g.index for g in obj.vertex_groups if g.name in rig.data.bones}
    repaired = unbound = 0
    remove = {}
    for vertex in obj.data.vertices:
        groups = sorted(((g.weight, g.group) for g in vertex.groups
                         if g.group in bones and g.weight > 0), reverse=True)
        if not groups:
            unbound += 1
            continue
        total = sum(w for w, _ in groups[:4])
        if len(groups) <= 4 and abs(total - 1) < 1e-6:
            continue
        repaired += 1
        for _, index in groups[4:]:
            remove.setdefault(index, []).append(vertex.index)
        weights = {index: w / total for w, index in groups[:4]}
        for g in vertex.groups:
            if g.group in weights:
                g.weight = weights[g.group]
    for index, ids in remove.items():
        obj.vertex_groups[index].remove(ids)
    if unbound:
        raise ValueError(f'{obj.name}: {unbound} vertices lack bone weights')
    return repaired


def _freeze(parts, rig, report):
    """Evaluate all dependencies before replacing any source in the worker."""
    graph = bpy.context.evaluated_depsgraph_get()
    pending = []
    for obj in parts:
        mods = [m for m in obj.modifiers if m.type == 'ARMATURE']
        if len(mods) > 1:
            report['duplicate_armatures'][obj.name] = [m.name for m in mods]
        if mods and (not rig or any(m.object != rig for m in mods)):
            raise ValueError(f'{obj.name}: choose its rig or resolve conflicting armatures')
        for m in mods[1:]:
            m.show_viewport = False
        if mods:
            mods[0].show_viewport = True
    bpy.context.view_layer.update()
    for obj in parts:
        evaluated = obj.evaluated_get(graph)
        mesh = bpy.data.meshes.new_from_object(evaluated, preserve_all_data_layers=True, depsgraph=graph)
        if not mesh or not len(mesh.loop_triangles):
            raise ValueError(f'{obj.name}: empty after masks or modifiers')
        # Blender's GLB exporter validates a private mesh and silently
        # removes repeated triangles (notably opposite-winding buckle faces).
        # Perform the same cleanup on the scratch mesh before budgeting,
        # only accepting removals explained by exact duplicate triangles.
        faces = forms.field(mesh.loop_triangles, 'vertices', 3, 'i')
        unique = len(np.unique(np.sort(faces, axis=1), axis=0))
        if unique < len(faces):
            mesh.validate(clean_customdata=False)
            removed = len(faces)-len(mesh.loop_triangles)
            if removed:
                if removed != len(faces)-unique:
                    raise ValueError('Unexpected topology change on '+obj.name)
                report.setdefault('duplicate_triangles_removed', {})[obj.name] = removed
        if obj.type == 'MESH' and obj.data.shape_keys:
            report['baked_shape_keys'].append(obj.name)
        pending.append((obj, mesh, evaluated.matrix_world.copy(),
                        any(m.type == 'ARMATURE' for m in obj.modifiers),
                        [s.material.original if s.material else None for s in evaluated.material_slots]))
    result = []
    for obj, mesh, world, skinned, materials in pending:
        # Use new objects to exclude non-persona parents and animation.
        name = obj.name
        obj.name = 'PD worker source'
        part = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(part)
        for i, mat in enumerate(materials):
            if i < len(mesh.materials):
                mesh.materials[i] = mat
        if skinned:
            for g in obj.vertex_groups:
                if g.name not in part.vertex_groups:
                    part.vertex_groups.new(name=g.name)
            report['normalized_vertices'][name] = _weights(part, rig)
            part.modifiers.new('Skin', 'ARMATURE').object = rig
            part.parent = rig
        elif obj.parent and obj.parent == rig and obj.parent_type == 'BONE':
            part.parent = rig
            part.parent_type = 'BONE'
            part.parent_bone = obj.parent_bone
        part.matrix_world = world
        result.append(part)
    bpy.context.view_layer.update()
    return result


def _summary(parts, rigs):
    """World bounds of rendered triangles only."""
    counts, materials, bounds = {}, set(), {}
    for obj in parts:
        name = obj.name
        mesh = obj.data
        counts[name] = len(mesh.loop_triangles)
        slots = set(forms.field(mesh.polygons, 'material_index', 1, 'i').ravel())
        for i, s in enumerate(obj.material_slots):
            if i in slots and s.material:
                materials.add(s.material.name)
        matrix = np.array(obj.matrix_world)
        points = forms.field(mesh.vertices)[np.unique(forms.faces(obj))] @ matrix[:3, :3].T + matrix[:3, 3]
        if not len(points) or not np.isfinite(points).all():
            raise ValueError('Invalid geometry on ' + name)
        bounds[name] = np.stack([points.min(0), points.max(0)]).tolist()
    return dict(parts=counts, materials=sorted(materials), bounds=bounds,
                bones=sorted(b.name for r in rigs for b in r.data.bones))


def _bind(path, rig):
    """Blender exports pose TRS but leaves inverse bind matrices in old rest.
    Bind evaluated garment vertices to the corrected pose in the scratch GLB.
    """
    data = bytearray(path.read_bytes())
    length, kind = struct.unpack_from('<I4s', data, 12)
    if kind != b'JSON' or data[24+length:28+length] != b'BIN\0':
        raise ValueError('Invalid GLB chunks')
    doc = json.loads(data[20:20+length])
    axis = Matrix.Rotation(-math.pi / 2, 4, 'X')
    for skin in doc.get('skins', []):
        acc = doc['accessors'][skin['inverseBindMatrices']]
        view = doc['bufferViews'][acc['bufferView']]
        if (acc['type'], acc['componentType'], acc['count']) != ('MAT4', 5126, len(skin['joints'])):
            raise ValueError('Invalid inverse bind data')
        offset = 28 + length + view.get('byteOffset', 0) + acc.get('byteOffset', 0)
        for node in skin['joints']:
            bone = rig.pose.bones[doc['nodes'][node]['name']]
            matrix = (axis @ rig.matrix_world @ bone.matrix).inverted()
            struct.pack_into('<16f', data, offset, *np.array(matrix).T.ravel())
            offset += view.get('byteStride', 64)
    path.write_bytes(data)


def _roundtrip(path, expected):
    # Free exact IDs in the disposable copy. Guessing which .001 suffix
    # Blender generated would conflate artist names such as Boot and Boot.001.
    for registry, names in ((bpy.data.objects, expected['parts']),
                            (bpy.data.materials, expected['materials'])):
        for name in names:
            item = registry.get(name)
            if item and not item.library:
                item.name = 'PD roundtrip source'
    # Older files may have an incompatible glTF shader helper. Leave the
    # old graph wired up and let the importer construct a new canonical one.
    helper = bpy.data.node_groups.get('glTF Material Output')
    if helper and not helper.library:
        helper.name = 'PD source glTF Material Output'
    before = {obj.session_uid for obj in bpy.data.objects}
    status = bpy.ops.import_scene.gltf(filepath=str(path), import_pack_images=False,
                                       merge_vertices=False, disable_bone_shape=True)
    if 'FINISHED' not in status:
        raise ValueError('Could not reimport the GLB')
    bpy.context.view_layer.update()
    added = [o for o in bpy.data.objects if o.session_uid not in before]
    imported = [o for o in added if o.type == 'MESH']
    rigs = [o for o in added if o.type == 'ARMATURE']
    graph = bpy.context.evaluated_depsgraph_get()
    found = _summary([p.evaluated_get(graph) for p in imported], rigs)
    checks = {k: found[k] == expected[k] for k in ('parts', 'bones', 'materials')}
    checks['bounds'] = checks['parts'] and all(np.allclose(found['bounds'][name], bounds,
                  atol=1.e-4, rtol=1.e-5) for name, bounds in expected['bounds'].items())
    return dict(checks=checks, imported_parts=len(imported), imported_bones=len(found['bones']),
                imported_materials=found['materials'],
                mismatches={k:dict(expected=expected[k], actual=found[k]) for k in checks if not checks[k]})


def _export(parts, rig, spec, folder):
    report = dict(status='failed', duplicate_armatures={}, normalized_vertices={},
                  baked_shape_keys=[], budget=int(spec.get('budget', 120000)))
    try:
        correction = spec.get('rest_pose', {})
        _pose(rig, correction)
        baked = _freeze(parts, rig, report)
        expected = _summary(baked, [rig] if rig and any(p.parent == rig for p in baked) else [])
        costs = expected['parts']
        report.update(parts=costs, triangles=sum(costs.values()), bones=len(expected['bones']),
                      materials=expected['materials'], corrected_bones=list(correction),
                      heaviest=sorted(costs.items(), key=lambda kv: -kv[1])[:5])
        report['over_budget'] = report['triangles'] > report['budget']
        for obj in bpy.context.selected_objects:
            obj.select_set(False)
        for part in baked:
            part.select_set(True)
        if rig:
            rig.select_set(True)
        bpy.context.view_layer.objects.active = baked[0]
        path = folder / 'persona.glb'
        status = bpy.ops.export_scene.gltf(filepath=str(path), export_format='GLB',
            use_selection=True, export_animations=False, export_current_frame=True,
            export_rest_position_armature=not correction, export_reset_pose_bones=False,
            export_skins=True, export_all_influences=False, export_apply=False,
            export_morph=False, export_yup=True)
        if 'FINISHED' not in status or not path.is_file():
            raise ValueError('GLB export failed')
        if correction:
            _bind(path, rig)
        report.update(_roundtrip(path, expected))
        if not all(report['checks'].values()):
            raise ValueError('GLB round trip differs from the export profile')
        if report['over_budget']:
            raise ValueError('Triangle budget exceeded')
        report.update(status='ok', file=str(path))
    except Exception as exc:
        report['error'] = str(exc)
    return report


def run(action, design, folder):
    if not bpy.app.background:
        raise RuntimeError('Only run on a disposable background copy')
    if action not in {'export_persona', 'review_sheet'}:
        raise ValueError('Unknown persona action')
    parts, rig = _scope(design)
    fn = _export if action == 'export_persona' else _review
    return fn(parts, rig, design, Path(folder))




class ReviewPart(vision.Part):
    """Include a plain MixRGB colour override at the end of a persona material."""
    def __init__(self,obj):
        super().__init__(obj)
        self.overrides={}
        for i,slot in enumerate(obj.material_slots):
            mat=slot.material
            if not mat or not mat.node_tree:
                continue
            for bs in mat.node_tree.nodes:
                if bs.type!='BSDF_PRINCIPLED' or not bs.inputs['Base Color'].is_linked:
                    continue
                n=bs.inputs['Base Color'].links[0].from_node
                if (n.type=='MIX_RGB' and n.blend_type=='MIX' and n.inputs[1].is_linked
                        and not n.inputs[0].is_linked and not n.inputs[2].is_linked):
                    self.overrides[i]=(float(n.inputs[0].default_value),tuple(n.inputs[2].default_value[:3]))
                break

    def color(self,tri,bary,cache):
        values=super().color(tri,bary,cache)
        if self.overrides:
            for i,(factor,tint) in self.overrides.items():
                mask=self.slots[tri]==i
                values[mask]=vision.srgb(vision.linear(values[mask])*(1-factor)+np.asarray(tint)*factor)
        return values


def _surfaces(parts):
    graph = bpy.context.evaluated_depsgraph_get()
    surfaces = []
    for obj in parts:
        current = obj.evaluated_get(graph)
        if current.type == 'MESH' and not current.data.shape_keys:
            surface = ReviewPart(current)
        else:
            # Evaluated shape-key meshes already include the current mix.
            # Freeze positions and loop indices together so a Mask that
            # removed points cannot reapply the unmasked keys by index.
            mesh = bpy.data.meshes.new_from_object(current)
            for index, slot in enumerate(current.material_slots):
                if index < len(mesh.materials) and slot.material:
                    mesh.materials[index] = slot.material.original
            temp = bpy.data.objects.new('PD review surface', mesh)
            temp.matrix_world = current.matrix_world.copy()
            surface = ReviewPart(temp)
            surface.name = obj.name
        if len(surface.f):
            surfaces.append(surface)
    if not surfaces:
        raise ValueError('No visible triangles in collection')
    return surfaces


def _hashes(parts):
    # Color maps, UV edits and painted vertices count even if no vertex moved.
    images, hashes = {}, {}
    for part in parts:
        h = hashlib.blake2s(digest_size=12)
        for data in (part.v, part.f, part.uv, part.slots):
            if data is not None:
                h.update(np.ascontiguousarray(data))
        for _, colors, _ in part.vertex_colors.values():
            h.update(np.ascontiguousarray(colors))
        for _, img, color in part.slots_info:
            h.update(np.ascontiguousarray(color))
            if img:
                if img.name not in images:
                    if len(img.pixels) > 4*4096**2:
                        raise ValueError('Use textures up to 16 megapixels')
                    pixels = np.empty(len(img.pixels), 'f')
                    img.pixels.foreach_get(pixels)
                    images[img.name] = hashlib.blake2s(pixels).digest()
                h.update(images[img.name])
        for idx, value in part.balance.items():
            h.update(str(idx).encode())
            h.update(np.ascontiguousarray(value))
        h.update(repr(getattr(part,'overrides',{})).encode())
        hashes[part.name] = h.hexdigest()
    return hashes


def _cameras(parts, spec, rig):
    points = np.vstack([p.v for p in parts])
    low, high = points.min(0), points.max(0)
    center = (low+high) / 2
    height = float(high[2]-low[2])
    scale = max(float(max(high-low)), height)
    if not np.isfinite(scale) or scale < 1e-6:
        raise ValueError('Invalid model bounds')
    def detail(label, x, z):
        if rig:
            matches = [b for b in rig.data.bones
                       if re.sub('[^a-z]', '', b.name.lower()).endswith(label)]
            bone = min(matches, key=lambda b: (not b.use_deform, len(b.name)), default=None)
            if bone:
                return list(rig.matrix_world @ ((bone.head_local + bone.tail_local) * .5))
        return [float(center[0]+x*(high[0]-low[0])), float(center[1]), float(low[2]+height*z)]

    def camera(yaw=0, size=1.15, location=None):
        return dict(yaw=yaw, size=scale*size, center=location or center.tolist())
    presets = dict(front=camera(), side=camera(90), back=camera(180),
        three_quarter=camera(40), head=camera(0,.29,detail('head',0,.9)),
        hands=dict(camera(0,.27,detail('handr',-.44,.62)),
                   second_center=detail('handl',.44,.62)),
        waist=camera(0,.44,detail('hips',0,.47)),
        feet=camera(0,.48,detail('feet',0,.095)), action=camera(30,1.36))
    for label, values in spec.get('cameras', {}).items():
        presets[label].update(values)
    return presets


def _tile(parts, camera, size, changed, cache, forward):
    # Rotate around the stored camera center; reuse the CPU texture rasterizer.
    angle = math.radians(camera['yaw'] + (180 if forward == '+Y' else 0))
    matrix = np.array(Matrix.Rotation(-angle, 3, 'Z'))
    center = np.asarray(camera['center'])
    width = float(camera['size'])
    if center.shape != (3,) or not np.isfinite(center).all() or not math.isfinite(width) or width <= 0:
        raise ValueError('Invalid camera center or width')
    cam = vision.Camera.__new__(vision.Camera)
    cam.w = cam.h = size
    cam.x = cam.z = -.5*width
    cam.axis, cam.sign, cam.depth, cam.near = 0, 1, 1, -1
    cam.sx = cam.sz = size/width
    cam.capture = True
    for p in parts:
        p.v = (p.fixed-center) @ matrix.T
    _, ids, rgb = cam._depth(parts, cache, True)
    rgb[ids == -1] = [.235,.263,.31]
    light = np.array([-.45,-.63,.63])
    for index, part in enumerate(parts):
        mask = ids == index
        if not mask.any():
            continue
        # Consistent cool studio fill on geometry while retaining texture hues.
        faces = part.f[cam.faces[mask]]
        tri = part.v[faces]
        n = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-10)
        rgb[mask] *= (.78+.27*np.maximum(0, n@light))[:,None]
        if part.name in changed:
            rgb[mask & (projection._box_sum(mask.astype(float),1) < 9)] = [1.,.69,.18]
    if camera.get('second_center') is not None:
        second = dict(camera, center=camera['second_center'], second_center=None)
        other = _tile(parts, second, size, changed, cache, forward)
        rgb = np.concatenate([rgb[:,size//4:3*size//4], other[:,size//4:3*size//4]],1)
        rgb[:, size//2] = .12
    return rgb


def _reference(ref, size):
    entry = {'reference':ref} if isinstance(ref, str) else ref
    patch = projection._read(dict(entry, crop=entry.get('crop', [0,0,1,1])), 4096**2)
    h,w = patch.shape[:2]
    ratio = size/max(w,h)
    x,y = max(1, round(w*ratio)), max(1, round(h*ratio))
    left,bottom = (size-x)//2, (size-y)//2
    patch = patch[np.linspace(0,h-1,y).astype(int)[:,None], np.linspace(0,w-1,x).astype(int)]
    tile = np.full((size,size,3),.19,'f')
    tile[bottom:bottom+y,left:left+x] = patch[:,:,:3]+.19*(1-patch[:,:,3:])
    return tile


def _labels(path, labels, font):
    import blf
    import imbuf
    image = imbuf.load(str(path))
    with blf.bind_imbuf(0, image):
        blf.size(0, font)
        blf.color(0, .84,.9,1.,1.)
        for x,y,label in labels:
            blf.position(0, x, y, 0)
            blf.draw_buffer(0, label)
    imbuf.write(image, filepath=str(path))
    image.free()


def _review(parts, rig, spec, folder):
    size = int(spec.get('size', 256))
    if size < 96 or size > 768 or size%4:
        raise ValueError('Use a review size divisible by four in [96,768]')
    if rig:
        rig.data.pose_position = 'REST'
        bpy.context.view_layer.update()
    surfaces = _surfaces(parts)
    hashes = _hashes(surfaces)
    previous = spec.get('previous') or {}
    changed = sorted(k for k,v in hashes.items() if previous and previous.get(k)!=v)
    removed = sorted(set(previous)-set(hashes))
    cameras = _cameras(surfaces, spec, rig)
    refs = spec.get('references', {})
    unknown = set(refs)-set(cameras)
    if unknown:
        raise ValueError('Unknown reference views: '+', '.join(sorted(unknown)))
    cols = 2 if refs else 1
    font = max(11, size//18)
    gutter, row = 6, size+font+16
    stride = (size + gutter)*cols + gutter
    sheet = np.full((row*3+gutter, stride*3+gutter, 3), .10, 'f')
    cache, labels = {}, []
    for i,(label,camera) in enumerate(cameras.items()):
        if label == 'action':
            if spec.get('action_pose'):
                _pose(rig, spec['action_pose'])
            else:
                if rig:
                    rig.data.pose_position = 'POSE'
                if 'action_frame' in spec:
                    bpy.context.scene.frame_set(int(spec['action_frame']))
                bpy.context.view_layer.update()
            surfaces = _surfaces(parts)
        x,y = gutter + i%3*stride, gutter + (2-i//3)*row + font+9
        rgb = _tile(surfaces, camera, size, changed, cache, spec.get('forward','-Y'))
        sheet[y:y+size,x:x+size] = rgb
        labels.append((x,y-font-3, label.replace('_',' ').upper()))
        if label in refs:
            x += size+gutter
            sheet[y:y+size,x:x+size] = _reference(refs[label],size)
            labels.append((x,y-font-3,'REFERENCE'))
    path = folder / 'review.png'
    vision.image(path, sheet)
    _labels(path, labels, font)
    return dict(status='ok', file=str(path), cameras=cameras, hashes=hashes,
                changed=changed, removed=removed, referenced_views=list(refs))
