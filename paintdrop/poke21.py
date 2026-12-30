"""Worker-only measurement of skin visibly protruding through a named garment.

Samples actual world surface area, not the area projected onto a camera.
Outward visibility means an unobstructed ray along the skin triangle normal.
Open cuffs and deliberate cutouts are outside the measured region unless
cover_gaps is enabled with an explicit skin group.
"""
from pathlib import Path
import math
import time
import bpy
import numpy as np
from mathutils import Vector
from . import contact21, forms, clothing as cf


def _grid(n):
    # Centroids of n² equal-area subtriangles. Avoid double-counting the edges.
    i, j = np.triu_indices(n)
    p = np.column_stack((i, n-1-j))
    c = np.vstack((p + 1/3, p[i < j] + 2/3)) / n
    return np.column_stack((1-c.sum(axis=1), c))


def _sample(body, garment, others, spec):
    deps = bpy.context.evaluated_depsgraph_get()
    skin, cloth, *blockers = [contact21.surface(o.evaluated_get(deps))
                               for o in [body, garment, *others]]
    tree, xyz, faces = skin
    target, cloth_xyz, _ = cloth
    same = (len(xyz) == len(body.data.vertices)
            and np.array_equal(np.sort(faces, axis=1), np.sort(forms.faces(body), axis=1)))
    if spec.get('group') and not same:
        raise ValueError('An explicit skin group requires original body topology')
    mm = bpy.context.scene.unit_settings.scale_length * 1000.
    limit = float(spec.get('max_mm', 20.))
    tolerance = float(spec.get('tolerance_mm', .05))
    if not .001 <= tolerance < limit <= 200:
        raise ValueError('Require 0.001 <= tolerance_mm < max_mm <= 200')
    eps = .005/mm
    gaps = bool(spec.get('cover_gaps'))
    if gaps and not spec.get('group'):
        raise ValueError('Provide the intended covered skin group to test empty openings')
    triangles = xyz[faces]
    cross = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    size = np.linalg.norm(cross, axis=1)
    area = size * (.5 * mm**2)
    eligible = area > 1.e-12
    if spec.get('group'):
        eligible &= (forms.weights(body, spec['group'])[faces] > .5).all(axis=1)
    if not gaps:
        eligible &= (triangles.min(axis=1) <= cloth_xyz.max(axis=0)+limit/mm).all(axis=1)
        eligible &= (triangles.max(axis=1) >= cloth_xyz.min(axis=0)-limit/mm).all(axis=1)
    normals = cross / np.maximum(size[:, None], 1.e-30)
    cast = target.ray_cast
    visible_trees = [tree, *(b[0] for b in blockers)]

    def through(point, normal):
        # Probe from just outside the skin. Two-sided cloth shells use the nearest wall.
        outside = point + normal*eps
        _, n, _, d = cast(outside, -normal, limit/mm+eps)
        if d is None:
            if not gaps:
                return None
            depth = 0.
        else:
            depth = (d-eps)*mm
            if depth <= tolerance or (n.dot(normal) < 0 and not spec.get('double_sided')):
                return None
        if cast(outside, normal)[0] is not None:
            return None
        if any(t.ray_cast(outside, normal)[0] is not None for t in visible_trees):
            return None
        return depth

    # Adaptive equal-area quadrature with a denser pass around the intersection line.
    # Budget bounded for full-body meshes, high precision for small accessories.
    pitch = max(.35, math.sqrt(float(area[eligible].sum()) / 100000.))
    divisions = np.clip(np.rint(np.sqrt(area) / pitch), 1, 128).astype(int)
    intersections = tree.overlap(target)
    if intersections:
        ids = np.unique(np.fromiter((i for i,_ in intersections), dtype=int))
        ids = ids[eligible[ids]]
        if len(ids):
            refine = max(.15, math.sqrt(float(area[ids].sum()) / 64000.))
            divisions[ids] = np.maximum(divisions[ids], np.clip(
                np.rint(np.sqrt(area[ids]) / refine), min(6, max(1, int(math.sqrt(64000 / len(ids))))), 128))
    peak, location, axis = -1., None, None
    visible, affected = 0., np.zeros(len(faces), bool)
    for n in np.unique(divisions[eligible]):
        bary = _grid(int(n))
        indices = np.flatnonzero(eligible & (divisions == n))
        for i in indices:
            normal = Vector(normals[i])
            count = 0
            for point in (bary @ triangles[i]).tolist():
                depth = through(Vector(point), normal)
                if depth is not None:
                    count += 1
                    if depth > peak:
                        peak, location, axis = depth, point, normal
            if count:
                visible += area[i] * count / len(bary)
                affected[i] = True
    row = dict(area_mm2=round(float(visible), 5), depth_mm=round(max(peak, 0.), 5),
               location=location, samples=int((divisions[eligible]**2).sum()))
    view = (skin, cloth, blockers, through, eligible, axis, location)
    return row, np.unique(faces[affected]), same, view


def _proof(view, filename):
    """CPU orthographic proof in the worker, independent of scene cameras/render settings."""
    skin, cloth, blockers, through, eligible, axis, location = view
    if axis is None:
        axis = Vector((0., -1., 0.))
    right, up = axis.to_track_quat('Z','Y').to_matrix().col[:2]
    coords = cloth[1]
    center = Vector((coords.max(axis=0)+coords.min(axis=0))*.5)
    span = max(float(np.ptp(coords @ np.asarray(a))) for a in (right, up))
    span = max(span, 1.e-5) * 1.12
    distance = max(float((v @ np.asarray(axis)).max()) for _,v,_ in [skin, cloth, *blockers])
    distance += max(1., span*.1)
    width = 384
    pixels = np.ones((width, width*(2 if location else 1), 4), dtype='f')
    pixels[:,:,:3] = (.042, .052, .07)
    surfaces = [skin[0], cloth[0], *(b[0] for b in blockers)]
    colors = [(0.52, .47, .43), (.11, .25, .43), (.13, .15, .19)]
    panels = [(center, span)]
    if location:
        panels.append((Vector(location), min(span*.4, .10/bpy.context.scene.unit_settings.scale_length)))
    direction = -axis
    for panel, (target, extent) in enumerate(panels):
        stride = extent/width
        start = target + axis*(distance-target.dot(axis)) - (right+up)*((width-1)*.5*stride)
        for y in range(width):
            start_row = start + up*(y*stride)
            for x in range(width):
                origin = start_row + right*(x*stride)
                nearest = math.inf
                hit = None
                for k, tree in enumerate(surfaces):
                    p, n, index, d = tree.ray_cast(origin, direction)
                    if p is not None and d < nearest:
                        hit = (k, p, n, index)
                        nearest = d
                if hit is None:
                    continue
                k, p, n, index = hit
                color = colors[min(k,2)]
                if k == 0 and eligible[index] and through(p,n) is not None:
                    color = (1., .015, .035)
                shade = .38 + .62*abs(n.dot(axis))
                pixels[y,panel*width+x,:3] = (color[0]*shade, color[1]*shade, color[2]*shade)
    image = bpy.data.images.new('PD contact proof', width=pixels.shape[1], height=width)
    try:
        image.pixels.foreach_set(pixels.ravel())
        image.file_format = 'PNG'
        image.filepath_raw = str(filename)
        image.save()
    finally:
        bpy.data.images.remove(image)


def run(action, design, folder):
    if not bpy.app.background or action != 'poke':
        raise ValueError('Poke analysis requires a background snapshot')
    from . import rig_review
    started = time.perf_counter()
    folder = Path(folder)
    scene = bpy.context.scene
    bpy.context.view_layer.update()
    body, garment = (scene.objects[design[n]] for n in ('body','garment'))
    others = [scene.objects[n] for n in dict.fromkeys(design.get('occluders', []))]
    if body == garment or body in others or garment in others or len(others)>6:
        raise ValueError('Name distinct body, garment and up to six occluders')
    if any(o.type != 'MESH' or o.name not in bpy.context.view_layer.objects for o in [body,garment,*others]):
        raise ValueError('All tested meshes must be in the evaluated view layer')
    rig = scene.objects[design['rig']] if design.get('rig') else body.find_armature() or garment.find_armature()
    if rig and (rig.type != 'ARMATURE' or any(o.find_armature() not in (None,rig) for o in (body,garment))):
        raise ValueError('Name the shared armature for both parts')
    poses = [p for p in dict.fromkeys(design.get('poses', [])) if p!='rest']
    frames = list(dict.fromkeys(design.get('frames', [])))
    if (poses and not rig) or len(poses)+len(frames)>24:
        raise ValueError('Use a rig for pose presets and at most 24 additional samples')
    if any(type(f) is not int for f in frames):
        raise ValueError('Frame numbers must be integers')
    rows, ids = [], []
    best, applicable = None, True
    def check(label):
        nonlocal best, applicable
        bpy.context.view_layer.update()
        row, indices, same, proof = _sample(body,garment,others,design)
        row['pose'] = label
        if not rows or (row['area_mm2'],row['depth_mm']) > (rows[best[0]]['area_mm2'],rows[best[0]]['depth_mm']):
            best = (len(rows), proof)
        rows.append(row)
        ids.append(indices)
        applicable &= same

    start_frame = scene.frame_current
    subframe = scene.frame_subframe
    if rig:
        position = rig.data.pose_position
        original = {b.name:b.matrix_basis.copy() for b in rig.pose.bones}
    try:
        if rig:
            rig.data.pose_position = 'REST'
        check('rest')
        if rig:
            rig.data.pose_position = 'POSE'
            for name, commands, missing in rig_review.pose_set(rig, dict(design,poses=poses)):
                if missing:
                    raise ValueError('Missing mapped bones for '+name+': '+', '.join(missing))
                for bone in rig.pose.bones:
                    bone.matrix_basis = np.eye(4)
                for bone, rotation in commands:
                    bone.matrix_basis = rotation
                check(name)
            if poses:
                for bone in rig.pose.bones:
                    bone.matrix_basis = original[bone.name]
        for frame in frames:
            scene.frame_set(frame)
            check('frame '+str(frame))
    finally:
        if frames:
            scene.frame_set(start_frame,subframe=subframe)
        if rig:
            rig.data.pose_position = position
            for bone in rig.pose.bones:
                bone.matrix_basis = original[bone.name]
        bpy.context.view_layer.update()
    picture = folder / 'poke.png'
    _proof(best[1], picture)
    worst = rows[best[0]]
    depth = max(row['depth_mm'] for row in rows)
    # Ignore dust-sized pinholes. Avoid reducing anatomy to solve boot-sized coverage.
    if worst['area_mm2'] <= 15.:
        recommendation = dict(action='nothing', mm=0.)
    elif worst['area_mm2'] >= 2500. or depth > 2.5 or design.get('cover_gaps'):
        recommendation = dict(action='mask', mm=0.)
    else:
        recommendation = dict(action='slim', mm=math.ceil((depth+.05)*10.)/10.)
    vertices = np.unique(np.concatenate(ids))
    result = dict(body=body.name, garment=garment.name, poses=rows, worst=worst,
                  picture=str(picture), recommendation=recommendation, vertices=len(vertices),
                  seconds=round(time.perf_counter()-started, 3),
                  visibility='Outward skin-normal ray against body, garment and named occluders')
    if applicable and len(vertices):
        filename = folder/'poke_vertices.npy'
        np.save(filename, vertices)
        result['vertices_file'] = str(filename)
    if not applicable:
        result['warning'] = 'Body topology changes in evaluation. Modifier application disabled.'
    return result


def apply(design, result):
    """Call only from the revision-checked, undoable confirmation operator."""
    from . import links21
    if bpy.context.mode != 'OBJECT':
        raise ValueError('Finish sculpting before applying a correction')
    body, garment = (cf._mesh(design[k]) for k in ('body','garment'))
    if body.name != result['body'] or garment.name != result['garment']:
        raise ValueError('Poke target changed')
    correction = result['recommendation']
    if correction['action'] == 'nothing':
        return dict(state='unchanged')
    if 'vertices_file' not in result:
        raise ValueError('Retest with stable body topology before applying')
    indices = np.load(result['vertices_file'], allow_pickle=False)
    if (indices.ndim != 1 or indices.dtype.kind not in 'iu' or len(indices)!=result['vertices']
            or not len(indices) or indices.min()<0 or indices.max()>=len(body.data.vertices)):
        raise ValueError('Invalid correction region')
    existing = design.get('apply_group')
    if existing:
        weights = forms.weights(body, existing)
        if not np.allclose(weights[indices], 1.):
            raise ValueError('apply_group must fully cover every affected skin vertex')
    elif body.data.users > 1:
        raise ValueError('Choose apply_group on shared mesh data, or use one shared body object')
    scale = np.asarray(body.matrix_world.to_scale())
    if correction['action']=='slim' and (scale.min()<=0 or np.ptp(scale)>scale.max()*1.e-5):
        raise ValueError('Slim requires positive uniform scale')
    label = 'PD fitting | '+garment.name[:38]
    if body.modifiers.get(label) or body.vertex_groups.get(label):
        raise ValueError('Review or remove the prior correction first')
    group, mod = None, None
    try:
        if not existing:
            group = body.vertex_groups.new(name=label)
            group.add(indices.tolist(), 1., 'REPLACE')
        if correction['action'] == 'mask':
            mod = body.modifiers.new(label, 'MASK')
            mod.vertex_group = existing or group.name
            mod.invert_vertex_group = True
            links21.link(garment, body, mod, design.get('policy','export only'))
        elif correction['action'] == 'slim':
            mod = body.modifiers.new(label,'DISPLACE')
            mod.direction = 'NORMAL'
            mod.strength = -float(correction['mm']) / (1000.*bpy.context.scene.unit_settings.scale_length*scale[0])
            mod.mid_level = 0.
            mod.vertex_group = existing or group.name
        else:
            raise ValueError('Unknown correction')
        return dict(state='applied', body=body.name, modifier=mod.name, vertices=len(indices))
    except Exception:
        if mod:
            for i in reversed(range(len(getattr(body,'pd21_links',())))):
                if body.pd21_links[i].mask == mod.name:
                    body.pd21_links.remove(i)
            body.modifiers.remove(mod)
        if group:
            body.vertex_groups.remove(group)
        raise
