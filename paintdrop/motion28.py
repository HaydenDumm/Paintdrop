"""Fixed-camera pose and expression proof rows, evaluated on arrays only.

Use motion_view plus up to four poses or expression names. The first row is
the rest shape, then isolated relative keys, then linear skinning probes.
Columns share a camera across all rows, even when cropping a detail.
"""
from hashlib import blake2b
from pathlib import Path

import bpy
import numpy as np

from . import audit28, forms, proof28, rig_review


def _names(design):
    expressions = audit28._names(design, 'expressions', 4)
    poses = audit28._names(design, 'poses', 4)
    if not 1 <= len(expressions) + len(poses) <= 4:
        raise ValueError('motion_view requires one to four named expressions and/or poses total')
    if any(p not in audit28.POSES for p in poses):
        raise ValueError('Unknown pose for motion proof')
    return expressions, poses


def _included(obj, design):
    for name in audit28._names(design, 'include', 64):
        other = bpy.context.scene.objects.get(name)
        if not other or other.type != 'MESH' or other.data.is_editmode:
            raise ValueError('Use a mesh outside Edit Mode for a motion proof: '+name)
        if other != obj and len(other.data.loop_triangles):
            yield other


def stamp(obj, design):
    """Extra guard for context keys and weights hidden in a static proof."""
    if 'motion_view' not in design:
        return ''
    expressions, poses = _names(design)
    h = blake2b(digest_size=16)
    for other in _included(obj, design):
        proof28._digest(h, other.session_uid, audit28.stamp(other, {'poses': poses}),
                        np.asarray(other.matrix_world))
        keys = other.data.shape_keys
        if keys:
            proof28._digest(h, forms.field(keys.reference_key.data))
            for name in expressions:
                key = keys.key_blocks.get(name)
                if key:
                    proof28._digest(h, name, forms.field(key.data), forms.field(key.relative_key.data))
    return h.hexdigest()


def _delta(obj, name, required):
    keys = obj.data.shape_keys
    key = keys.key_blocks.get(name) if keys and keys.use_relative else None
    if not key or key == keys.reference_key:
        if required:
            raise ValueError('No relative expression key '+name+' on '+obj.name)
        return None
    weight = min(1., key.slider_max)
    if weight <= 0:
        weight = max(-1., key.slider_min)
    delta = (forms.field(key.data)-forms.field(key.relative_key.data))*weight
    if key.vertex_group:
        delta *= forms.weights(obj, key.vertex_group)[:, None]
    if not np.isfinite(delta).all():
        raise ValueError('Nonfinite expression key '+name)
    return delta


def _states(obj, before, expressions, poses, design, warnings):
    """Each point array here frames the unedited object, never the candidate."""
    states = [('rest', before, None, None)]
    for name in expressions:
        states.append(('key:'+name, before + _delta(obj, name, True), name, None))
    if not poses:
        return states, None, None
    rig = audit28._rig(obj)
    if not rig:
        raise ValueError('Motion poses require an enabled vertex-group armature')
    binding = audit28._Binding(obj, rig)
    opts = dict(poses=poses, bones=design.get('bones', {}), forward=design.get('forward', '-Y'))
    warnings.append('Rest-space linear skinning estimate, excludes modifiers, constraints and drivers')
    for name, commands, missing in rig_review.pose_set(rig, opts):
        transforms = audit28._transforms(commands)
        if not transforms.keys() & binding.weights.keys():
            raise ValueError('Pose '+name+' has no affected bone weights on '+obj.name)
        if missing:
            warnings.append('Partial '+name+' pose, missing '+', '.join(missing))
        points = binding.pose(before, transforms)
        states.append(('pose:'+name, points, None, transforms))
    return states, rig, binding


def _context(obj, design, rig, warnings):
    for other in _included(obj, design):
        binding = None
        if rig:
            if audit28._rig(other) == rig:
                binding = audit28._Binding(other, rig)
            else:
                warnings.append('Static during pose: '+other.name)
        mesh = other.data
        points = forms.field(mesh.shape_keys.reference_key.data if mesh.shape_keys else mesh.vertices)
        transform = np.asarray(obj.matrix_world.inverted() @ other.matrix_world)
        yield other, points, transform, binding


def _layer(context, key, transforms):
    other, points, matrix, binding = context
    if key is not None:
        delta = _delta(other, key, False)
        if delta is not None:
            points = points+delta
    elif transforms is not None and binding:
        points = binding.pose(points, transforms)
    return np.asarray(points@matrix[:3, :3].T+matrix[:3, 3], 'f')


def render(obj, before, after, design, path):
    """Return proof28 metadata with states as rows and comparison views as columns."""
    if Path(path).suffix.lower() != '.png':
        raise ValueError('Expected a PNG destination')
    view = design.get('motion_view')
    size = design.get('size', 224)
    forward = design.get('forward', '-Y')
    if not isinstance(view, str) or view not in proof28.ANGLES:
        raise ValueError('Use a named camera such as front or three_quarter for motion_view')
    if type(size) is not int or not 96 <= size <= 512 or forward not in ('-Y', '+Y'):
        raise ValueError('Use size 96..512 and forward -Y or +Y')
    expressions, poses = _names(design)
    before = np.asarray(before, dtype='f')
    if after is not None:
        after = np.asarray(after, dtype='f')
    for points in (before, after):
        if points is not None and (points.shape != (len(obj.data.vertices), 3) or not np.isfinite(points).all()):
            raise ValueError('Expected finite target mesh coordinates')
    wire = bool(design.get('wire'))
    material = bool(design.get('material', True)) and not wire
    layers, digest, warnings = proof28._geometry(obj, dict(design, material=material))
    if material:
        warnings.append('Approximate base colors, isolated motion before modifiers')
    if design.get('references') or design.get('section'):
        warnings.append('Use a static proof for reference or section rows')
    states, rig, binding = _states(obj, before, expressions, poses, design, warnings)
    context = list(_context(obj, design, rig, warnings))
    if len(context)+1 != len(layers):
        raise ValueError('Motion context changed during review')
    crop = np.array(proof28._crop(design.get('crop', (0, 0, 1, 1))), 'f')
    wh = crop[2:]-crop[:2]
    crop += np.r_[-(wh.max()-wh)*.5, (wh.max()-wh)*.5]
    lo = np.min([p.min(0) for _, p, _, _ in states], axis=0)
    hi = np.max([p.max(0) for _, p, _, _ in states], axis=0)
    center = proof28.focus(design,(lo+hi)*.5,before)
    span = float((hi-lo).max())*1.15
    if span <= 1e-9 or not np.isfinite(span):
        raise ValueError('Cannot frame the requested motion')
    frame = (center, span, size, crop)
    label = 'wire' if wire else 'material' if material else 'clay'
    columns = ['before_'+label] if after is None else ['before_'+label, 'after_'+label, 'drift']
    sheet = np.empty((len(states)*size, len(columns)*size, 3), 'f')
    hits, drift = 0, {}
    for row, (name, base, key, transforms) in enumerate(states):
        parts = [layers[0]]
        for layer, data in zip(layers[1:], context):
            parts.append((_layer(data, key, transforms), *layer[1:]))
        points = [base]
        if after is not None:
            points.append(binding.pose(after, transforms) if transforms is not None else base+(after-before))
        tiles = []
        band = sheet[row*size:(row+1)*size]
        for col, p in enumerate(points):
            h = blake2b(digest_size=16)
            proof28._digest(h, digest, *frame, p, *(layer[0] for layer in parts[1:]))
            token = ('motion', h.digest(), view)
            hits += int(token in proof28._CACHE)
            tile = proof28._cached(token, lambda: proof28._tile(parts, p, frame, view, forward))
            band[:, col*size:(col+1)*size] = tile[-1]
            tiles.append(tile)
        if after is not None:
            band[:, 2*size:], drift[name] = proof28._overlay(*tiles, span)
    Path(path).write_bytes(proof28.png(sheet[::-1]))
    return dict(rows=[s[0] for s in states], views=columns, motion_view=view, forward=forward,
                width=sheet.shape[1], height=sheet.shape[0], center=center.tolist(), span=span,
                crop=crop.tolist(), drift=drift, cached_tiles=hits, warnings=warnings)
