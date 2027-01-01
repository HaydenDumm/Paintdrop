"""Fixed-camera CPU proof cards for review and bounded sculpt previews.

Raw local mesh, optional context layers, no viewport or scene edits. Each tile
uses the BEFORE frame. Crops use top-left normalized coordinates. The material
row is a base-colour diagnostic, not a render of arbitrary shader graphs.
"""
from collections import OrderedDict
from hashlib import blake2b, file_digest
from pathlib import Path

import bpy
import numpy as np

from . import forms, projection
from .picture24 import png

ANGLES = {'front': 0, 'side': 90, 'three_quarter': 40, 'rear': 180,
          'back': 180, 'left': -90, 'right': 90, 'three': 40}
DEFAULT = ('front', 'side', 'three_quarter', 'rear')
_CACHE = OrderedDict()
_BUDGET = 32 * 1024**2
_BG = np.array([.125, .14, .166], 'f')


def clear():
    _CACHE.clear()
    _TEXTURES.clear()


def _cached(key, make):
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    result = make()
    _CACHE[key] = result
    while sum(sum(x.nbytes for x in item) for item in _CACHE.values()) > _BUDGET:
        _CACHE.popitem(last=False)
    return result


def _crop(box):
    l, t, r, b = map(float, box)
    if not (0 <= l < r <= 1 and 0 <= t < b <= 1 and min(r-l, b-t) >= .01):
        raise ValueError('Expected normalized crop [left,top,right,bottom] at least 1% wide and high')
    return l, t, r, b


def _references(design):
    refs = design.get('references', {})
    if not isinstance(refs, dict) or not refs.keys() <= ANGLES.keys():
        raise ValueError('references maps view names to an image path or {path,crop}')
    files = {}
    for view, spec in refs.items():
        if isinstance(spec, str):
            spec = {'path': spec}
        if not isinstance(spec, dict) or not isinstance(spec.get('path'), str):
            raise ValueError('Reference needs an image path')
        path = Path(bpy.path.abspath(spec['path']))
        if path.suffix.lower() not in ('.png', '.jpg', '.jpeg', '.webp') or not path.is_file():
            raise ValueError('Expected a PNG, JPEG or WebP reference file')
        path = path.resolve()
        # Retouched PNGs can be re-saved under the same path with preserved
        # timestamps. Fingerprint the file once per pass, even for shared crops.
        if path not in files:
            with path.open('rb') as stream:
                files[path] = file_digest(stream, 'sha256').digest()
        yield view, (str(path), files[path], _crop(spec.get('crop', (0, 0, 1, 1))))


def _reference(entry, size, crop):
    path, _, box = entry
    patch = projection._read(dict(reference=path, crop=box), size*size*4)[::-1]
    h, w = patch.shape[:2]
    patch[:, :, :3] += _BG*(1-patch[:, :, 3:])
    # Fit inside the tile without stretching the reference.
    l, t, r, b = crop
    span = max(w, h)/.91
    x = np.floor(((np.arange(size)+.5)/size*(r-l)+l-.5)*span+w/2).astype(int)
    y = np.floor(((np.arange(size)+.5)/size*(b-t)+t-.5)*span+h/2).astype(int)
    tile = np.full((size, size, 3), _BG, 'f')
    valid = np.ix_((y >= 0) & (y < h), (x >= 0) & (x < w))
    tile[valid] = patch[y[valid[0]], x[valid[1]], :3]
    return (tile,)


def _srgb(color):
    a = np.asarray(color, 'f').clip(0., 1.)
    return np.where(a < .0031308, 12.92*a, 1.055*a**(1/2.4)-.055)


_TEXTURES = OrderedDict()


def _image(image, textures):
    """Cache clean file-backed textures only. Re-read unsaved paint each time."""
    if image in textures:
        return textures[image]
    w, h = image.size
    if not 0 < w*h <= 4096**2 or sum(a.nbytes for a, _ in textures.values())+w*h*4 > 96*1024**2:
        return None
    path = Path(bpy.path.abspath(image.filepath))
    clean = image.source == 'FILE' and not image.is_dirty
    mtime = path.stat().st_mtime_ns if clean and path.is_file() else 0
    key = (image.session_uid, image.as_pointer(), str(path), mtime, w, h,
           image.colorspace_settings.name, image.alpha_mode)
    if not clean or key not in _TEXTURES:
        raw = np.empty((h, w, 4), 'f')
        image.pixels.foreach_get(raw.ravel())
        if image.is_float:
            raw[:, :, :3] = _srgb(raw[:, :, :3])
        np.clip(raw, 0, 1, out=raw)
        raw *= 255
        data = raw.astype('B')
        result = data, blake2b(data, digest_size=12).digest()
        if clean:
            _TEXTURES[key] = result
            while sum(a.nbytes for a, _ in _TEXTURES.values()) > 96*1024**2:
                _TEXTURES.popitem(last=False)
        else:
            _TEXTURES.pop(key, None)
    else:
        result = _TEXTURES[key]
        _TEXTURES.move_to_end(key)
    textures[image] = result
    return result


def _uv(socket, mesh, depth=0):
    """Loop UVs from the render layer, paint UV, projected attributes or gaze transform."""
    if depth > 8:
        return None
    node = socket.links[0].from_node if socket.is_linked else None
    if node and node.type == 'ATTRIBUTE':
        attr = mesh.attributes.get(node.attribute_name)
        if attr and attr.data_type == 'FLOAT_VECTOR':
            xyz = forms.field(attr.data, 'vector')
            if attr.domain == 'POINT':
                return xyz[forms.field(mesh.loops, 'vertex_index', 1, 'i').ravel()]
            if attr.domain == 'CORNER':
                return xyz
        return None
    if node and node.type == 'VECT_MATH':
        fn = {'ADD':np.add, 'SUBTRACT':np.subtract, 'MULTIPLY':np.multiply,
              'DIVIDE':np.divide}.get(node.operation)
        uv = _uv(node.inputs[0], mesh, depth+1)
        if fn is None or uv is None:
            return None
        b = node.inputs[1]
        if b.is_linked:
            value = b.links[0].from_node
            if value.type != 'VALUE':
                return None
            rhs = value.outputs[0].default_value
        else:
            rhs = np.asarray(b.default_value[:uv.shape[1]], 'f')
        if fn is np.divide and np.any(np.asarray(rhs) == 0):
            return None
        return fn(uv, rhs)
    if node and node.type != 'UVMAP':
        return None
    if node and node.uv_map:
        layer = mesh.uv_layers.get(node.uv_map)
    else:
        layer = next((l for l in mesh.uv_layers if l.active_render), mesh.uv_layers.active)
    return forms.field(layer.data, 'uv', 2) if layer else None


def _images(socket, seen):
    """Follow only the pigment path and ignore unrelated normal and data maps."""
    if not socket.is_linked or len(seen) > 64:
        return
    node = socket.links[0].from_node
    if node in seen:
        return
    seen.add(node)
    if node.type == 'TEX_IMAGE' and node.image:
        yield node, 1.
    elif node.type == 'GROUP' and 'Pigment' in node.inputs:
        yield from _images(node.inputs['Pigment'], seen)
    elif node.type == 'MIX_RGB':
        yield from _images(node.inputs[1], seen)
        factor = node.inputs[0]
        opacity = 1. if factor.is_linked else factor.default_value
        if factor.is_linked and factor.links[0].from_node.type == 'MIX':
            amount = factor.links[0].from_node.inputs[0]
            if not amount.is_linked:
                opacity = amount.default_value
        if opacity and node.blend_type == 'MIX':
            for other, strength in _images(node.inputs[2], seen):
                yield other, strength*opacity


def _paint(mat, mesh, textures, h):
    """Approximate paint by alpha-compositing the layers feeding Base Color."""
    color = _srgb(mat.diffuse_color[:3] if mat else (.52, .52, .52))
    tree = mat.node_tree if mat else None
    node = next((n for n in tree.nodes if n.type == 'BSDF_PRINCIPLED'), None) if tree else None
    layers = []
    if node:
        base = node.inputs['Base Color']
        if not base.is_linked:
            color = _srgb(base.default_value[:3])
        else:
            source = base.links[0].from_node
            if source.type in ('ATTRIBUTE', 'VERTEX_COLOR'):
                attr = mesh.color_attributes.get(getattr(source, 'attribute_name', '') or
                                                 getattr(source, 'layer_name', ''))
                if attr and attr.domain in ('POINT', 'CORNER'):
                    values = _srgb(forms.field(attr.data, 'color', 4)[:, :3])
                    _digest(h, attr.domain, values)
                    layers.append((attr.domain, values, 1.))
            for image, opacity in _images(base, set()):
                uv = _uv(image.inputs[0], mesh)
                if uv is None:
                    continue
                result = _image(image.image, textures)
                if result is not None:
                    data, digest = result
                    _digest(h, uv, data.shape, digest, opacity)
                    layers.append((uv, data, opacity))
    _digest(h, color)
    return color, layers


def _digest(h, *parts):
    for part in parts:
        if isinstance(part, np.ndarray):
            h.update(str((part.shape, part.dtype)).encode())
            h.update(np.ascontiguousarray(part))
        else:
            h.update(repr(part).encode())


def _geometry(obj, design, for_stamp=False):
    """Create ephemeral arrays. Never retain an RNA handle across calls."""
    include = design.get('include', [])
    if not isinstance(include, (tuple, list)) or len(include) > 64:
        raise ValueError('include expects up to 64 mesh names')
    objects = [obj]
    for name in include:
        other = bpy.context.scene.objects.get(name)
        if not other or other.type != 'MESH':
            raise ValueError('Missing mesh '+str(name))
        if other not in objects:
            objects.append(other)
    if sum(len(o.data.loop_triangles) for o in objects) > 1500000:
        raise ValueError('Review a smaller set of meshes (1.5M triangles max)')
    layers, textures, warnings = [], {}, []
    h = blake2b(digest_size=16)
    material = design.get('material', True)
    wire = design.get('wire', False)
    _digest(h, material, wire, design.get('forward', '-Y'))
    for o in objects:
        mesh = o.data
        points = None
        if o != obj:
            m = np.array(obj.matrix_world.inverted()@o.matrix_world)
            points = np.asarray(forms.coords(o)@m[:3, :3].T+m[:3, 3], 'f')
            _digest(h, o.session_uid, o.data.session_uid, m)
        faces = forms.faces(o)
        loops = forms.field(mesh.loop_triangles, 'loops', 3, 'i')
        polygons = forms.field(mesh.loop_triangles, 'polygon_index', 1, 'i').ravel()
        if not len(faces):
            if o == obj:
                raise ValueError('A proof requires faces')
            continue
        slots = forms.field(mesh.polygons, 'material_index', 1, 'i').ravel()[polygons]
        mask = None
        if wire:
            # Draw native polygon edges only, omitting internal triangulation.
            counts = forms.field(mesh.polygons, 'loop_total', 1, 'i').ravel()[polygons]
            delta = np.abs(loops[:, [1, 2, 0]]-loops[:, [2, 0, 1]])
            mask = (delta == 1) | (delta == counts[:, None]-1)
        smooth = forms.field(mesh.polygons, 'use_smooth', 1, '?').ravel()[polygons]
        if for_stamp and o == obj:
            # Moving a point can change the internal triangulation of an n-gon.
            # Use authored loops, not triangles, for the concurrent-edit guard.
            _digest(h, o.name, forms.field(mesh.loops, 'vertex_index', 1, 'i'),
                    forms.field(mesh.polygons, 'material_index', 1, 'i'),
                    forms.field(mesh.polygons, 'use_smooth', 1, '?'))
        else:
            _digest(h, o.name, points, faces, loops, slots, mask, smooth)
        paints = {}
        if material:
            for index in np.unique(slots):
                mat = o.material_slots[int(index)].material if index < len(o.material_slots) else None
                if mat:
                    _digest(h, mat.session_uid, tuple(mat.diffuse_color))
                paints[int(index)] = _paint(mat, mesh, textures, h)
        if any(m.show_viewport for m in o.modifiers):
            warnings.append('Base geometry shown before modifiers')
        layers.append((points, faces, loops, slots, mask, smooth, paints))
    return layers, h.hexdigest(), sorted(set(warnings))


def stamp(obj, design):
    """Fingerprint proof dependencies. Caller also checks the edited mesh revision."""
    _, digest, _ = _geometry(obj, design, for_stamp=True)
    h = blake2b(digest_size=16)
    _digest(h, digest, sorted(_references(design)))
    return h.hexdigest()


def _project(points, center, span, size, crop, view, forward):
    a = np.radians(ANGLES[view] + (180 if forward == '+Y' else 0))
    c, s = np.cos(a), np.sin(a)
    # Camera-space +X right, +Y up, +Z towards viewer.
    orientation = np.array(((c, 0, s), (s, 0, -c), (0, 1, 0)), 'f')
    v = (points-center)@orientation
    if ANGLES[view] == 40:
        # Fixed perspective, camera 3.4 frame widths from the target.
        w = 1/np.maximum(1-v[:, 2]/(3.4*span), .02)
    else:
        w = np.ones(len(v), 'f')
    uv = v[:, :2]*w[:, None]*np.array((1/span, -1/span), 'f')+.5
    xy = (uv-crop[:2])*(size/(crop[2:]-crop[:2]))-.5
    return xy, v, w


def _colors(paints, ids, faces, loops, slots, weights):
    result = np.empty((len(ids), 3), 'f')
    for slot, (color, layers) in paints.items():
        select = slots[ids] == slot
        if not select.any():
            continue
        idx = ids[select]
        rgb = np.full((len(idx), 3), color, 'f')
        for source, values, strength in layers:
            if isinstance(source, str):
                corners = faces[idx] if source == 'POINT' else loops[idx]
                rgb = np.einsum('ijk,ij->ik', values[corners], weights[select])
                continue
            uv = np.einsum('ijk,ij->ik', source[loops[idx]], weights[select])
            h, w = values.shape[:2]
            u, v = ((uv[:, :2] % 1.)*[w, h]).astype(int).T
            sample = values[v % h, u % w].astype('f') / 255.
            amount = strength*sample[:, 3:]
            if uv.shape[1] == 3:
                amount *= uv[:, 2:].clip(0., 1.)
            rgb += (sample[:, :3]-rgb)*amount
        result[select] = rgb
    return result


def _tile(layers, points, frame, view, forward):
    center, span, size, crop = frame
    depth = np.full((size, size), -np.inf, 'f')
    clay = np.full((size, size, 3), _BG, 'f')
    material = clay.copy() if layers[0][-1] else None
    wire = clay.copy() if layers[0][4] is not None else None
    for positions, faces, loops, slots, mask, smooth, paints in layers:
        p = positions if positions is not None else points
        pix, v, w = _project(p, center, span, size, crop, view, forward)
        normal = np.cross(v[faces[:, 1]]-v[faces[:, 0]], v[faces[:, 2]]-v[faces[:, 0]])
        normals = np.zeros_like(v)
        for i in faces.T:
            np.add.at(normals, i, normal)
        normals = projection._unit(normals)
        tris = pix[faces]
        for ids, x, y, b in projection._samples(tris, size, 0, size):
            wb = b*w[faces[ids]]
            wb /= wb.sum(1, keepdims=True)
            z = np.einsum('ij,ij->i', wb, v[faces[ids], 2])
            np.maximum.at(depth, (y, x), z)
            keep = depth[y, x] == z
            if not keep.any():
                continue
            idx, x, y, weights = ids[keep], x[keep], y[keep], wb[keep]
            n = np.einsum('ijk,ij->ik', normals[faces[idx]], weights)
            flat = ~smooth[idx]
            n[flat] = normal[idx[flat]]
            n = projection._unit(n)
            n[n[:, 2] < 0] *= -1
            light = np.maximum(0, n@np.array([-.45, .56, .695], 'f'))
            tone = (.34 + .56*light + .08*(1-n[:, 2])**3)[:, None]
            clay[y, x] = tone*np.array([1, .989, .96], 'f')
            if paints:
                material[y, x] = _colors(paints, idx, faces, loops, slots, weights)*(.46+.62*tone)
            if wire is not None:
                wire[y, x] = clay[y, x]*.9
                line = (mask[idx] & (b[keep] < .054)).any(1)
                wire[y[line], x[line]] = [.045, .085, .13]
    return tuple(a for a in (depth, clay, material, wire) if a is not None)

def _section(points, faces, frame, section):
    """Cut triangles at an axis-aligned plane and draw the actual profile."""
    center, span, size, crop = frame
    axis = ('x', 'y', 'z').index(section.get('axis', 'z'))
    value = float(section['value'])
    if not np.isfinite(value):
        raise ValueError('section value must be finite')
    d = points[:, axis]-value
    sign = d[faces] >= 0
    rows = faces[sign.any(1) & ~sign.all(1)]
    result = np.full((size, size, 3), _BG, 'f')
    if not len(rows):
        return result
    other = np.roll(rows, 1, axis=1)
    cross = (d[rows] >= 0) != (d[other] >= 0)
    i, j = rows[cross], other[cross]
    v = points[i] + (points[j]-points[i])*(d[i]/(d[i]-d[j]))[:, None]
    xy = (v-center)[:, [k for k in range(3) if k != axis]]
    xy = xy*np.array([1, -1])/span+.5
    lines = ((xy-crop[:2])*size/(crop[2:]-crop[:2])).reshape(-1, 2, 2)
    for a, b in lines:
        length = min(int(np.abs(b-a).max())+2, 4*size)
        x, y = np.linspace(a, b, length).astype(int).T
        valid = (x >= 0) & (x < size) & (y >= 0) & (y < size)
        result[y[valid], x[valid]] = [.35, .94, .98]
    return result


def _overlay(before, after, span):
    a, b = before[0], after[0]
    base, edit = np.isfinite(a), np.isfinite(b)
    both = base & edit
    delta = np.zeros_like(a)
    np.subtract(b, a, out=delta, where=both)
    result = before[1]*.74
    weight = (np.abs(delta)/(.015*span)).clip(0, 1)[:, :, None]
    new = np.where((delta > 0)[:, :, None], [.15, 1, .81], [1, .39, .24])
    result = result*(1-weight)+new*weight
    result[base & ~edit] = (1, .39, .24)
    result[edit & ~base] = (.15, 1, .81)
    return result, dict(removed_px=int((base & ~edit).sum()),
                        added_px=int((edit & ~base).sum()),
                        max_depth_local=float(np.abs(delta).max()))


def focus(design, default, points):
    """Follow the same local feature into every view instead of cutting off profiles."""
    if 'focus' not in design:
        return default
    point=np.asarray(design['focus'],dtype=float)
    if point.shape!=(3,) or not np.isfinite(point).all():
        raise ValueError('focus needs local XYZ')
    margin=.05*float(np.ptp(points,axis=0).max())
    if np.any(point < points.min(0)-margin) or np.any(point > points.max(0)+margin):
        raise ValueError('focus is outside the target mesh')
    return point.astype('f')


def _frames(views, center, span, crop, forward):
    """Tile-to-local orthographic mapping consumed by brush28.contour."""
    frames = {}
    for view in views:
        angle = (ANGLES[view]+(180 if forward == '+Y' else 0)) % 360
        if angle % 90:
            continue  # perspective tiles have no linear contour map
        local, origin = {
            0: ('front', center[0]), 180: ('back', -center[0]),
            90: ('right', center[1]), 270: ('left', -center[1])
        }[angle]
        l, t, r, b = map(float, crop)
        u, z = float(origin), float(center[2])
        frames[view] = dict(view=local, frame=[u+(l-.5)*span, z+(.5-b)*span,
                                              u+(r-.5)*span, z+(.5-t)*span])
    return frames


def render(obj, before, after, design, path):
    """Render a PNG and return compact JSON metadata, leaving Blender untouched."""
    if Path(path).suffix.lower() != '.png':
        raise ValueError('Expected a PNG destination')
    size = design.get('size', 224)
    if type(size) is not int or not 96 <= size <= 512:
        raise ValueError('Proof size must be 96..512')
    views = design.get('views', list(DEFAULT))
    if not isinstance(views, (list, tuple)) or not 1 <= len(views) <= 4 or not set(views) <= ANGLES.keys():
        raise ValueError('Expected one to four known views')
    crop = np.array(_crop(design.get('crop', (0, 0, 1, 1))), 'f')
    # Center a square around a rectangular crop, never distort the sculpt.
    wh = crop[2:]-crop[:2]
    pad = (wh.max()-wh)/2
    crop[:2] -= pad
    crop[2:] += pad
    forward = design.get('forward', '-Y')
    if forward not in ('-Y', '+Y'):
        raise ValueError('forward must be +Y or -Y')
    refs = dict(_references(design))
    layers, digest, warnings = _geometry(obj, design)
    if design.get('material', True):
        warnings.append('Approximate base colors only, no procedural shaders or scene lights')
    if refs:
        warnings.append('Check reference pose, crop and lens manually before judging proportions')
    points = [np.ascontiguousarray(p, dtype='f') for p in (before, after) if p is not None]
    for p in points:
        if p.shape != (len(obj.data.vertices), 3) or not np.isfinite(p).all():
            raise ValueError('Expected finite target mesh coordinates')
    bounds = points[0]
    center = focus(design, (bounds.min(0)+bounds.max(0))*.5, bounds)
    if refs and 'focus' in design:
        warnings.append('Reference crops are independent of local focus. Verify framing.')
    span = float(np.ptp(bounds, axis=0).max())*1.10
    if span <= 1e-9:
        raise ValueError('Cannot frame a zero-size mesh')
    frame = (center, span, size, crop)
    images = []
    drift = {}
    if refs:
        images.append(('reference', [
            _cached((refs[v], size, tuple(crop)), lambda: _reference(refs[v], size, crop))[0]
            if v in refs else np.full((size, size, 3), _BG, 'f') for v in views]))
    labels = ['clay']
    if design.get('material', True):
        labels.append('material')
    if design.get('wire'):
        labels.append('wire')
    prior = None
    hits = 0
    for name, p in zip(('before', 'after'), points):
        h = blake2b(digest_size=16)
        _digest(h, digest, p, *frame)
        tiles = []
        for v in views:
            key = (h.digest(), v)
            hits += int(key in _CACHE)
            tiles.append(_cached(key, lambda: _tile(layers, p, frame, v, forward)))
        for i, label in enumerate(labels, 1):
            images.append((name+'_'+label, [tile[i] for tile in tiles]))
        if prior is not None:
            colors = []
            for v, old, new in zip(views, prior, tiles):
                shade, stats = _overlay(old, new, span)
                colors.append(shade)
                drift[v] = stats
            images.append(('drift', colors))
        prior = tiles
    rows = [k for k, _ in images]
    section = design.get('section')
    if section:
        cuts = [_section(p, layers[0][1], frame, section) for p in points]
        rows.append('section')
        if len(views) == 1 and len(cuts) == 2:
            rows.append('section_after')
            images.extend([('', [cut]) for cut in cuts])
        else:
            images.append(('', cuts+[np.full_like(cuts[0], _BG)]*(len(views)-len(cuts))))
    sheet = np.empty((len(rows)*size, len(views)*size, 3), 'f')
    for row, (_, tiles) in enumerate(images):
        for col, tile in enumerate(tiles):
            sheet[row*size:(row+1)*size, col*size:(col+1)*size] = tile
    Path(path).write_bytes(png(sheet[::-1]))
    return dict(rows=rows, views=list(views), forward=forward, width=sheet.shape[1], height=sheet.shape[0],
                center=center.tolist(), span=span, crop=crop.tolist(), drift=drift,
                frames=_frames(views, center, span, crop, forward),
                cached_tiles=hits, warnings=warnings)
