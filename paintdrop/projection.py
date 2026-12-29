"""Orthographic multiview paint transfer. Runs only in a background Blender.

Crop boxes in reference images are normalized left/top/right/bottom of the
object's full mesh extent. The character faces local -Y. Texture arrays use
Blender's bottom-up layout. An RGBA cutout can exclude occluders or markings.
"""

import bpy
import numpy as np


# Horizontal axis, rightward sign, depth axis, nearer sign. Up is +Z.
_AXES = {'front': (0, 1, 1, -1), 'back': (0, -1, 1, 1),
         'right': (1, 1, 0, 1), 'left': (1, -1, 0, -1)}
_BATCH = 131072
_LUMA = np.array((.2126, .7152, .0722), 'f')


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-15)


def _samples(tris, width, bottom, top):
    """Yield covered integer pixel centers and barycentrics in bounded chunks.

    Prefix offsets split even one atlas-sized triangle across several chunks.
    Shared edges and mirrored islands are resolved by weighted accumulation.
    """
    low = np.maximum(np.ceil(tris.min(1)).astype('i'), (0, bottom))
    high = np.minimum(np.floor(tris.max(1)).astype('i'), (width - 1, top - 1))
    size = np.maximum(high - low + 1, 0)
    origin, b, c = tris.transpose(1, 0, 2)
    u, v = b - origin, c - origin
    det = u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0]
    count = (size[:, 0]*size[:, 1]) * (np.abs(det) > 1e-10)
    ids = np.flatnonzero(count)
    if not len(ids):
        return
    end = np.cumsum(count[ids], dtype=np.int64)
    if end[-1] > 512_000_000:
        raise ValueError('Excessive overlapping triangles. Check the target topology and UVs.')
    for start in range(0, int(end[-1]), _BATCH):
        pos = np.arange(start, min(start + _BATCH, end[-1]))
        # Prefix spans are already sorted. Expand just the current batch's
        # runs instead of binary-searching the triangle for every pixel.
        first, last = np.searchsorted(end, (start, pos[-1]), side='right')
        span = end[first:last+1]
        lengths = np.diff(span, prepend=start)
        lengths[-1] -= span[-1] - pos[-1] - 1
        idx = np.repeat(ids[first:last+1], lengths)
        offset = pos - np.repeat(span, lengths) + count[idx]
        y, x = np.divmod(offset, size[idx, 0])
        x += low[idx, 0]
        y += low[idx, 1]
        dx = x.astype('f') - origin[idx, 0]
        dy = y.astype('f') - origin[idx, 1]
        s = (dx*v[idx, 1] - dy*v[idx, 0])/det[idx]
        t = (u[idx, 0]*dy - u[idx, 1]*dx)/det[idx]
        ok = (s >= -1e-6) & (t >= -1e-6) & (s+t <= 1.000001)
        if ok.any():
            yield idx[ok], x[ok], y[ok], np.stack((1-s[ok]-t[ok], s[ok], t[ok]), axis=1)


def _box_sum(a, r):
    for axis in (0, 1):
        pads = [(0, 0), (0, 0)]
        pads[axis] = (r+1, r)
        total = np.cumsum(np.pad(a, pads), axis=axis, dtype=np.float64)
        a = (
            total[2*r+1:] - total[:-2*r-1] if axis == 0 else
            total[:, 2*r+1:] - total[:, :-2*r-1]).astype('f')
    return a


def _read(entry, pixel_limit):
    ref = bpy.data.images.load(entry['reference'], check_existing=False)
    try:
        w, h = ref.size
        if min(w, h) < 2 or w*h > 4096**2 or ref.is_float:
            raise ValueError('Use a byte reference image up to 16 megapixels')
        l, t, r, b = entry['crop']
        if not (0 <= l < r <= 1 and 0 <= t < b <= 1):
            raise ValueError('Expected a normalized reference crop')
        x0, x1, y0, y1 = round(l*w), round(r*w), h-round(b*h), h-round(t*h)
        if min(x1-x0, y1-y0) < 2:
            raise ValueError('View crop is too narrow')
        buf = np.empty((h, w, 4), 'f')
        ref.pixels.foreach_get(buf.ravel())
        patch = buf[y0:y1, x0:x1]
        # Downsample premultiplied RGB to keep transparent fringes out.
        patch[:, :, :3] *= patch[:, :, 3:]
        while patch.shape[0]*patch.shape[1] > pixel_limit:
            axis = int(patch.shape[1] > patch.shape[0])
            a = np.swapaxes(patch, axis, 0)
            tmp = a[::2].copy()
            tmp[:len(a)//2] += a[1::2]
            tmp[:len(a)//2] *= .5
            patch = np.swapaxes(tmp, axis, 0)
        return patch.copy(order='C')
    finally:
        bpy.data.images.remove(ref)


def _swatch_filter(ref, swatch):
    """Use an explicit material sample to suppress unrelated layers in opaque art.

    Preserve local light/dark fabric variation while rejecting very different
    hues or substantially brighter backgrounds. Apply before filtering so the
    rejected colors cannot leak through bilinear taps or low-frequency light.
    """
    if swatch is None:
        return
    base = np.asarray(swatch, 'f') / 255.
    if base.shape != (3,) or not np.all((0 <= base) & (base <= 1)):
        raise ValueError('Invalid swatch RGB')
    base_light = base @ _LUMA
    for y in range(0, len(ref), 128):
        tile = ref[y:y+128]
        rgb = tile[:, :, :3]/np.maximum(tile[:, :, 3:], 1e-6)
        light = rgb @ _LUMA
        gain = (light+.18)/(base_light+.18)
        residual = rgb-light[:, :, None] - (base-base_light)*gain[:, :, None]
        chroma = np.max(np.abs(residual), axis=2) / gain
        keep = np.clip((.038-chroma)/.022, 0, 1)
        keep *= np.clip((.25-np.abs(light-base_light))/.12, 0, 1)
        tile *= (keep*keep*(3-2*keep))[:, :, None]


def _cloth_tone(ref):
    """Transfer broad clothing tones without printing a second set of seams.

    Explicit samples enable conservative retouching of already painted fabric.
    A smoothed support mask shrinks narrow fragments of rejected accessories.
    """
    alpha = ref[:, :, 3]
    r = max(1, min(alpha.shape)//36)
    support = _box_sum(alpha, r)
    confidence = np.clip((support/(2*r+1)**2 - .55)/.4, 0, 1)
    confidence = confidence*confidence*(3-2*confidence)
    for c in range(3):
        tone = _box_sum(ref[:, :, c], r) / np.maximum(support, 1e-6)
        ref[:, :, c] = tone * alpha
    ref *= confidence[:, :, None]


def _view(entry, vertex, faces, pixel_limit, swatch, cloth):
    """Rasterize all faces, including other material slots, into a Z buffer."""
    horizontal, sign, axis, front = _AXES[entry['view']]
    extent = np.ptp(vertex, axis=0)
    span = extent[[horizontal, 2]]
    if span.min() <= 1e-10:
        raise ValueError('View is edge-on to the object')
    ref = _read(entry, pixel_limit)
    h, w = ref.shape[:2]
    uv = vertex[:, [horizontal, 2]]
    uv = (uv - uv.min(0))/span
    if sign < 0:
        uv[:, 0] = 1 - uv[:, 0]
    uv = uv*np.array([w, h], 'f') - .5
    z = vertex[:, axis] * front
    depth = np.full((h, w), -np.inf, 'f')
    for idx, x, y, bary in _samples(uv[faces], w, 0, h):
        near = np.einsum('ij,ij->i', bary, z[faces[idx]])
        np.maximum.at(depth, (y, x), near)
    # Reduce broad painted lighting without flattening seams, stripes or folds.
    # Never sample the backdrop through the silhouette, even in an opaque JPG.
    ref[~np.isfinite(depth)] = 0
    _swatch_filter(ref, swatch)
    if cloth:
        _cloth_tone(ref)
    alpha = ref[:, :, 3]
    valid = alpha > .5
    if valid.any():
        luma = ref[:, :, :3] @ _LUMA
        mean = np.median(luma[valid]/alpha[valid])
        radius = max(2, min(w, h)//16)
        low = _box_sum(luma, radius)/np.maximum(_box_sum(alpha, radius), 1e-6)
        shift = np.clip((mean-low)*.18, -.045, .045) * alpha
        ref[:, :, :3] += shift[:, :, None]
        np.clip(ref[:, :, :3], 0, alpha[:, :, None], out=ref[:, :, :3])
    return dict(name=entry['view'], ref=ref, depth=depth, coord=np.column_stack((uv, z)),
                axis=axis, sign=front, pitch=span/np.array((w, h), 'f'),
                horizontal=horizontal, right=sign, epsilon=max(extent)*2e-6)


def _shade(view, ids, bary, normals, face_normals):
    """Project a UV batch into one view, respecting orientation and occlusion."""
    axis, sign = view['axis'], view['sign']
    facing = face_normals[:, axis]*sign
    smooth = normals[:, axis]*sign
    # Smooth normals soften boundaries between views. The geometric normal
    # decides backface rejection and the depth slope at each sample.
    front = np.flatnonzero(facing > .007)
    if not len(front):
        return
    xy = np.einsum('ij,ijk->ik', bary[front], view['coord'][ids[front]])
    ref = view['ref']
    h, w = ref.shape[:2]
    x = xy[:, 0].clip(0, w-1)
    y = xy[:, 1].clip(0, h-1)
    ix, iy = np.rint(x).astype('i'), np.rint(y).astype('i')
    z = view['depth'][iy, ix]
    # Depth slack follows the projected plane across the actual subpixel offset.
    # This avoids a large generic bias which would paint through thin layers.
    n = face_normals[front]
    dx = np.abs((x-ix)*n[:, view['horizontal']])*view['pitch'][0]
    dy = np.abs((y-iy)*n[:, 2])*view['pitch'][1]
    tol = (dx+dy)/facing[front] + view['epsilon']
    visible = np.isfinite(z) & (xy[:, 2] >= z-tol)
    if not visible.any():
        return
    keep = front[visible]
    x, y = x[visible], y[visible]
    x0, y0 = x.astype('i'), y.astype('i')
    x1, y1 = np.minimum(x0+1, w-1), np.minimum(y0+1, h-1)
    u = (x-x0.astype('f'))[:, None]
    v = (y-y0.astype('f'))[:, None]
    # Even a visible sample may straddle a different layer at the edge of an
    # occluder. Compare each tap against the continuation of this face's plane.
    # Reject taps across a depth jump before mixing their premultiplied colors.
    nx = face_normals[keep, view['horizontal']] * view['pitch'][0] * view['right']
    ny = face_normals[keep, 2] * view['pitch'][1]
    limit = xy[visible, 2] + .25*min(view['pitch']) + view['epsilon']
    def tap(r, c, kernel):
        plane = limit - (nx*(c-x) + ny*(r-y))/facing[keep]
        weight = kernel * (view['depth'][r, c] <= plane)[:, None]
        return ref[r, c]*weight
    rgba = (tap(y0, x0, (1-v)*(1-u)) + tap(y0, x1, (1-v)*u) +
            tap(y1, x0, v*(1-u)) + tap(y1, x1, v*u))
    angle = np.maximum(.8*smooth[keep]+.2*facing[keep], 0)
    return keep, rgba, angle**2


def _bleed(image, mask, area, touched):
    """Extend colors up to four texels into the permitted UV gutters only."""
    source = touched.copy()
    outside = area & ~mask
    for _ in range(4):
        added = np.zeros_like(source)
        for src, dst in ((np.s_[1:, :], np.s_[:-1, :]), (np.s_[:-1, :], np.s_[1:, :]),
                         (np.s_[:, 1:], np.s_[:, :-1]), (np.s_[:, :-1], np.s_[:, 1:])):
            take = source[src] & outside[dst] & ~source[dst] & ~added[dst]
            if take.any():
                image[dst][:, :, :3][take] = image[src][:, :, :3][take]
                added[dst] |= take
        if not added.any():
            break
        source |= added


def project(data, options, image, mask, area=None):
    """Blend visible views in UV space and return JSON-safe diagnostic counts."""
    entries = options.get('views', [])
    if not entries:
        return {}
    names = [e['view'] for e in entries]
    if len(names) != len(set(names)) or not set(names) <= _AXES.keys():
        raise ValueError('Use at most one reference for each front/back/left/right view')
    strength = float(options.get('strength', .5))
    if not 0 <= strength <= 1:
        raise ValueError('Invalid projection strength')
    v = np.asarray(data['v'], dtype='f')
    f = data['f']
    all_f = data['all_f']
    h, w = mask.shape
    uv = data['uv'] * np.array((w, h), 'f') - .5
    if len(f) != len(uv) or not np.isfinite(v).all() or not np.isfinite(uv).all():
        raise ValueError('Invalid projection geometry')
    cloth = options.get('swatch_rgb') is not None and (
        options.get('weave') or options.get('fabric') in ('denim', 'canvas', 'knit', 'satin'))
    views = [_view(e, v, all_f, (2048**2)//len(names), options.get('swatch_rgb'), cloth)
             for e in entries]
    p, q, r = v[f].transpose(1, 0, 2)
    face_normals = _unit(np.cross(q-p, r-p))
    smooth = np.zeros_like(v)
    for k in range(3):
        np.add.at(smooth, f[:, k], face_normals)
    smooth = _unit(smooth)
    touched = np.zeros_like(mask)
    hits = dict.fromkeys(names, 0)
    errors = np.zeros(2)
    # Accumulate all view and stacked island contributions before painting.
    # The full atlas never needs a second floating-point color buffer.
    rows = max(1, 524288//w)
    if cloth:
        # Preserve high-frequency painted details by changing only local tone.
        source = np.empty((h, w), 'f')
        for y in range(0, h, rows):
            source[y:y+rows] = image[y:y+rows, :, :3] @ _LUMA
    for y0 in range(0, h, rows):
        y1 = min(h, y0 + rows)
        accum = np.zeros((y1-y0, w, 4), 'f')
        angular = np.zeros((y1-y0, w), 'f')
        for idx, x, y, bary in _samples(uv, w, y0, y1):
            active = mask[y, x]
            if not active.any():
                continue
            idx, x, y, bary = idx[active], x[active], y[active], bary[active]
            ids = f[idx]
            normals = _unit(np.einsum('ij,ijk->ik', bary, smooth[ids]))
            flat = face_normals[idx]
            for view in views:
                result = _shade(view, ids, bary, normals, flat)
                if result is None:
                    continue
                keep, rgba, weight = result
                contribution = rgba*weight[:, None]
                hits[view['name']] += int((contribution[:, 3] > 1e-5).sum())
                at = (y[keep]-y0, x[keep])
                np.add.at(accum, at, contribution)
                np.add.at(angular, at, weight)
        take = accum[:, :, 3] > 1e-5
        if not take.any():
            continue
        touched[y0:y1] = take
        samples = accum[take]
        color = samples[:, :3]/samples[:, 3:]
        # Reduce the effect around grazing angles and translucent cutouts.
        opacity = strength * samples[:, 3:] / np.maximum(angular[take, None], .55)
        rgb = image[y0:y1, :, :3]
        old = rgb[take]
        if cloth:
            r = max(1, min(w,h)//100)
            start, end = max(0, y0-r), min(h, y1+r)
            band = slice(y0-start, y1-start)
            area_mask = mask[start:end]
            low = _box_sum(source[start:end]*area_mask, r)[band]
            low /= np.maximum(_box_sum(area_mask, r)[band], 1)
            base = old + (low[take]-old@_LUMA)[:, None]
            adjustment = np.clip(color - base, -.055, .055)
            new = np.clip(old + adjustment*opacity, 0, 1)
        else:
            new = old + (color-old)*opacity
        rgb[take] = new
        errors += [abs(old-color).sum(dtype='d'), abs(new-color).sum(dtype='d')]
    count = int(touched.sum())
    if not count:
        raise ValueError('No matching samples. Check crop, winding, swatch and view directions.')
    if area is not None:
        _bleed(image, mask, area, touched)
    return dict(projected_texels=count, view_hits=hits,
                projection_error_255=np.round(errors*(255/(count*3)), 2).tolist())
