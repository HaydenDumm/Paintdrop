"""One guide can carry two or three contiguous, tapered tips.

Split the oval cross-section by inserting a seam at a ring, then loft each
part separately. The seam vertices belong to both parts. No interior faces,
coincident shells, independent child roots or additional swing bones.
"""
import numpy as np


def plan(settings, rows, sides):
    """Return (split row, child count, rim steps) or None for the simple LOD."""
    count = max(0, min(2, round(settings.get('forks', 0))))
    if not count or rows < 9 or sides < 8 or settings.get('braid', 0) > .5:
        return None
    steps = max(1, round(sides * .16))
    cut = int(round((rows - 1) * np.clip(settings.get('split', .59), .35, .76)))
    return min(rows - 5, cut), count, steps


def extra(settings, rows, sides):
    """Additional triangle cost for the export reducer, exactly 2 per new vertex."""
    spec = plan(settings, rows, sides)
    if not spec:
        return 0
    cut, count, _ = spec
    return 2 * count * (1 + 4 * (rows - 1 - cut))


def fork(v, f, uv, rows, settings, collider):
    sides = len(v) // rows
    spec = plan(settings, rows, sides)
    if not spec:
        return v, f, uv
    cut, count, k = spec
    ring = v.reshape(rows, sides, 3)
    middle = sides // 2
    last = sides * (cut + 1)
    # Keep all root rings and the root cap. Remove every face past the fork.
    keep = np.r_[0:cut*sides, (rows-1)*sides:(rows-1)*sides+middle-1]
    vertices, faces, coords = [v[:last]], [f[keep]], [uv[keep]]
    idx = np.arange(sides) + cut*sides
    left = count == 2 or settings.get('sweep', 1) >= 0
    right = count == 2 or not left
    parts = []
    if left:
        vertices.append((ring[cut, [k, -k]].mean(axis=0))[None])
        parts.append((-1, np.r_[idx[:k+1], last, idx[-k:]], 0, k))
        last += 1
    body = np.r_[last-1, idx[k:sides-k+1]] if left else idx
    if right:
        vertices.append((ring[cut, [middle-k, middle+k]].mean(axis=0))[None])
        parts.append((1, np.r_[last, idx[middle-k:middle+k+1]], middle-k, middle))
        body = np.r_[body[:len(body)//2-k+1], last, body[len(body)//2+k:]]
        last += 1
    parts.append((0, body, k if left else 0, middle-k if right else middle))

    # Shorter, swept secondary tips follow the primary's frame and turn with it.
    span = rows - 1 - cut
    t = np.arange(1, span+1) / span
    ease = t*t*(3-2*t)
    strength = float(np.clip(abs(settings.get('sweep', 1)), 0., 1.))
    rim = ring[cut, middle] - ring[cut, 0]
    width0 = np.linalg.norm(rim)
    lengths = np.arange(cut, rows) / (rows-1)
    for sign, root, a, b in parts:
        size = len(root)
        # Interpolate the deformed cross-sections, not the original guide.
        shortening = (.18 if sign*settings.get("sweep", 1) < 0 else .29) if sign else 0.
        position = (t-shortening*t*t)*span+cut
        base = np.minimum(position.astype(int), rows-2)
        sample = ring[base]+(position-base)[:, None, None]*(ring[base+1]-ring[base])
        axis = sample[:, middle] - sample[:, 0]
        width = np.maximum(np.linalg.norm(axis, axis=1), 1e-7)
        axis /= width[:, None]
        mid = .5*(sample[:, 0]+sample[:, middle])
        offset = sample-mid[:, None]
        along = np.sum(offset*axis[:, None], axis=2)
        residual = offset-along[..., None]*axis[:, None]
        high = residual[:, 1:middle].mean(axis=1)
        low = residual[:, middle+1:].mean(axis=1)
        normal = high-low
        depth = np.maximum(np.linalg.norm(normal, axis=1), 1e-7)
        normal /= depth[:, None]
        # Use the measured section at the division, including any head curvature.
        u0 = np.sum((sample[:, a]-mid)*axis, axis=1)
        u1 = np.sum((sample[:, b]-mid)*axis, axis=1)
        half = .5*(u1-u0)
        centre = .5*(u0+u1)
        if sign:
            half *= 1-.98*t**2.5
            centre += sign*width0*(.10+.20*strength)*ease
            lift = depth*(.45+strength*.9)*ease
            thickness = depth*(.6-.58*t**2.3)
        else:
            lift = .12*depth
            thickness = depth
        angle = np.pi*(1-2*np.arange(size)/size)
        x, y = np.cos(angle), np.sin(angle)
        y = np.where(y >= 0, y, .36*y)
        pos = (mid[:, None] + axis[:, None]*(centre[:, None]+half[:, None]*x)[..., None]
               + normal[:, None]*(lift[:, None]+thickness[:, None]*y)[..., None])
        # Match the incoming profile before the child emerges from the shared edge.
        source = root-cut*sides
        carried = sample[:, np.clip(source, 0, sides-1)]
        seam = np.flatnonzero(source>=sides)
        for col in seam:
            j = k if (col==0 and not sign) or sign<0 else middle-k
            carried[:, col] = sample[:, [j, -j]].mean(axis=1)
        blend = np.minimum(1., t*2.7)[:, None, None]
        pos = carried+(pos-carried)*blend
        if collider is not None and collider.grid is not None:
            pos = collider.push(pos.reshape(-1, 3), .0004).reshape(pos.shape)
        vertices.append(pos.reshape(-1, 3))
        rings = np.vstack((root, np.arange(size*span).reshape(span, size)+last))
        last += size*span
        c = np.arange(size)
        d = (c+1) % size
        quads = np.stack([rings[:-1, d], rings[1:, d], rings[1:, c], rings[:-1, c]], -1)
        faces.append(quads.reshape(-1, 4))
        # The children share one continuous brush strip and animation weights.
        u = np.linspace(a/sides, b/sides, size//2+1)
        # Discontinuous U at each rim so the underside never crosses a strip.
        front = np.stack(np.meshgrid(u, lengths), axis=-1)
        back = np.stack(np.meshgrid(1-u[::-1], lengths), axis=-1)
        lo = np.concatenate([front[:, :-1], back[:, :-1]], axis=1)
        hi = np.concatenate([front[:, 1:], back[:, 1:]], axis=1)
        # At the fork use the exact incoming U for every old vertex.
        # This keeps brush marks continuous across all the shared edges.
        for strip, col in ((lo, c), (hi, d)):
            old = source[col]
            incoming = np.where((old==0)&(c>=size//2), sides, old)/sides
            incoming = np.where(old<sides, incoming, strip[0,:,0])
            fade = np.minimum(1., np.arange(span+1)/3)[:, None]
            strip[:,:,0] = incoming+(strip[:,:,0]-incoming)*fade
        coords.append(np.stack([hi[:-1], hi[1:], lo[1:], lo[:-1]], axis=2).reshape(-1, 4, 2))
        m = np.arange(size//2-1)
        cap = np.stack([m, m+1, size-m-2, size-m-1], axis=-1)
        faces.append(rings[-1, cap])
        coords.append(lo[-1, cap])
    return np.concatenate(vertices), np.concatenate(faces), np.concatenate(coords)
