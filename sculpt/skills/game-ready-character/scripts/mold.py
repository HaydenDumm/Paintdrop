"""Non-destructive fairing of organic controls in canvas units. NumPy only."""
import numpy as np


def mode(value):
    if value is True:
        return 'auto'
    if value is False:
        return 'off'
    if value not in ('off', 'auto', 'strong'):
        raise ValueError('mold must be "auto", "strong" or "off"')
    return value


def eligible(p, settings):
    """Auto never interprets a decoration, face, custom hand or cut as a limb."""
    choice = mode(p.get('mold', settings.get('mold', 'auto')))
    if choice == 'off' or p['kind'] not in ('rings', 'tube', 'limb') or p.get('cut') or p.get('on'):
        return False
    if 'mold' in p:
        return True
    if not p.get('snap', settings.get('snap', True)) or not p.get('fit', True):
        return False
    if p['group'] not in settings.get('body_groups', ['body']) or p['group'] == 'hands':
        return False
    head = (settings.get('face') or {}).get('on', 'head')
    if p['name'] == head or p.get('points') or p.get('joints') or p.get('twist') or p.get('folds'):
        return False
    if p['kind'] in ('tube','limb'):
        return np.median([v[2] for v in p['dots']]) >= 8
    return np.median([v[2] - v[1] for v in p['rings']]) >= 16


def bend_matrix(t):
    """Second differences at uneven stations. A straight taper costs exactly zero."""
    h = np.diff(t)
    a = h[1:] / (h[:-1] + h[1:])
    B = np.zeros((len(a), len(t)))
    i = np.arange(len(a))
    B[i, i], B[i, i + 1], B[i, i + 2] = 2 * a, -2, 2 * (1 - a)
    return B


def fair(t, values, locked, strength):
    """Fit the observations and penalize alternating bends. Lock endpoints and pins
    by eliminating those unknowns. Downweight isolated bad clicks on the second fit.
    """
    B = bend_matrix(t)
    move = ~locked
    fit = values.copy()
    if not move.any():
        return fit
    K = strength * B[:, move].T @ B
    rhs = -K @ values
    for _ in range(2):
        fidelity = 1 / np.sqrt(1 + ((fit[move] - values[move]) / 3.0) ** 2)
        fit[move] = values[move] + np.linalg.solve(K[:, move] + np.diag(fidelity), rhs)
    return fit


def refine(p, settings, source):
    """Change the build copy only, after image snapping but before mirroring.
    Never manufacture missing depths. Return a reviewable record of every change.
    """
    if not eligible(p, settings):
        return []
    ring = p['kind'] == 'rings'
    key = 'rings' if ring else 'dots'
    rows = p[key]
    if len(rows) < 5:
        return []
    strong = mode(p.get('mold', settings.get('mold', 'auto'))) == 'strong'
    original = source[key]
    xy = np.array([v[:2] for v in original], float)
    if ring:
        order = np.argsort(xy[:, 0])
        t = xy[order, 0]
        cols = (1, 2, 3, 4)
    else:
        order = np.arange(len(rows))
        t = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        cols = (0, 1, 2, 3, 4)
    # Repeated stations are often deliberate ridges or square corners.
    if np.min(np.diff(t)) < .25:
        return []
    pinned = set(p.get('mold_pins', [])) | {int(order[0]), int(order[-1])}
    if not ring:  # protect pronounced turns, e.g. a bent elbow
        u = np.diff(xy, axis=0) / np.diff(t)[:, None]
        pinned.update(np.flatnonzero((u[1:] * u[:-1]).sum(1) < .55) + 1)
    before = [row[:] for row in rows]
    # Changes to a clean taper are especially visible at the knee. Distinguish
    # rough multi-axis traces from an intentional bend in one dimension.
    rough = []
    for j in cols:
        if all(len(row) > j and row[j] is not None for row in original):
            profile = np.array([original[i][j] for i in order], float)
            rough.extend(abs(bend_matrix(t) @ profile))
    activity = np.clip((np.median(rough) - 1.5) / 3., 0., 1.) if rough else 0.
    for j in cols:
        ix = np.array([i for i in order if len(rows[i]) > j and rows[i][j] is not None], dtype=int)
        if len(ix) < 5:
            continue
        stations = t[np.isin(order, ix)]
        observed = np.array([rows[i][j] for i in ix], float)
        trace = np.array([original[i][j] for i in ix], float)
        locked = np.array([i in pinned for i in ix])
        locked[[0, -1]] = True
        # Conservative on an already smooth profile. More freedom on a noisy trace.
        noise = np.median(np.abs(bend_matrix(stations) @ trace))
        weight = np.clip((noise - 1) / 6, 0, 1)
        strength = (1.3 if strong else .15) + weight * (1.6 if strong else 1.05)
        if not strong:
            spike = np.max(np.abs(bend_matrix(stations) @ trace))
            strength *= max(.025, activity, np.clip((spike - 10.) / 10., 0., 1.))
        result = fair(stations, observed, locked, strength)
        limit = (7. if strong else 2.5 + 3.5 * weight)
        change = np.clip(result - observed, -limit, limit)
        if not ring and j in (2, 4):
            change = np.clip(change, -.28 * observed, .28 * observed)
        for i, d in zip(ix, change):
            if abs(d) > .0001:
                rows[i][j] += float(d)
    changes = []
    for i, (prev, row) in enumerate(zip(before, rows)):
        if ring:
            for j in (1, 3):
                if len(row) > j + 1 and None not in row[j:j + 2]:
                    if row[j + 1] - row[j] < .7 * (prev[j + 1] - prev[j]):
                        row[j:j + 2] = prev[j:j + 2]
        if row != prev:
            changes.append(dict(part=p['name'], index=i, trace=original[i], snapped=prev, molded=row[:]))
    return changes


def head_guard(points, scalp):
    """A continuous falloff also moves ears and the neck with the head."""
    lo, hi = scalp.min(0), scalp.max(0)
    margin = max((hi[2] - lo[2]) * .23, 4.)
    outside = np.maximum(np.maximum(points - hi, lo - points), 0.)
    t = np.clip(1. - np.linalg.norm(outside, axis=1) / margin, 0., 1.)
    return t * t * (3. - 2. * t)


def surface(points, triangles, labels, parts, settings, normals):
    """Round voxel ripples and hard joins on the connected skin, before fine detail.
    Use a graph of actual edges. Opposite sides of a narrow gap are not neighbours.
    """
    active = []
    for p in parts:
        choice = mode(p.get('mold', settings.get('mold', 'auto')))
        if p['kind'] == 'ball':
            ok = (p['group'] in settings.get('body_groups', ['body']) and p['group'] != 'hands'
                  and not p.get('cut') and min(p['size']) >= 9 and 'blend' not in p
                  and p.get('fit', True) and p.get('snap', settings.get('snap', True)))
        else:
            ok = eligible(p, settings)
        active.append((2 if choice == 'strong' else 1) if ok and choice != 'off' else 0)
    levels = np.array(active + [0])[labels]
    if not levels.any():
        return None
    # Work only on incident faces. Lock the boundary, cuts and small details.
    faces = triangles[levels[triangles].any(1)]
    ids, local = np.unique(faces, return_inverse=True)
    f = local.reshape(-1, 3)
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    edges.sort(axis=1)
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    strength = levels[ids].copy()
    strength[edges[counts != 2]] = 0
    x = points[ids]
    n = normals(x, f)
    i, j = edges.T
    # Normal similarity reduces diffusion across deliberate creases.
    cos = np.einsum('ij,ij->i', n[i], n[j])
    w = np.clip((cos - .35) / .55, 0., 1.)
    length = np.linalg.norm(x[i] - x[j], axis=1)
    spacing = max(.5, float(np.median(length)))
    degree = np.maximum(np.bincount(i, w, len(x)) + np.bincount(j, w, len(x)), 1e-8)

    def average(v):
        return (np.bincount(i, v[j] * w, len(x)) + np.bincount(j, v[i] * w, len(x))) / degree

    # Diffuse normal displacement, then subtract its broader trend. On a sphere
    # of constant curvature the trend cancels the systematic inward movement.
    delta = np.einsum('ij,ij->i', x[j] - x[i], n[i]) * w
    reverse = np.einsum('ij,ij->i', x[i] - x[j], n[j]) * w
    k = (np.bincount(i, delta, len(x)) + np.bincount(j, reverse, len(x))) / degree
    k[degree < 1] = 0
    free = strength > 0
    steps = int(np.clip(round(26 / spacing ** 2), 3, 18))
    shift = np.zeros(len(x))
    for _ in range(steps):
        shift += k * .55
        k += (average(k) - k) * .55
    trend = shift.copy()
    for _ in range(steps * 2):
        trend += (average(trend) - trend) * .55
    taper = np.minimum(1., average(free.astype(float)))
    offset = np.clip((shift - trend) * np.where(strength == 2, 1.35, .88), -strength, strength)
    move = n * (offset * taper)[:, None]

    def area(v):
        return np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])

    ref = area(x)
    minimum = .35 * np.einsum('ij,ij->i', ref, ref)
    # Roll back the stars of collapsing or flipped faces. Refuse the whole
    # displacement if correcting one neighbourhood destabilises the next.
    for _ in range(5):
        bad = np.einsum('ij,ij->i', ref, area(x + move)) < minimum
        if not bad.any():
            points[ids] = x + move
            break
        move[f[bad]] = 0.
    else:
        return None
    d = np.linalg.norm(move[free], axis=1)
    if not len(d):
        return None
    return dict(vertices=len(d), mean=float(d.mean()), maximum=float(d.max()))
