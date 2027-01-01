"""Bounded, rest-space surface edits for Sculpt Review. No Blender dependencies.

The caller owns revision checks, hidden/sculpt masks and triangle/BVH validation.
Only connectivity is cached. Positions, weights and masks belong to one preview.
"""
from collections import OrderedDict
from hashlib import blake2s

import numpy as np


_graphs = OrderedDict()
_views = {'front': (0, 1), 'back': (0, -1), 'left': (1, -1), 'right': (1, 1)}
_fields = {
    'move': ('center', 'offset'),
    'stroke': ('points', 'offset'),
    'contour': ('view', 'frame', 'anchors', 'targets'),
    'profile': ('center', 'axis', 'profile'),
}


def schema():
    return dict(version=1, units='object-local XYZ, Z up, front camera at -Y',
                required={op: ['op', 'radius', *keys] for op, keys in _fields.items()},
                options=dict(strength='0..1', lock='fixed axes e.g. xz',
                             falloff='smooth | linear | sharp | [[0,1],...,[1,0]]'),
                stroke='points: 1..64 surface XYZs, each <= radius apart',
                contour='1..16 XYZ anchors with UV targets (0,0 top left), frame '
                        '[uMin,zMin,uMax,zMax], u = front +X, back -X, left -Y, right +Y',
                profile='radial scale about axis x/y/z through optional origin XYZ '
                        '(default center), profile [[-1,scale],...,[1,scale]] '
                        'indexed by axial distance / radius, scale 0.7..1.3',
                limits='12 steps, offsets <= 0.4 radius, anchor snap <= 0.5 radius')


def _array(value, label):
    try:
        a = np.asarray(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError('Invalid %s' % label) from None
    if a.dtype.kind not in 'fiu' or not np.isfinite(a).all() or np.any(np.abs(a) > 1e10):
        raise ValueError('Expected finite numbers for %s' % label)
    return a.astype(float, copy=False)


def _vec(value, label, size=3):
    a = _array(value, label)
    if a.shape != (size,):
        raise ValueError('Expected %d components in %s' % (size, label))
    return a


def _number(value, label, low, high):
    n = _array(value, label)
    if n.ndim or not low <= float(n) <= high:
        raise ValueError('%s must be in [%g, %g]' % (label, low, high))
    return float(n)


def _points(value, label, width, limit):
    p = _array(value, label)
    if p.ndim != 2 or p.shape[1] != width or not 1 <= len(p) <= limit:
        raise ValueError('Expected 1..%d vectors of length %d in %s' % (limit, width, label))
    return p


def _curve(value, profile=False):
    p = _points(value, 'curve', 2, 32)
    x, y = p.T
    if not (x[0] == (-1 if profile else 0) and x[-1] == 1 and np.all(np.diff(x) > 0)):
        raise ValueError('Curve must span its entire domain in increasing order')
    if profile:
        if np.any((y < .7) | (y > 1.3)):
            raise ValueError('Profile scales must lie in [0.7, 1.3]')
    elif y[0] != 1 or y[-1] != 0 or np.any(np.diff(y) > 0):
        raise ValueError('Falloff must decrease from [0,1] to [1,0]')
    return x, y


def _weight(t, curve):
    if not isinstance(curve, str):
        return np.interp(t, *_curve(curve))
    w = 1 - t
    if curve == 'smooth':
        return w*w*(3 - 2*w)
    if curve == 'linear':
        return w
    if curve == 'sharp':
        return w*w
    raise ValueError('Unknown falloff')


def _graph(n, edges):
    """Compressed undirected rows. Hash actual connectivity, not vertex count."""
    key = (n, blake2s(edges, digest_size=16).digest())
    if key in _graphs:
        _graphs.move_to_end(key)
        return _graphs[key]
    a, b = edges.T
    rows = np.r_[a, b]
    pointers = np.r_[0, np.bincount(rows, minlength=n).cumsum()]
    neighbors = np.r_[b, a][rows.argsort(kind='stable')]
    _graphs[key] = pointers, neighbors
    while len(_graphs) > 4 or sum(i.nbytes + j.nbytes for i,j in _graphs.values()) > 32 << 20:
        _graphs.popitem(last=False)
    return pointers, neighbors


def _neighbors(graph, wave):
    pointers, neighbors = graph
    starts = pointers[wave]
    counts = pointers[wave+1] - starts
    sums = np.cumsum(counts)
    index = np.arange(sums[-1]) + np.repeat(starts + counts - sums, counts)
    return neighbors[index], counts


def _check_path(graph, seeds, inside):
    """A stray stroke sample must never switch to a nearby second surface."""
    if len(seeds) == 1:
        return
    seen = np.zeros_like(inside)
    wave = seeds[:1]
    seen[wave] = True
    for _ in range(512):
        if np.all(seen[seeds]):
            return
        dst,_ = _neighbors(graph, wave)
        wave = np.unique(dst[inside[dst] & ~seen[dst]])
        if not len(wave):
            break
        seen[wave] = True
    raise ValueError('Stroke crosses disconnected or protected surfaces. Split the stroke.')


def _distances(v, graph, seeds, radius, protected, anchors):
    """Multi-source edge distances. Relax only rows improved in the last wave."""
    dist = np.full(len(v), np.inf)
    wave = np.unique(seeds)
    # Count the anchor-to-vertex snap as part of the walk so the brush never
    # leaks past the stated radius, even on coarse meshes.
    np.minimum.at(dist, seeds, np.linalg.norm(v[seeds] - anchors, axis=1))
    for _ in range(512):
        dst, counts = _neighbors(graph, wave)
        src = np.repeat(wave, counts)
        possible = ~protected[dst] & (dist[src] < dist[dst])
        src, dst = src[possible], dst[possible]
        trial = dist[src] + np.linalg.norm(v[src] - v[dst], axis=1)
        better = (trial < radius) & (trial < dist[dst])
        if not better.any():
            _check_path(graph, seeds, dist < radius)
            return dist
        np.minimum.at(dist, dst[better], trial[better])
        wave = np.unique(dst[better])
    raise ValueError('Surface walk too deep. Reduce brush radius.')


def _snap(v, points, radius, protected):
    ids = None
    local = v
    if len(points) > 1:
        lo = points.min(axis=0) - radius/2
        hi = points.max(axis=0) + radius/2
        ids = np.flatnonzero(np.all((v >= lo) & (v <= hi), axis=1))
        if not len(ids):
            raise ValueError('Anchor is off the surface')
        local = v[ids]
    seeds = []
    for point in points:
        delta = local - point
        d2 = np.einsum('ij,ij->i', delta, delta)
        k = np.argmin(d2)
        if d2[k] > (.5*radius)**2:
            raise ValueError('Anchor is off the surface')
        vertex = ids[k] if ids is not None else k
        if protected[vertex]:
            raise ValueError('Anchor touches protected surface')
        seeds.append(vertex)
    return np.array(seeds)


def _targets(step, anchors):
    view = step['view']
    if not isinstance(view, str) or view not in _views:
        raise ValueError('Use a front, back, left or right aligned view')
    axis, sign = _views[view]
    u0, z0, u1, z1 = _vec(step['frame'], 'frame', 4)
    uv = _points(step['targets'], 'targets', 2, 16)
    if u1 <= u0 or z1 <= z0 or len(uv) != len(anchors) or np.any((uv < 0) | (uv > 1)):
        raise ValueError('Use increasing frame bounds and one normalized UV per anchor')
    delta = np.zeros_like(anchors)
    delta[:,axis] = sign*(u0 + (u1-u0)*uv[:,0]) - anchors[:,axis]
    delta[:,2] = z1 - (z1-z0)*uv[:,1] - anchors[:,2]
    return delta


def _contour(v, graph, step, radius, protected, curve):
    """Interpolate handles by geodesic distance. Never infer the depth axis."""
    anchors = _points(step['anchors'], 'anchors', 3, 16)
    seeds = _snap(v, anchors, radius, protected)
    if len(np.unique(seeds)) != len(seeds):
        raise ValueError('Two contour anchors map to the same vertex')
    offsets = _targets(step, anchors)
    if np.any(np.linalg.norm(offsets, axis=1) > .4*radius):
        raise ValueError('Contour target exceeds 40% of radius')
    accum = np.zeros_like(v)
    mass = np.zeros(len(v))
    influence = np.zeros(len(v))
    for seed, anchor, offset in zip(seeds, anchors, offsets):
        dist = _distances(v, graph, [seed], radius, protected, anchor)
        ids = np.flatnonzero(dist < radius)
        t = dist[ids] / radius
        w = _weight(t, curve)
        # Inverse distance weighting with compact support and exact pins.
        q = w / np.maximum(t*t, 1e-12)
        accum[ids] += q[:,None] * offset
        mass[ids] += q
        influence[ids] = np.maximum(influence[ids], w)
    ids = np.flatnonzero(mass)
    accum[ids] *= (influence[ids] / mass[ids])[:,None]
    accum[seeds] = offsets
    return ids, accum[ids]


def _displacement(v, graph, step, radius, protected):
    op = step['op']
    curve = step.get('falloff', 'smooth')
    if op == 'contour':
        return _contour(v, graph, step, radius, protected, curve)
    if op == 'stroke':
        points = _points(step['points'], 'points', 3, 64)
        if np.any(np.linalg.norm(np.diff(points, axis=0), axis=1) > radius):
            raise ValueError('Stroke samples must be within one brush radius')
    else:
        points = _vec(step['center'], 'center')[None,:]
    seeds = _snap(v, points, radius, protected)
    dist = _distances(v, graph, seeds, radius, protected, points)
    ids = np.flatnonzero(dist < radius)
    w = _weight(dist[ids] / radius, curve)
    if op == 'profile':
        axis = step['axis']
        if not isinstance(axis, str) or axis not in ('x', 'y', 'z'):
            raise ValueError('Use a local profile axis x, y or z')
        k = 'xyz'.index(axis)
        t = (v[ids,k] - points[0,k]) / radius
        scale = np.interp(t, *_curve(step['profile'], profile=True))
        radial = v[ids] - _vec(step.get('origin', points[0]), 'origin')
        radial[:,k] = 0.
        offset = radial * (scale-1)[:,None]
    else:
        offset = _vec(step['offset'], 'offset')
    delta = offset * w[:,None]
    if np.linalg.norm(delta, axis=1).max() > .4*radius:
        raise ValueError('Move exceeds 40% of radius')
    return ids, delta


def _limit(v, edges, delta, ids=None):
    """Bound relative displacement across every edge, including masked borders."""
    if ids is None:
        moved = np.any(delta != 0, axis=1)
    else:
        moved = np.zeros(len(v), bool)
        moved[ids] = True
    a,b = edges.T
    affected = moved[a] | moved[b]
    a,b = a[affected], b[affected]
    diff = np.linalg.norm(delta[a]-delta[b], axis=1)
    before = np.linalg.norm(v[a]-v[b], axis=1)
    if np.any((before == 0) & (diff > 0)):
        raise ValueError('Would split a collapsed edge')
    strain = np.max(diff / np.maximum(before, 1e-30), initial=0.)
    factor = min(1., .45 / max(strain, 1e-12))
    if factor < .05:
        raise ValueError('Unsafe local deformation. Increase radius or reduce movement.')
    return float(factor)


def solve(xyz, edges, steps, protected=None):
    """Solve on a private copy. Invalid batches raise ValueError without writes."""
    source = _array(xyz, 'xyz')
    edge = np.asarray(edges)
    if source.ndim != 2 or source.shape[1] != 3 or not len(source):
        raise ValueError('Expected a nonempty XYZ array')
    if (edge.ndim != 2 or edge.shape[1] != 2 or not len(edge) or edge.dtype.kind not in 'iu'
            or edge.min() < 0 or edge.max() >= len(source)):
        raise ValueError('Expected mesh edges with valid vertex indices')
    edge = np.ascontiguousarray(edge, dtype=np.int32)
    if protected is None:
        protected = np.zeros(len(source), bool)
    protected = np.asarray(protected, dtype=bool)
    if protected.shape != (len(source),):
        raise ValueError('Expected a protection mask per vertex')
    if not isinstance(steps, list) or not 1 <= len(steps) <= 12:
        raise ValueError('Use 1..12 brush steps')
    graph = _graph(len(source), edge)
    v = source.copy()
    reports = []
    for step in steps:
        op = step.get('op') if isinstance(step, dict) else None
        if not isinstance(op, str) or op not in _fields:
            raise ValueError('Unknown sculpt operation')
        required = {'op', 'radius', *_fields[op]}
        allowed = required | {'falloff', 'strength', 'lock'}
        if op == 'profile':
            allowed.add('origin')
        if not required <= step.keys() or not step.keys() <= allowed:
            raise ValueError('Missing or unknown fields for %s: %s' %
                             (op, (required-step.keys()) | (step.keys()-allowed)))
        radius = _number(step['radius'], 'radius', 1e-9, 1e6)
        strength = _number(step.get('strength', 1.), 'strength', 0., 1.)
        lock = step.get('lock', '')
        if not isinstance(lock, str) or set(lock) - set('xyz'):
            raise ValueError('Lock should contain local axes, e.g. xz')
        ids, motion = _displacement(v, graph, step, radius, protected)
        for axis in lock:
            motion[:,'xyz'.index(axis)] = 0.
        delta = np.zeros_like(v)
        delta[ids] = motion * strength
        factor = _limit(v, edge, delta, ids)
        v[ids] += factor * delta[ids]
        reports.append(dict(op=op, changed=int(np.count_nonzero(np.any(delta[ids], axis=1))),
                            safety_scale=factor))
    factor = _limit(source, edge, v - source) if len(steps) > 1 else 1.
    if factor < 1:
        v = source + factor*(v-source)
    dtype = np.asarray(xyz).dtype
    if dtype in (np.float32, np.float64):
        v = v.astype(dtype, copy=False)
    distance = np.linalg.norm(v-source, axis=1)
    return v, dict(changed=int(np.count_nonzero(distance)), max_delta=float(distance.max()),
                   safety_scale=factor, steps=reports)
