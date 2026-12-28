"""Tailoring: new clean garments over a body, with smooth openings, real hems and seams. Metres, z up, triangles as index arrays; nothing here knows a certain character.

    loop(p, n) / line(p, n)       a jagged border or a frayed painted line as a smooth, evenly spaced curve (closed / open)
    beside(P, curves, normal)     signed distance of points on a surface to closed curves lying on it (below zero: the side that is kept)
    drape(V, N, old, lo, hi)      how far a new garment stands off the body so that it keeps the outline of an old one, without its faults
    snug(V, N, body, gap)         Blender's Shrinkwrap: lays points on the body with a small gap
    hem(p, n, wide, high)         a rolled hem or a seam cord: an oval swept along a curve, its lower side pressed into what it lies on
    along(W, sides)               skin weights for a hem: every ring as one, gradual along the cord
    band(rows, N)                 a flat band with thickness (garter, belt, cuff) round a limb
    ragged(p) / borders(V, T)     how jagged a border is, in mm; every open border of a mesh with its length and raggedness
    fields(folder, name, {part: (row, colour, shine)})   a small texture set with one flat field per part; swatch(n, row) puts n triangles on it
Try it: run.sh <folder> script <path to tailor.py, seen from that folder> (one second)"""
import bpy, os, numpy as np
from mathutils.bvhtree import BVHTree; from mathutils.kdtree import KDTree; from mathutils import Vector
ease = lambda t: (lambda t: t * t * (3 - 2 * t))(np.clip(t, 0, 1))
unit = lambda n: n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-15)
def tree(P):
    k = KDTree(len(P)); [k.insert(p, i) for i, p in enumerate(P)]; k.balance(); return k
def even(p, n, closed): # n points at equal distances
    q = np.vstack([p, p[:1]]) if closed else p; d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; t = np.linspace(0, d[-1], n, endpoint=not closed); return np.stack([np.interp(t, d, q[:, k]) for k in range(q.shape[1])], 1)
def loop(p, n=160, it=60): # closed; smoothing without shrinking (Taubin)
    p = even(p, n, True); f = lambda q, l: q + l * (.5 * (np.roll(q, 1, 0) + np.roll(q, -1, 0)) - q)
    for _ in range(it): p = f(f(p, .5), -.52)
    return even(p, n, True)
def line(p, n=80, it=40): # open; the ends stay
    p = even(p, n, False)
    for _ in range(it): p[1:-1] = .5 * p[1:-1] + .25 * (p[2:] + p[:-2])
    return even(p, n, False)
def tangents(p, closed): t = np.roll(p, -1, 0) - np.roll(p, 1, 0) if closed else np.gradient(p, axis=0); return unit(t)
def beside(P, curves, normal, inside): # inside: per curve a point on the side that is kept
    C, B, own = [], [], []
    for p, q in zip(curves, inside):
        b = unit(np.cross(tangents(p, True), normal(p))); s = np.sign(((np.asarray(q) - p)[np.linalg.norm(p - q, axis=1).argsort()[:9]] * b[np.linalg.norm(p - q, axis=1).argsort()[:9]]).sum()); C.append(p); B.append(-b * s)
    C, B = np.vstack(C), np.vstack(B); k = tree(C); out = np.empty(len(P))
    for i, p in enumerate(P): _, j, d = k.find(p); e = (p - C[j]) @ B[j]; out[i] = e if d < .006 else np.sign(e) * d
    return out
def drape(V, N, T, old, lo, hi, it=80, fix=None): # old: BVHTree of the old garment; fix: points that stay at lo
    h = np.full(len(V), np.nan)
    for i, (p, n) in enumerate(zip(V, N)):
        q = old.ray_cast(Vector(p) - Vector(n) * .002, Vector(n), hi + .006)
        if q[0] is not None: h[i] = np.clip(q[3] - .002, lo, hi)
    e = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0); I, J = np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]]; deg = np.maximum(np.bincount(I, minlength=len(V)), 1); known = ~np.isnan(h); h = np.where(known, h, lo)
    for k in range(it):
        m = np.bincount(I, h[J], len(V)) / deg; h = np.where(known & (k < it // 2), .8 * h + .2 * m, .3 * h + .7 * m)
        if fix is not None: h[fix] = lo
    return h
def snug(V, body, gap): # body: (V, T)
    a = bpy.data.meshes.new('a'); a.from_pydata(V.tolist(), [], []); b = bpy.data.meshes.new('b'); b.from_pydata(body[0].tolist(), [], body[1].tolist()); A, B = bpy.data.objects.new('a', a), bpy.data.objects.new('b', b); [bpy.context.scene.collection.objects.link(o) for o in (A, B)]; m = A.modifiers.new('s', 'SHRINKWRAP'); m.target = B; m.wrap_method = 'NEAREST_SURFACEPOINT'; m.wrap_mode = 'ABOVE_SURFACE'; m.offset = gap; bpy.context.view_layer.update(); e = A.evaluated_get(bpy.context.evaluated_depsgraph_get()).data; out = np.empty(len(V) * 3); e.vertices.foreach_get('co', out); [bpy.data.objects.remove(o) for o in (A, B)]; return out.reshape(-1, 3)
def hem(p, n, wide, high, sink=.35, sides=10, closed=True, taper=0): # wide, high: half width along the surface, half height off it
    n = unit(n); t = tangents(p, closed); b = unit(np.cross(t, n)); n = np.cross(b, t); m = len(p); a = np.arange(sides) * 2 * np.pi / sides; c, s = np.cos(a), np.sin(a); f = np.ones(m)
    if taper and not closed: k = np.arange(m); f = np.clip(np.minimum(k, k[::-1]) / taper, .15, 1)
    V = (p[:, None] + (b[:, None] * (c * wide)[None, :, None] + n[:, None] * ((s + 1 - 2 * sink) * high)[None, :, None]) * f[:, None, None]).reshape(-1, 3); N = unit(b[:, None] * (c / wide)[None, :, None] + n[:, None] * (s / high)[None, :, None]).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(m if closed else m - 1), np.arange(sides), indexing='ij'); g = lambda i, j: ((i % m) * sides + j % sides).ravel(); T = np.concatenate([np.stack([g(i, j), g(i, j + 1), g(i + 1, j + 1)], 1), np.stack([g(i, j), g(i + 1, j + 1), g(i + 1, j)], 1)]); return V, outward(V, T, N), N
def four(w): # at most four bones a point, as game engines keep them. Just dropping the rest leaves steps (kinked hems, slivers); taking the fifth weight off all of them does not
    w = np.asarray(w, float); s = np.sort(w, 1)[:, ::-1]; o = np.clip(w - s[:, 4:5], 0, None) if w.shape[1] > 4 else w; t = o.sum(1)[:, None]
    return np.where(t > 1e-6, o / np.maximum(t, 1e-6), w)
def along(W, sides, closed=True, rounds=14): # skin weights of a hem: every ring moves as one, and the change along the cord is gradual; a point-by-point copy of the body's weights crumples it in a deep bend
    w = W.reshape(-1, sides, W.shape[1]).mean(1)
    for _ in range(rounds): p = np.vstack([w[-1:] if closed else w[:1], w, w[:1] if closed else w[-1:]]); w = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
    return np.repeat(w / w.sum(1)[:, None], sides, 0)
def outward(V, T, N): f = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); return np.where(((f * N[T].sum(1)).sum(1) < 0)[:, None], T[:, ::-1], T)
def band(rows, N): # rows: (stations, points round the limb, 3), closed round the limb; N: outward normal per point
    k, m = rows.shape[:2]; V = rows.reshape(-1, 3); i, j = np.meshgrid(np.arange(k - 1), np.arange(m), indexing='ij'); g = lambda i, j: (i * m + j % m).ravel(); T = np.concatenate([np.stack([g(i, j), g(i, j + 1), g(i + 1, j + 1)], 1), np.stack([g(i, j), g(i + 1, j + 1), g(i + 1, j)], 1)]); T = outward(V, T, np.asarray(N).reshape(-1, 3)); f = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); return V, T, unit(np.stack([sum(np.bincount(T[:, a], f[:, b], len(V)) for a in range(3)) for b in range(3)], 1))
def ragged(p, closed=True): q = even(p, max(24, len(p)), closed); s = loop(q, len(q), 30) if closed else line(q, len(q), 30); k = tree(s); return 1000 * float(np.sqrt(np.mean([k.find(x)[2] ** 2 for x in q]))) # mm from its own smooth line: below .3 looks sewn, above .8 looks torn
def borders(V, T): # [(points in order, length, raggedness)] of every open border, longest first
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); u, first, n = np.unique(np.sort(e, 1), axis=0, return_index=True, return_counts=True); nxt = {}; [nxt.setdefault(int(a), []).append(int(b)) for a, b in e[first[n == 1]]]; out = []
    while nxt:
        a = next(iter(nxt)); r = [a]
        while r[-1] in nxt:
            b = nxt[r[-1]].pop(); nxt[r[-1]] or nxt.pop(r[-1])
            if b == a: break
            r.append(b)
        if len(r) > 3: p = V[r]; out.append((p, float(np.linalg.norm(p - np.roll(p, 1, 0), axis=1).sum()), ragged(p)))
    return sorted(out, key=lambda q: -q[1])
def fields(folder, name, parts, size=256): # sRGB colours; the rows are 0..1 from the bottom, at least .12 apart, so that no smaller copy of the picture mixes two parts
    v = (np.arange(size) + .5) / size; full = lambda c: np.tile(np.array(c, np.float32), (size, size, 1)); paint, mask, norm = full((.5, .5, .5, 1)), full((0, 0, 0, 1)), full((.5019608, .5019608, 1, 1))
    for row, col, shine in parts.values(): m = np.abs(v - row) < .06; paint[m, :, :3] = col; mask[m, :, 2] = shine
    for n, q in (('paint', paint), ('mask', mask), ('normal', norm)): i = bpy.data.images.new(n, size, size, alpha=n == 'mask'); i.colorspace_settings.name = 'sRGB' if n == 'paint' else 'Non-Color'; i.alpha_mode = 'CHANNEL_PACKED'; i.pixels.foreach_set(q.ravel()); i.filepath_raw = os.path.join(folder, f'{name}_{n}.png'); i.file_format = 'PNG'; i.save()
def swatch(n, row): return np.tile(np.array([.5, row]), (n, 3, 1)) # one single point: nothing beside it can bleed in, at any distance
def _test():
    bad = []; say = lambda n, ok, *a: (print('  ok  ' if ok else '  BAD ', n, *a), None if ok else bad.append(n)); a = np.arange(400) * 2 * np.pi / 400; rng = np.random.default_rng(1)
    clean = np.c_[.1 * np.cos(a), .07 * np.sin(a), .02 * np.sin(2 * a)]; torn = clean + rng.normal(0, .0012, clean.shape); p = loop(torn, 200); k = tree(even(clean, 4000, True)); d = max(k.find(x)[2] for x in p) * 1000
    say('a jagged border becomes a smooth one', ragged(torn) > .8 and ragged(p) < .2 and d < 2, f'{ragged(torn):.2f} -> {ragged(p):.3f} mm, off the true line by {d:.2f} mm at most')
    n = unit(p * (1, 1, 0)); V, T, N = hem(p, n, .003, .002); f = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); say('hem: closed, facing outwards', not borders(V, T) and ((f * N[T[:, 0]]).sum(1) > 0).mean() > .999, len(T), 'triangles')
    W = rng.random((len(p), 2)); W = np.repeat(W / W.sum(1)[:, None], 10, 0); w = along(W, 10); say('weights along a hem', np.abs(w.sum(1) - 1).max() < 1e-9 and np.abs(np.diff(w[::10, 0])).max() < .25 * np.abs(np.diff(W[::10, 0])).max())
    z = np.linspace(0, .3, 31); G = np.array([[(.05 * np.cos(b), .05 * np.sin(b), h) for b in a[::10]] for h in z]); V, T, N = band(G, np.tile(np.c_[np.cos(a[::10]), np.sin(a[::10]), 0 * a[::10]], (31, 1))); b = borders(V, T); say('open borders found', len(b) == 2 and abs(b[0][1] - .314) < .002)
    q = snug(V * (1.05, 1.05, 1), (V, T), .001); r = np.linalg.norm(q[:, :2], axis=1); say('snug', abs(np.median(r) - .051) < 2e-4)
    print('tailor:', 'all fine' if not bad else 'BROKEN: ' + ', '.join(bad)); return not bad
if __name__ == '__main__':
    import sys; sys.exit(0 if _test() else 1)
