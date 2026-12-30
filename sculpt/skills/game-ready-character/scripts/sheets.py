"""Real surfaces for thin things: hair, straps, ribbons and ruffles are laid as triangles along their dots, not cut out of blocks. Their edges are as clean as the line you traced and they may be as thin as cloth.
Canvas units, x across, d depth (- = towards the viewer), y down. Kinds in dots.json (all take name, group, color, mirror, thick):
  lock    dots [[x, y, half_width, d], ...] from root to tip; "flat" .45 = how thick against its width; "round" [x, d] the middle of the head it lies round (default 0, 0); "strands" 3 = fine ridges along it
  strap   dots [[x, y], ...] or [[x, y, d], ...]; "on" a group or part it lies on (it finds the surface itself); "wide" half width; "closed" true for a belt or cuff; "view" front, side or back when d is missing; "lift" how far off
  ribbon  the same, free in the air: dots need d; "face" [x, d, y] where its flat side looks (default the viewer); "wide" one number or one for each dot
  ruffle  rings [[y, left, right, front, back], ...] of the hem line, top to bottom; "folds" 26, "depth" 2 = how deep they are at the hem; "seed". Open at both ends, turned in at the hem"""
import numpy as np
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dotkit import curve
KINDS = {'fitted': 'dots', 'lock': 'dots', 'strap': 'dots', 'ribbon': 'dots', 'ruffle': 'rings'}
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9); ss = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(v, float) - a) / (b - a), 0, 1))
def path(D, step=1.3, closed=False, least=6):
    """Even steps along a smooth line through the dots; every column is carried along."""
    D = np.asarray(D, float); D = np.vstack([D[-2:], D, D[:3]]) if closed else D; t = np.r_[0, np.cumsum(np.maximum(np.linalg.norm(np.diff(D[:, :3], axis=0), axis=1), 1e-3) ** .5 * 2)]; a, b = (t[2], t[-3]) if closed else (t[0], t[-1])
    for n in (200, 0):
        n = n or max(least, int(L / step)); q = np.linspace(a, b, n) if n == 200 else np.interp(np.linspace(0, L, n), l, q); R = np.stack([curve(t, D[:, j], q, True) for j in range(D.shape[1])], 1).astype(float); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(R[:, :3], axis=0), axis=1))]; L = l[-1]
    return R[:-1] if closed else R
def skin(G, closed_u=False, closed_v=True, caps=True):
    """Triangles over a grid of points G (along, round, 3); ends closed with a fan."""
    n, m = G.shape[:2]; i, j = np.meshgrid(np.arange(n if closed_u else n - 1), np.arange(m if closed_v else m - 1), indexing='ij'); a, b, c, d = i * m + j, i * m + (j + 1) % m, ((i + 1) % n) * m + (j + 1) % m, ((i + 1) % n) * m + j; X = G.reshape(-1, 3); T = [np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]
    if caps and not closed_u:
        k = np.arange(m)
        for row, flip in ((0, True), (n - 1, False)): e = np.stack([np.full(m, len(X)), row * m + k, row * m + (k + 1) % m], -1); T.append(e[:, ::-1] if flip else e); X = np.vstack([X, G[row].mean(0)])
    return X, np.concatenate(T)
def outward(X, T, inner):
    """dots.py wants -(b - a) x (c - a) to look out. inner: a point behind every triangle."""
    p = X[T]; n = -np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]); return T[:, ::-1] if (n * (p.mean(1) - inner)).sum() < 0 else T
class Under:
    """The finished surface that a strap lies on."""
    def __init__(s, P, T):
        from mathutils.bvhtree import BVHTree
        s.t = BVHTree.FromPolygons(P.tolist(), T.tolist())
    def near(s, q): h = s.t.find_nearest(q.tolist()); return (np.array(h[0]), -np.array(h[1])) if h[0] else (q, np.array([0., -1, 0]))
    def ray(s, q, way): h = s.t.ray_cast((q - way * 400).tolist(), way.tolist()); return np.array(h[0]) if h[0] else None
def lock(p):
    R = path([[v[0], v[3] if len(v) > 3 else p.get('d', 0.), v[1], v[2]] for v in p['dots']]); Q, w = R[:, :3], np.maximum(R[:, 3], .12); c = p.get('round', [0, 0]); t = unit(np.gradient(Q, axis=0)); o = Q - np.c_[np.full(len(Q), c[0]), np.full(len(Q), c[1]), Q[:, 2]]; o = unit(o - (o * t).sum(1, keepdims=True) * t); s = np.cross(t, o); k = int(p.get('strands', 3)); f = p.get('flat', .45)
    a = np.linspace(0, 2 * np.pi, 22, endpoint=False); u, h = np.cos(a), np.sin(a); up = np.where(h > 0, np.abs(h) ** .75, -.45 * np.abs(h)); up = up + np.where(h > .15, .09 * np.cos(u * np.pi * k), 0) if k else up # a rounded back with fine strands, flatter below
    G = Q[:, None] + s[:, None] * (w[:, None] * u)[..., None] + o[:, None] * (w[:, None] * f * up)[..., None]; X, T = skin(G); return X, outward(X, T, np.repeat(Q, 22, 0)[np.minimum(T, len(Q) * 22 - 1)].mean(1))
def strap(p, under=None):
    closed = bool(p.get('closed')); D = [list(v) for v in p['dots']]
    if under is not None:
        view = p.get('view', 'front'); way = {'front': np.array([0., 1, 0]), 'back': np.array([0., -1, 0]), 'side': np.array([-1., 0, 0])}[view]
        for v in D:
            if len(v) < 3: h = under.ray(np.array([0., v[0], v[1]] if view == 'side' else [v[0], 0., v[1]]), way); v.append(p.get('d', 0.) if h is None else h[0] if view == 'side' else h[1])
    Q = path([[v[2], v[0], v[1]] if p.get('view') == 'side' and under is not None else [v[0], v[2] if len(v) > 2 else p.get('d', 0.), v[1]] for v in D], 1.1, closed); n = len(Q); N = np.tile(np.array([p.get('face', [0, -1, 0])], float), (n, 1))
    ring = lambda v: (np.roll(v, 1, 0) + np.roll(v, -1, 0) + 2 * v) / 4 if closed else np.vstack([v[:1], (v[:-2] + v[2:] + 2 * v[1:-1]) / 4, v[-1:]])
    if under is not None:
        for _ in range(4): g = [under.near(q) for q in Q]; Q = ring(np.array([a for a, _ in g])); N = np.array([b for _, b in g])
        for _ in range(5): N = ring(N)
    N = unit(N); t = unit(np.roll(Q, -1, 0) - np.roll(Q, 1, 0) if closed else np.gradient(Q, axis=0)); N = unit(N - (N * t).sum(1, keepdims=True) * t); A = np.cross(t, N); w = p.get('wide', 3.); w = curve(np.linspace(0, 1, len(w)), w, np.linspace(0, 1, n)).astype(float) if isinstance(w, (list, tuple)) else np.full(n, float(w)); h = p.get('thick', 1.2); lift = p.get('lift', .15) if under is not None else 0
    sec = np.array([(-1, 0), (-1, .7), (-.90, 1), (-.5, 1.04), (0, 1.06), (.5, 1.04), (.90, 1), (1, .7), (1, 0), (.5, -.1), (-.5, -.1)], float); G = Q[:, None] + A[:, None] * (sec[None, :, 0] * w[:, None])[..., None] + N[:, None] * (sec[:, 1] * h + lift)[None, :, None]
    if under is not None: # nothing sinks into what it lies on
        for i in range(n):
            for j in range(8): a, b = under.near(G[i, j]); G[i, j] += b * max(0., lift + sec[j, 1] * h * .8 - (G[i, j] - a) @ b)
    X, T = skin(G, closed); mid = Q + N * h * .5; return X, outward(X, T, np.repeat(mid, len(sec), 0)[np.minimum(T, n * len(sec) - 1)].mean(1))
def ruffle(p):
    compact=p.get('compact',False)
    R = np.array(sorted(p['rings'], key=lambda r: r[0]), float); y = np.linspace(R[0, 0], R[-1, 0], max(8, int((R[-1, 0] - R[0, 0]) / (5.5 if compact else 1.6)))); l, r, f, b = (curve(R[:, 0], R[:, j], y).astype(float) for j in (1, 2, 3, 4)); m = 112 if compact else 360; a = np.linspace(0, 2 * np.pi, m, endpoint=False); k = p.get('folds', 26); amp = p.get('depth', 2.); rng = np.random.default_rng(p.get('seed', 1)); h = p.get('thick', 1.)
    wob = sum(rng.uniform(.05, .16) * np.sin(a * q + rng.uniform(0, 6.28)) for q in (2, 3, 5)); size = 1 + .35 * np.sin(a * 3 + rng.uniform(0, 6.28)) * .6 + .2 * np.sin(a * 7 + rng.uniform(0, 6.28)); wave = np.sin(a * k + wob * 6); wave = np.sign(wave) * np.abs(wave) ** .8; t = np.linspace(0, 1, len(y)); grow = t ** 1.25
    def ring(off, i): rx, rd = (r[i] - l[i]) / 2, (b[i] - f[i]) / 2; c = np.array([(l[i] + r[i]) / 2, (f[i] + b[i]) / 2]); q = 1 + (amp * grow[i] * size * wave + off) / np.sqrt((rx * np.cos(a)) ** 2 + (rd * np.sin(a)) ** 2); return np.c_[c[0] + rx * np.cos(a) * q, c[1] + rd * np.sin(a) * q, y[i] + (p.get('bias',0)*np.cos(a)-abs(p.get('bias',0)))*grow[i]**2 + .35 * amp * grow[i] * size * np.cos(a * k + wob * 6)]
    G = np.array([ring(0, i) for i in range(len(y))] + [ring(-h * .5, len(y) - 1) + [0, 0, .25 * h]] + [ring(-h, i) for i in range(len(y) - 1, -1, -1)]); X, T = skin(G, True, True, False); n = len(y); c = np.array([ring(-h * .5, i) for i in list(range(n)) + [n - 1] + list(range(n - 1, -1, -1))]).reshape(-1, 3); return X, outward(X, T, c[T].mean(1))
def build(parts, P, T, grp, who, names, all_parts):
    """X, T, and the part of every point, for all parts of these kinds; twins for "mirror"."""
    out = []
    for i, p in enumerate(parts):
        u = None
        if p['kind']=='fitted':
            import fitted
            X,t=fitted.make(p,P,T,grp,who,names,all_parts)
            out.append((i,X,t))
            if p.get('mirror'):
                out.append((i,X*[-1,1,1],t[:,::-1]))
            continue
        if p['kind'] == 'strap':
            on = p.get('on') or []; on = [on] if isinstance(on, str) else on; hit = np.isin(grp, [names.index(o) for o in on if o in names]) | np.isin(who[T[:, 0]], [j for j, q in enumerate(all_parts) if q['name'].rstrip("'") in on]); u = Under(P, T[hit] if hit.any() else T) if len(T) else None
        X, t = lock(p) if p['kind'] == 'lock' else ruffle(p) if p['kind'] == 'ruffle' else strap(p, u); out.append((i, X, t))
        if p.get('mirror'): out.append((i, X * [-1, 1, 1], t[:, ::-1]))
    return out
def mistakes(p):
    """What is wrong with a part, in words, or nothing."""
    if p['kind']=='fitted':
        import fitted
        return fitted.validate(p)
    k = KINDS[p['kind']]
    if k not in p or len(p[k]) < 2: return f"{p.get('name')}: a {p['kind']} needs at least two {k}"
    need = {'lock': 3, 'ribbon': 3, 'strap': 2, 'ruffle': 5}[p['kind']]
    return f"{p.get('name')}: every row of {k} needs {need} numbers" if any(len(r) < need for r in p[k]) else ''
if __name__ == '__main__': # tries itself on simple shapes: closed, turned outwards, on the surface, as wide as asked
    def check(n, X, T, want=0): e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); _, c = np.unique(e, axis=0, return_counts=True); v = -np.einsum('ij,ij->i', X[T[:, 0]], np.cross(X[T[:, 1]], X[T[:, 2]])).sum() / 6; ok = (c == 2).all() and v > 0 and not np.isnan(X).any(); print(('ok   ' if ok else 'FAIL ') + f'{n}: {len(T)} triangles, open or shared edges {(c != 2).sum()}, volume {v:.0f}'); return ok
    g = np.linspace(0, np.pi, 40); q = np.linspace(0, 2 * np.pi, 80, endpoint=False); B = np.stack([30 * np.outer(np.sin(g), np.cos(q)), 30 * np.outer(np.sin(g), np.sin(q)), 200 + 30 * np.outer(np.cos(g), np.ones(80))], -1); X, T = skin(B, False, True, False); T = outward(X, T, np.array([0, 0, 200.])); u = Under(X, T); good = [check('lock', *lock(dict(dots=[[0, 0, 3, -20], [6, 30, 5, -26], [4, 60, .4, -30]]))), check('ribbon', *strap(dict(dots=[[0, 0, 0], [20, 10, 5], [40, 60, 0]], wide=[4, 6, 1]))), check('ruffle', *ruffle(dict(rings=[[0, -20, 20, -14, 14], [30, -34, 34, -28, 28]])))]
    S, t = strap(dict(dots=[[-20, 195], [0, 205], [20, 195]], wide=3, thick=1.2, lift=.2), u); r = np.linalg.norm(S - [0, 0, 200], axis=1); good += [check('strap on a ball', S, t), check('belt', *strap(dict(dots=[[28, 200, 0], [0, 200, -28], [-28, 200, 0], [0, 200, 28]], closed=True, wide=3), u))]; good.append(r.min() > 29.7 and r.max() < 32.5); print(('ok   ' if good[-1] else 'FAIL ') + f'strap lies on the ball: {r.min() - 30:.2f} to {r.max() - 30:.2f} above it'); print('sheets: all fine' if all(good) else 'BAD'); sys.exit(0 if all(good) else 1)
