"""Layers: one character as a body with clothes, hair and props on top, each its own mesh (references/layers.md has the order of work).
Runs in Blender's Python. Everything is in metres, z up; triangles are index arrays. Nothing in here knows a certain character: places come in as masks or as functions of the points.

    grow(V, T, seeds)            one welded skin -> garments: they grow from seeds and stop in the creases between them
    Soup(V, T, UV, A, F)         a mesh with everything that hangs on its points; .split() cuts it cleanly along any curve, .refine() makes one place finer
    under(P, T, soft, clothes)   a body smooth like a shop-window figure where clothes cover it, exact where skin shows, and nowhere outside its clothes
    sew(piece, rim)              lays the open edge of one mesh exactly on the edge of another (head on face, sleeve on cuff)
    piping(piece, ...)           a sewn edge along the open borders of a garment
    carry(V, T, W, P, N)         weights for new surfaces from the old ones beside them
    lift(V, N, T, skin, ...)     locks that lie on a face come out of the skin, without lashes sticking through
    python layerkit.py           (inside Blender) tries all of it on simple shapes, 10 s"""
import heapq, numpy as np
from mathutils.bvhtree import BVHTree; from mathutils.kdtree import KDTree; from mathutils import Vector

# --- small tools
def ramp(v, a, b): return np.clip((np.asarray(v, float) - a) / (b - a), 0, 1)
def ease(t): return t * t * (3 - 2 * t)
def unit(n): return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-15)
def faces(V, T): return np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
def normals(V, T): f = faces(V, T); return unit(np.stack([sum(np.bincount(T[:, k], f[:, j], len(V)) for k in range(3)) for j in range(3)], 1))
def edges(T): return np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1)
def tree(P):
    k = KDTree(len(P))
    for i, p in enumerate(P): k.insert(p, i)
    k.balance(); return k
def bvh(V, T): return BVHTree.FromPolygons(np.asarray(V).tolist(), np.asarray(T).tolist())
def relax(T, x, it, fixed=None, k=.5):
    """Values on the points run into their neighbours, `it` times; `fixed` points keep theirs. For moves, weights, masks."""
    x = np.asarray(x, float); flat = x.ndim == 1; x = x[:, None] if flat else x; n = len(x); e = np.unique(edges(T), axis=0); I, J = np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]]; deg = np.maximum(np.bincount(I, minlength=n), 1)[:, None]
    for _ in range(it):
        m = (1 - k) * x + k * np.stack([np.bincount(I, x[J, c], n) for c in range(x.shape[1])], 1) / deg
        x = m if fixed is None else np.where(fixed[:, None], x, m)
    return x[:, 0] if flat else x
def on_line(p, a, b): # nearest place on a line of pieces a-b: which piece, how far along it, the point
    w = np.clip(((p - a) * (b - a)).sum(1) / (((b - a) ** 2).sum(1) + 1e-15), 0, 1); q = a + (b - a) * w[:, None]; j = int(np.linalg.norm(q - p, axis=1).argmin()); return j, float(w[j]), q[j]

# --- one welded skin into garments
def grow(V, T, seeds, stop=None, fold=.12, price=25., wall=.030):
    """seeds: {name: mask of triangles that surely belong to it}. Paths over the surface cost their length, much more through a crease, so borders settle in the folds between garments.
    stop: triangles nobody may take (bare skin). Returns the name per triangle ('' = nobody). Give a flat piece without a crease several seeds near its border; look at the pieces in colours afterwards."""
    V = np.asarray(V, float); T = np.asarray(T); nt = len(T); C = V[T].mean(1); fn = unit(faces(V, T)); stop = np.zeros(nt, bool) if stop is None else stop
    _, vi = np.unique(np.round(V * 1e6).astype(np.int64), axis=0, return_inverse=True); E = edges(vi.ravel()[T]); key = E[:, 0].astype(np.int64) * (E.max() + 1) + E[:, 1]; o = np.argsort(key, kind='stable'); tri = np.tile(np.arange(nt), 3)[o]; ks = key[o]; s = np.flatnonzero(ks[1:] == ks[:-1]); a, b = tri[s], tri[s + 1]
    ok = ~(stop[a] | stop[b]); a, b = a[ok], b[ok]; d = C[b] - C[a]; l = np.linalg.norm(d, axis=1) + 1e-9; inward = np.clip(((fn[a] * d).sum(1) - (fn[b] * d).sum(1)) / l / 2, 0, 1)
    cost = l * (1 + price * np.clip(inward - fold, 0, 1)) + wall * np.clip(inward - 2 * fold, 0, 1); near = [[] for _ in range(nt)]
    for i, j, c in zip(a.tolist(), b.tolist(), cost.tolist()): near[i].append((j, c)); near[j].append((i, c))
    names = list(seeds); best = np.full(nt, np.inf); lab = np.full(nt, -1); Q = []
    for k, m in enumerate(seeds.values()): i = np.flatnonzero(m & ~stop); best[i] = 0; lab[i] = k; Q += [(0., int(j), k) for j in i]
    heapq.heapify(Q)
    while Q:
        c, i, k = heapq.heappop(Q)
        if c > best[i] or lab[i] != k: continue
        for j, w in near[i]:
            if c + w < best[j] - 1e-12: best[j] = c + w; lab[j] = k; heapq.heappush(Q, (c + w, j, k))
    for _ in range(6): # straight borders: a triangle with two neighbours of another garment joins it
        n = np.zeros((nt, len(names) + 1), np.int16); np.add.at(n, (a, lab[b]), 1); np.add.at(n, (b, lab[a]), 1); top = n[:, :len(names)].argmax(1); m = (n[np.arange(nt), top] >= 2) & (top != lab) & (lab >= 0); lab[m] = top[m]
        if not m.any(): break
    return np.array(names + [''])[lab]

# --- a mesh with everything that hangs on it
class Soup:
    """V points, T triangles, UV per corner (n, 3, 2), A: anything per point (weights, normals, shape keys ...), F: anything per triangle."""
    def __init__(s, V, T, UV=None, A=None, F=None): s.V, s.T, s.UV, s.A, s.F = np.asarray(V, float), np.asarray(T, np.int64).reshape(-1, 3), None if UV is None else np.asarray(UV, float), dict(A or {}), dict(F or {})
    def take(s, keep): # some of the triangles, without points nobody uses
        T = s.T[keep]; u, i = np.unique(T, return_inverse=True); return Soup(s.V[u], i.reshape(-1, 3), None if s.UV is None else s.UV[keep], {k: v[u] for k, v in s.A.items()}, {k: v[keep] for k, v in s.F.items()})
    def welded(s, tol=1e-6): # points at one place become one; the UV stays with the corners
        _, i, w = np.unique(np.round(s.V / tol).astype(np.int64), axis=0, return_index=True, return_inverse=True); T = w.ravel()[s.T]; ok = (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 2] != T[:, 0])
        return Soup(s.V[i], T[ok], None if s.UV is None else s.UV[ok], {k: v[i] for k, v in s.A.items()}, {k: v[ok] for k, v in s.F.items()}).take(np.ones(ok.sum(), bool))
    def split(s, g, snap=.12):
        """Cuts where the number g on the points changes sign: returns the part below zero and the part above. g can be anything smooth: a height, a distance to a hem, a curve through a few measured points (np.interp).
        Points very close to the cut move onto it, so that no slivers appear; UV, weights and shape keys are carried along."""
        g = np.asarray(g, float).copy(); T = s.T; ed = np.unique(edges(T), axis=0); a, b = ed.T; c = g[a] * g[b] < 0; t = np.abs(g[a]) / np.maximum(np.abs(g[a]) + np.abs(g[b]), 1e-30); V, A = s.V.copy(), {k: v.copy() for k, v in s.A.items()}; UV = None if s.UV is None else s.UV.copy(); moved = {}
        for i in np.flatnonzero(c & ((t < snap) | (t > 1 - snap))):
            p, q, w = (a[i], b[i], t[i]) if t[i] < snap else (b[i], a[i], 1 - t[i]); moved.setdefault(int(p), (int(q), float(w)))
        if UV is not None and moved: # the texture point moves with it
            for f in np.flatnonzero(np.isin(T, list(moved)).any(1)):
                x, y, z = s.V[T[f]]
                for k in range(3):
                    if int(T[f, k]) in moved: q, w = moved[int(T[f, k])]; d = s.V[q] * w + s.V[T[f, k]] * (1 - w); r = np.linalg.lstsq(np.stack([y - x, z - x], 1), d - x, rcond=None)[0]; UV[f, k] = s.UV[f, 0] + r[0] * (s.UV[f, 1] - s.UV[f, 0]) + r[1] * (s.UV[f, 2] - s.UV[f, 0])
        for p, (q, w) in moved.items():
            V[p] = s.V[p] * (1 - w) + s.V[q] * w; g[p] = 0
            for k in A: A[k][p] = s.A[k][p] * (1 - w) + s.A[k][q] * w
        ci = np.flatnonzero(g[a] * g[b] < 0); w = (np.abs(g[a[ci]]) / (np.abs(g[a[ci]]) + np.abs(g[b[ci]]))) if len(ci) else np.zeros(0); n = len(V); new = {(int(a[i]), int(b[i])): (n + j, float(w[j])) for j, i in enumerate(ci)}; mix = lambda v: np.concatenate([v, v[a[ci]] * (1 - w.reshape((-1,) + (1,) * (v.ndim - 1))) + v[b[ci]] * w.reshape((-1,) + (1,) * (v.ndim - 1))]); V = mix(V); A = {k: mix(v) for k, v in A.items()}; side = np.sign(g); out = {-1: ([], [], []), 1: ([], [], [])}
        sg = side[T]; whole = (sg <= 0).all(1) | (sg >= 0).all(1); up = np.where(sg.any(1), sg.sum(1) > 0, False)
        for k, m in ((-1, whole & ~up), (1, whole & up)): out[k][0].extend(T[m]); out[k][1].extend([None] * int(m.sum()) if UV is None else UV[m]); out[k][2].extend(np.flatnonzero(m))
        for f in np.flatnonzero(~whole):
            tri, q3 = T[f], side[T[f]]; uv = None if UV is None else UV[f]
            for k in (-1, 1): # the polygon on this side
                P, Q = [], []
                for i in range(3):
                    j = (i + 1) % 3; p, q = int(tri[i]), int(tri[j])
                    if q3[i] * k >= 0: P.append(p); Q.append(None if uv is None else uv[i])
                    if q3[i] * q3[j] < 0: m_, x = new[(min(p, q), max(p, q))]; x = x if p < q else 1 - x; P.append(m_); Q.append(None if uv is None else uv[i] * (1 - x) + uv[j] * x)
                for i in range(1, len(P) - 1): out[k][0].append(np.array([P[0], P[i], P[i + 1]])); out[k][1].append(None if uv is None else np.array([Q[0], Q[i], Q[i + 1]])); out[k][2].append(f)
        r = []
        for k in (-1, 1): tt, uu, ff = out[k]; ff = np.array(ff, int); r.append(Soup(V, np.array(tt, np.int64).reshape(-1, 3), None if UV is None else np.array(uu, float).reshape(-1, 3, 2), A, {q: v[ff] for q, v in s.F.items()}).take(np.ones(len(ff), bool)))
        return r
    def refine(s, where, most, rounds=24):
        """Halves edges longer than `most` where where(points) says so, without opening the mesh. Do this before cutting or sewing along a fine edge: coarse triangles make notches. UV is not carried."""
        V, T, A = s.V, s.T, s.A
        for _ in range(rounds):
            u, inv = np.unique(np.sort(np.stack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]], 1), 2).reshape(-1, 2), axis=0, return_inverse=True); inv = inv.reshape(-1, 3); l = np.where(where(V[u].mean(1)), np.linalg.norm(V[u[:, 0]] - V[u[:, 1]], axis=1), 0)
            if l.max() <= most: break
            own = [[] for _ in range(len(u))]; used = np.zeros(len(T), bool); pick = []
            for t in np.flatnonzero((l[inv] > most).any(1)):
                for k, i in enumerate(inv[t]): own[i].append((t, k))
            for i in np.argsort(-l):
                if l[i] <= most: break
                if not any(used[t] for t, _ in own[i]): pick.append(i); used[[t for t, _ in own[i]]] = True
            n = len(V); V = np.vstack([V, V[u[pick]].mean(1)]); A = {k: np.concatenate([v, v[u[pick]].mean(1)]) for k, v in A.items()}; new = []; gone = np.zeros(len(T), bool)
            for j, i in enumerate(pick):
                for t, k in own[i]: a, b, c = T[t][k], T[t][(k + 1) % 3], T[t][(k + 2) % 3]; gone[t] = True; new += [(a, n + j, c), (n + j, b, c)]
            T = np.vstack([T[~gone], np.array(new)])
        return Soup(V, T, None, A)
    def rims(s): # open borders of a welded mesh as lines of points, longest first
        u, c = np.unique(edges(s.T), axis=0, return_counts=True); ad = {}; L = []
        for a, b in u[c == 1].tolist(): ad.setdefault(a, []).append(b); ad.setdefault(b, []).append(a)
        left = set(ad)
        while left:
            l = [min(left)]; left.discard(l[0])
            while True:
                k = [q for q in ad[l[-1]] if q in left]
                if not k: break
                l.append(k[0]); left.discard(k[0])
            L.append(np.array(l))
        return sorted(L, key=len, reverse=True)
    def pieces(s): # a number per triangle: which connected piece
        l = np.arange(len(s.V))
        while True:
            k = l.copy(); m = l[s.T].min(1)
            for j in range(3): np.minimum.at(k, s.T[:, j], m)
            k = k[k]
            if (k == l).all(): return l[s.T[:, 0]]
            l = k
    def largest(s): q = s.pieces(); return s.take(q == np.bincount(q).argmax())
    def normals(s): return normals(s.V, s.T)

# --- a body under clothes
class Field:
    """A closed surface as distances on a grid of step h: the only place where seams, bands and creases can be smoothed away without shrinking arms or welding fingers."""
    def __init__(s, P, h, band=10): s.h, s.band = h, band; s.lo = np.floor(P.min(0) / h).astype(int) - band - 2; s.dim = np.ceil(P.max(0) / h).astype(int) + band + 3 - s.lo
    def axis(s, k): return ((np.arange(s.dim[k]) + s.lo[k]) * s.h).astype(np.float32).reshape([-1 if i == k else 1 for i in range(3)])
    def of(s, P, T): import openvdb as vdb; g = vdb.FloatGrid.createLevelSetFromPolygons(P.astype(np.float32), triangles=T.astype(np.uint32), transform=vdb.createLinearTransform(s.h), halfWidth=float(s.band)); a = np.empty(tuple(s.dim), np.float32); g.copyToArray(a, ijk=tuple(int(v) for v in s.lo)); return a
    def mesh(s, a):
        import openvdb as vdb; g = vdb.FloatGrid(s.band * s.h); g.copyFromArray(a, ijk=tuple(int(v) for v in s.lo)); g.transform = vdb.createLinearTransform(s.h); p, q = g.convertToQuads(0.); T = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]).astype(np.int64); p = p.astype(float)
        if (np.cross(p[T[:, 0]], p[T[:, 1]]) * p[T[:, 2]]).sum() < 0: T = T[:, ::-1]
        m = Soup(p, T).largest(); return m.V, m.T
    def blur(s, a, r): # Gaussian, r in metres
        r = r / s.h; n = max(int(np.ceil(r * 2.7)), 1); k = np.exp(-.5 * (np.arange(-n, n + 1) / r) ** 2); k = (k / k.sum()).astype(np.float32)
        for ax in range(3):
            b = np.moveaxis(a, ax, 0); o = b * k[n]
            for i in range(1, n + 1): o[i:] += k[n + i] * b[:-i]; o[:i] += k[n + i] * b[:1]; o[:-i] += k[n - i] * b[i:]; o[-i:] += k[n - i] * b[-1:]
            a = np.moveaxis(o, 0, ax)
        return a
    def spread(s, P, w, r=.005): # values on points as a smooth field, 0 far from them
        i = np.clip(np.round(P / s.h).astype(int) - s.lo, 0, s.dim - 1); f = np.ravel_multi_index(i.T, s.dim); size = int(np.prod(s.dim)); n = s.blur(np.bincount(f, minlength=size).astype(np.float32).reshape(s.dim), r); v = s.blur(np.bincount(f, w, minlength=size).astype(np.float32).reshape(s.dim), r); return np.where(n > 1e-6, v / np.maximum(n, 1e-6), 0)
def under(P, T, soft, clothes, h=.0032, rounds=(.011, .008, .005), fine=.0018, most=.015, lim=.02, say=print):
    """The body below its clothes. soft(points, normals) -> 0..1: 0 = stays as it is (skin that shows, hands, toes), 1 = smoothed like a shop-window figure (whatever cloth hides).
    clothes: [(V, T, gap)]: the body ends at least `gap` metres inside each (.0012 below tight cloth, .0035 below loose). rounds: how far it is blurred each time, in metres.
    The first blur takes the bands and folds of the clothes out, each push afterwards keeps it inside them. Returns points and triangles of a closed mesh."""
    F = Field(P, h); a = F.of(P, T); q, t = F.mesh(a); C = [(bvh(V, K), unit(faces(V, K)), g) for V, K, g in clothes]
    for k, r in enumerate(rounds):
        s = np.clip(soft(q, normals(q, t)), 0, 1); m = F.spread(q, relax(t, s, 3)).astype(np.float32); a = a + (F.blur(a, .003) - a) * np.clip(m * 2, 0, 1); a = a + (F.blur(a, r) - a) * np.clip(m * 2 - 1, 0, 1); q, t = F.mesh(a); N = normals(q, t); push = np.zeros(len(q)); s = np.clip(soft(q, N), 0, 1)
        for tr, fn, gap in C:
            for i in np.flatnonzero(s > .05):
                p, _, j, _ = tr.find_nearest(q[i], lim)
                if p is not None and fn[j] @ N[i] > .7: push[i] = max(push[i], min((q[i] - np.array(p)) @ fn[j] + gap, most))
        e = np.unique(edges(t), axis=0); w = push
        for _ in range(6): x = w.copy(); np.maximum.at(x, e[:, 0], w[e[:, 1]]); np.maximum.at(x, e[:, 1], w[e[:, 0]]); w = x
        q = q - N * relax(t, w, 18)[:, None] * np.maximum(s, .1)[:, None]; say(f'  under, round {k + 1}: {int((push > 0).sum())} of {len(q)} points were outside their clothes, most {push.max() * 1000:.1f} mm'); a = F.of(q, t)
    F = Field(q, fine); return F.mesh(F.blur(F.of(q, t), .001))

# --- joining and finishing
def sew(piece, rim, normals_=None, reach=.016, closed=True, which=None):
    """Lays the open edge of `piece` (a welded Soup, already cut close to the line and refined to the same fineness) on the line `rim` of another mesh. The move runs out over `reach`, so nothing kinks.
    normals_: normals along the rim, taken over so that light passes the join. which: only those rims of the piece. A['on'] marks the sewn points: give them the shape keys and weights of the other side as well."""
    a = rim; b = np.roll(rim, -1, 0); v = np.ones(len(a), bool)
    if not closed: v[-1] = False
    a, b = a[v], b[v]; V0 = piece.V.copy(); N = piece.A.get('N', piece.normals()).copy(); on = np.zeros(len(V0), bool); jump = []
    for r in (piece.rims() if which is None else which):
        for i in r:
            j, w, q = on_line(V0[i], a, b); jump.append(np.linalg.norm(q - V0[i])); piece.V[i] = q; on[i] = True
            if normals_ is not None: j = np.flatnonzero(v)[j]; N[i] = unit(normals_[j] * (1 - w) + normals_[(j + 1) % len(rim)] * w)
    k = tree(rim); d = np.array([k.find(p)[2] for p in V0]); D = piece.V - V0; D = relax(piece.T, D, 400, on | (d > reach), 1.); piece.V = V0 + D; g = piece.normals(); w = np.clip(1 - d / reach, 0, 1)[:, None] * .5; N[~on] = unit(N * (1 - w) + g * w)[~on]; piece.A['N'] = N; piece.A['on'] = on.astype(float); return float(np.mean(jump)), float(np.max(jump))
def piping(s, r=.0021, sides=6, step=.0045, which=lambda p: len(p) > 24):
    """A round sewn edge along the open borders of a garment: hides the cut and reads as clothing. which(points of a border) -> bool. The new part has A['trim'] = 1."""
    w = s.welded(); K = tree(w.V); wn = w.A.get('N', w.normals()); V, T, N, I = [], [], [], []
    for l in w.rims():
        if not which(w.V[l]): continue
        p, n = w.V[l], wn[l]
        for _ in range(14): p = .5 * p + .25 * (np.roll(p, 1, 0) + np.roll(p, -1, 0)); n = .5 * n + .25 * (np.roll(n, 1, 0) + np.roll(n, -1, 0))
        d = np.r_[0, np.cumsum(np.linalg.norm(np.roll(p, -1, 0) - p, axis=1))]; m = max(int(d[-1] / step), 8); t = np.arange(m) * d[-1] / m; at = lambda x: np.stack([np.interp(t, d, np.r_[x[:, k], x[0, k]]) for k in range(3)], 1); p, n = at(p), unit(at(n)); b = unit(np.cross(unit(np.roll(p, -1, 0) - np.roll(p, 1, 0)), n)); o = sum(map(len, V)); an = np.arange(sides) * 2 * np.pi / sides
        ring = np.cos(an)[None, :, None] * n[:, None] + np.sin(an)[None, :, None] * b[:, None]; V.append((p[:, None] + n[:, None] * r * .5 + ring * r).reshape(-1, 3)); N.append(ring.reshape(-1, 3)); I.append(np.repeat([K.find(x)[1] for x in p], sides)); i, j = np.meshgrid(np.arange(m), np.arange(sides), indexing='ij'); f = lambda i, j: (o + i % m * sides + j % sides).ravel(); T += [np.stack([f(i, j), f(i, j + 1), f(i + 1, j + 1)], 1), np.stack([f(i, j), f(i + 1, j + 1), f(i + 1, j)], 1)]
    if not V: return s
    V, T, N, I = map(np.concatenate, (V, T, N, I)); T = np.where(((faces(V, T) * N[T[:, 0]]).sum(1) < 0)[:, None], T[:, ::-1], T); A = {k: np.concatenate([s.A[k], N if k == 'N' else w.A[k][I]]) for k in s.A}; A['trim'] = np.r_[np.zeros(len(s.V)), np.ones(len(V))]; return Soup(np.vstack([s.V, V]), np.vstack([s.T, T + len(s.V)]), None, A)
def carry(V, T, W, P, N, reach=(.012, .04, .09), smooth=6, mesh=None):
    """Weights W (points x bones) of a rigged surface for new points P with normals N: from the nearest place that looks the same way, so an arm does not take the trunk's. Leave loose strands and jewellery out of V, T. mesh: triangles of P, to run the steps out."""
    b = bvh(V, T); fn = unit(faces(V, T)); out = np.zeros((len(P), W.shape[1]))
    for i, (p, n) in enumerate(zip(P, N)):
        best = None
        for r in reach:
            for q, _, k, d in b.find_nearest_range(p, r): c = d + .03 * (1 - float(fn[k] @ n)); best = (c, k, q) if best is None or c < best[0] else best
            if best: break
        if best is None: q, _, k, d = b.find_nearest(p); best = (d, k, q)
        x, y, z = V[T[best[1]]]; r = np.linalg.lstsq(np.stack([y - x, z - x], 1), np.array(best[2]) - x, rcond=None)[0]; w = np.clip([1 - r.sum(), *r], 0, 1); out[i] = (w / w.sum()) @ W[T[best[1]]]
    if mesh is not None: out = relax(mesh, out, smooth)
    return out / (out.sum(1)[:, None] + 1e-12)
def lift(V, N, T, skin, region=lambda P: np.ones(len(P), bool), up=(0, 0, 1), clear=.0010, most=.0065, wide=.020, rounds=4, say=print):
    """Hair lying on a face: edges of locks that dip into the skin, and skin or lashes that look through a lock, raise the hair round them (over `wide` metres), never the face. skin: (points, normals, triangles). region(points): the strip beside the face; leave the hairline out, there hair has to go in."""
    FV, FN, FT = skin; fb = bvh(FV, FT); V = np.asarray(V, float).copy(); V0 = V.copy(); idx, fv = np.flatnonzero(region(V)), np.flatnonzero(region(FV)); up = np.array(up, float)
    for r in range(rounds):
        src = []; hb = bvh(V, T)
        for i in idx: # only edges of locks: their inner sides have to be below
            q, n, _, _ = fb.find_nearest(V[i], .012)
            if q is None: continue
            h = (Vector(V[i]) - q).dot(n)
            if h < clear * .7 and abs(n.dot(Vector(N[i]))) < .55 and N[i] @ up < .8: src.append((*V[i], *n, clear - h))
        a = len(src)
        for i in fv:
            n = Vector(FN[i]); h = hb.ray_cast(Vector(FV[i]) - n * 1e-5, -n, .005)
            if h[0] is not None and h[1].dot(n) > .15: src.append((*FV[i], *n, h[3] + clear))
        if not src: break
        s = np.array(src); s[:, 6] = np.minimum(s[:, 6], most); say(f'  lift {r + 1}: {a} edges in the skin, {len(src) - a} places of the face through hair, most {s[:, 6].max() * 1000:.1f} mm'); lo, hi = s[:, :3].min(0) - wide - .004, s[:, :3].max(0) + wide + .004; near = np.flatnonzero(((V > lo) & (V < hi)).all(1)); D = np.zeros_like(V)
        for c in np.array_split(near, max(1, len(near) * len(s) // 4000000)):
            d = np.linalg.norm(V[c][:, None] - s[None, :, :3], axis=2); f = ease(np.clip(1 - np.maximum(d - .004, 0) / wide, 0, 1)); D[c] = unit(np.einsum('ij,jk->ik', f ** 2 * s[None, :, 6], s[:, 3:6])) * (f * s[None, :, 6]).max(1)[:, None]
        V = V + relax(T, D, 8, k=.6)
    return V

# --- does it still work? simple shapes with known answers
def _ball(r, n=48, at=(0, 0, 0), squash=(1, 1, 1)):
    a = np.arange(2 * n) * np.pi / n; b = np.arange(1, n) * np.pi / n; V = [(np.sin(q) * np.cos(p), np.sin(q) * np.sin(p), np.cos(q)) for q in b for p in a] + [(0, 0, 1), (0, 0, -1)]; m = 2 * n; T = []
    for i in range(n - 2):
        for j in range(m): x, y = i * m + j, i * m + (j + 1) % m; T += [(x, x + m, y + m), (x, y + m, y)]
    for j in range(m): T += [(len(V) - 2, j, (j + 1) % m), (len(V) - 1, (n - 2) * m + (j + 1) % m, (n - 2) * m + j)]
    return np.array(V) * r * np.array(squash) + np.array(at), np.array(T)
def _test():
    bad = []; say = lambda n, ok, *a: (print('  ok  ' if ok else '  BAD ', n, *a), None if ok else bad.append(n)); area = lambda s: np.linalg.norm(faces(s.V, s.T), axis=1).sum() / 2
    V, T = _ball(.1); s = Soup(V, T, V[T][:, :, :2] * 5, dict(N=unit(V), W=np.stack([V[:, 2] > 0, V[:, 2] <= 0], 1).astype(float)), dict(id=np.arange(len(T)))); g = V[:, 2] - .031 + .01 * np.sin(6 * np.arctan2(V[:, 1], V[:, 0])); lo, hi = s.split(g); e = abs(area(lo) + area(hi) - area(s)) / area(s); u = max(np.abs(x.UV - x.V[x.T][:, :, :2] * 5).max() for x in (lo, hi)); say('split keeps the surface', e < .002, f'{e:.5f}'); say('split carries the texture', u < 1e-3, f'off by {u / 5 * 1000:.2f} mm at most, where points moved onto the cut'); r = [len(x.welded().rims()) for x in (lo, hi)]; say('one clean border each', r == [1, 1], r)
    f = Soup(V, T).refine(lambda P: P[:, 2] > .05, .003); m = np.linalg.norm(f.V[edges(f.T)[:, 0]] - f.V[edges(f.T)[:, 1]], axis=1)[f.V[edges(f.T)].mean(1)[:, 2] > .055].max(); say('refine, still closed', m <= .003 and not f.rims(), f'{m * 1000:.1f} mm')
    A, B = _ball(.1), _ball(.1, at=(0, 0, .16)); far = lambda V, T, c: np.linalg.norm(V[T].mean(1) - c, axis=1); F = Field(np.vstack([A[0], B[0]]), .004); w = F.mesh(np.minimum(F.of(*A), F.of(*B))); c = w[0][w[1]].mean(1); L = grow(*w, dict(low=c[:, 2] < -.05, high=c[:, 2] > .21)); b = (c[:, 2] < .08) == (L == 'low'); say('garments stop in the crease', b.mean() > .985, f'{b.mean():.3f} right')
    X, K = _ball(.1); X = X * (1 + .05 * np.exp(-((X[:, 2:3] - .02) / .006) ** 2)); q, t = under(X, K, lambda P, N: ramp(P[:, 2], -.03, -.01), [(*_ball(.1), .002)], say=lambda *a: None); r = np.linalg.norm(q, axis=1); up = q[:, 2] > .01; say('band gone, body inside its clothes', r[up].max() < .0992, f'{r[up].max():.4f}'); say('bare part as it was', abs(r[q[:, 2] < -.05] - .1).max() < .0012, f'{abs(r[q[:, 2] < -.05] - .1).max() * 1000:.2f} mm'); say('closed', not Soup(q, t).welded(1e-7).rims())
    lo, hi = s.split(V[:, 2] - .030); lo, hi = lo.welded(), hi.welded(); hi.UV = None; hi = hi.split(hi.V[:, 2] - .032 - .001 * np.sin(9 * np.arctan2(hi.V[:, 1], hi.V[:, 0])))[1].welded(); rim = lo.rims()[0]; sew(hi, lo.V[rim], lo.A['N'][rim], reach=.02); a, b = lo.V[rim], np.roll(lo.V[rim], -1, 0); d = max(np.linalg.norm(on_line(p, a, b)[2] - p) for p in hi.V[hi.rims()[0]]); say('sewn edge lies on the other', d < 1e-9, f'{d:.1e}'); p = piping(lo); say('piping', p.A['trim'].sum() > 100 and len(p.A['W']) == len(p.V)); b = Soup(p.V, p.T).take(p.A['trim'][p.T].all(1)); say('piping closed, outside out', not b.rims() and (np.cross(b.V[b.T[:, 0]], b.V[b.T[:, 1]]) * b.V[b.T[:, 2]]).sum() > 0)
    W = carry(V, T, s.A['W'], V * 1.03, unit(V), smooth=0); say('weights carried', np.abs(W - s.A['W'])[np.abs(V[:, 2]) > .01].max() < .02)
    H, Q = _ball(.02, 16, (0, -.096, 0), (1, .25, 1)); n = normals(H, Q); q = lift(H, n, Q, (V, unit(V), T), say=lambda *a: None); e = np.abs((n * unit(H)).sum(1)) < .5; d0, d1 = [np.linalg.norm(x[e], axis=1).min() - .1 for x in (H, q)]; say('lock lifted out of the skin', d1 > .0004 > d0, f'{d0 * 1000:.2f} -> {d1 * 1000:.2f} mm')
    print('layerkit:', 'all fine' if not bad else 'BROKEN: ' + ', '.join(bad)); return not bad
if __name__ == '__main__':
    import sys; sys.exit(0 if _test() else 1)
