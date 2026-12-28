"""The demo's traveller, modelled from code, so that a model made from her pictures can be measured against the real shape.
  blender -b --factory-startup --python demo/make_truth.py -- [folder] [size=2200] [samples=48] [views=front,side,back] [sets=dressed,body] [zoom=x,z,width]
Writes front/side/back.png (dressed), body_front/side/back.png (sports clothes, same camera) and truth.npz: points in metres (z up, facing -y),
the name of the part each one belongs to, and whether it can be seen from outside.
Lengths below are centimetres: z = 0 under the soles, 170 = top of the hair, her left hand at +x. A solid is a field of distances, below 0 inside."""
import bpy, sys, os, math, numpy as np, openvdb as vdb
from mathutils.bvhtree import BVHTree
ARG = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []; OPT = dict(a.split('=') for a in ARG if '=' in a)
OUT = next((os.path.abspath(a) for a in ARG if '=' not in a), os.path.dirname(os.path.abspath(__file__))); os.makedirs(OUT, exist_ok=True); F32 = np.float32; rng = np.random.default_rng(7)
rgb = lambda s: np.array([int(s[i:i + 2], 16) / 255 for i in (1, 3, 5)])
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))
SKIN, HAIR, SHIRT, JACKET, TRIM, SCARF, CREAM, CLOTH, LEATHER, LIGHT, BRASS, SOLE = map(rgb, ('#f6cfae', '#874a72', '#f3ead8', '#dd9f3c', '#8d5a34', '#2b8a8a', '#f4e3c4', '#505b73', '#6d4129', '#a87347', '#e2b84f', '#3b2f2c'))

# ---------------------------------------------------------------- fields
class Block:
    def __init__(s, lo, hi, h): s.h, s.lo = h, np.array(lo, float); s.n = np.ceil((np.array(hi) - s.lo) / h).astype(int) + 1; a = [(s.lo[i] + np.arange(s.n[i]) * h).astype(F32) for i in range(3)]; s.x, s.y, s.z = a[0][:, None, None], a[1][None, :, None], a[2][None, None]
    def part(s, lo, hi):
        a = np.clip(np.floor((np.array(lo) - s.lo) / s.h).astype(int), 0, s.n); b = np.clip(np.ceil((np.array(hi) - s.lo) / s.h).astype(int) + 1, a, s.n); q = object.__new__(Block); q.h, q.x, q.y, q.z = s.h, s.x[a[0]:b[0]], s.y[:, a[1]:b[1]], s.z[:, :, a[2]:b[2]]; return tuple(slice(i, j) for i, j in zip(a, b)), q
def join(a, b, k): h = np.maximum(k - np.abs(a - b), 0) / max(k, 1e-6); return np.minimum(a, b) - h * h * k * .25
def meet(a, b, k=.2): return -join(-a, -b, k)
def flow(t, v, q):
    """Smooth curve through the values v at t."""
    t, v = np.asarray(t, float), np.asarray(v, float); v = v[:, None] if v.ndim == 1 else v; m = np.gradient(v, t, axis=0); q = np.clip(q, t[0], t[-1]); i = np.clip(np.searchsorted(t, q, 'right') - 1, 0, len(t) - 2); h = (t[i + 1] - t[i])[..., None]; u = ((q - t[i])[..., None]) / h; o = (2 * u ** 3 - 3 * u ** 2 + 1) * v[i] + (u ** 3 - 2 * u ** 2 + u) * h * m[i] + (3 * u ** 2 - 2 * u ** 3) * v[i + 1] + (u ** 3 - u ** 2) * h * m[i + 1]; return o[..., 0] if o.shape[-1] == 1 else o
def even(a, h): g = np.gradient(a, h); return a / np.clip(np.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2), .3, 4)
def tube(b, dots, across=None, flat=1., k=0., far=5., open_ends=False):
    """Round or flat pipe through dots [x, y, z, radius]; across = direction of the full width, flat = depth to width."""
    D = np.array(dots, float); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(D[:, :3], axis=0), axis=1))]; n = max(int(t[-1] / max(.45 * D[:, 3].mean() * min(flat * 2, 1), 3 * b.h)), 1); C = flow(t, D, np.linspace(0, t[-1], n + 1)); out = np.full(tuple(b.n) if hasattr(b, 'n') else np.broadcast_shapes(b.x.shape, b.y.shape, b.z.shape), far, F32)
    for a, c in zip(C[:-1], C[1:]):
        r = max(a[3], c[3]) + far; sl, s = b.part(np.minimum(a, c)[:3] - r, np.maximum(a, c)[:3] + r)
        if 0 in (s.x.size, s.y.size, s.z.size): continue
        e = c[:3] - a[:3]; L = np.linalg.norm(e) + 1e-9; e = e / L; X, Y, Z = s.x - F32(a[0]), s.y - F32(a[1]), s.z - F32(a[2]); w = X * F32(e[0]) + Y * F32(e[1]) + Z * F32(e[2]); u = np.clip(w / L, 0, 1); r = a[3] + (c[3] - a[3]) * u; w = w - u * F32(L)
        if across is None: d = np.sqrt(np.maximum((X - u * F32(e[0] * L)) ** 2 + (Y - u * F32(e[1] * L)) ** 2 + (Z - u * F32(e[2] * L)) ** 2, 0)) - r
        else:
            A = np.array(across, float); A -= e * (A @ e); A /= np.linalg.norm(A); B = np.cross(e, A); p, q = X * F32(A[0]) + Y * F32(A[1]) + Z * F32(A[2]), X * F32(B[0]) + Y * F32(B[1]) + Z * F32(B[2]); f = r * flat; m = np.sqrt((p / r) ** 2 + (q / f) ** 2 + (w / f) ** 2); g = np.sqrt((p / r ** 2) ** 2 + (q / f ** 2) ** 2 + (w / f ** 2) ** 2); d = np.where(m > .1, m * (m - 1) / np.maximum(g, 1e-6), -f)
        out[sl] = join(out[sl], d, k) if k else np.minimum(out[sl], d)
    return out.astype(F32)
def egg(b, c, r, lean=0., pitch=0.):
    X, Y, Z = b.x - F32(c[0]), b.y - F32(c[1]), b.z - F32(c[2]); a, p = math.radians(lean), math.radians(pitch); X, Z = X * F32(math.cos(a)) - Z * F32(math.sin(a)), Z * F32(math.cos(a)) + X * F32(math.sin(a)); Y, Z = Y * F32(math.cos(p)) - Z * F32(math.sin(p)), Z * F32(math.cos(p)) + Y * F32(math.sin(p)); m = np.sqrt((X / r[0]) ** 2 + (Y / r[1]) ** 2 + (Z / r[2]) ** 2); g = np.sqrt((X / r[0] ** 2) ** 2 + (Y / r[1] ** 2) ** 2 + (Z / r[2] ** 2) ** 2); return np.where(m > .1, m * (m - 1) / np.maximum(g, 1e-6), -min(r)).astype(F32)
def loft(b, rows, sq=2.3, end=.6, x0=0.):
    """Stack of rounded slices: [z, half width, front y, back y]."""
    R = np.array(sorted(rows), float); z = np.clip(b.z, R[0, 0], R[-1, 0]); hx, f, k = (flow(R[:, 0], R[:, i], z).astype(F32) for i in (1, 2, 3)); X, Y = np.abs(b.x - F32(x0)) / hx, np.abs(b.y - (f + k) / 2) / ((k - f) / 2); u = (X ** sq + Y ** sq) ** (1 / sq); rho = np.sqrt((b.x - F32(x0)) ** 2 + (b.y - (f + k) / 2) ** 2); d = np.where(u > .15, rho * (1 - 1 / np.maximum(u, .15)), -np.minimum(hx, (k - f) / 2)).astype(F32); return meet(even(np.broadcast_to(d, np.broadcast_shapes(d.shape, b.x.shape, b.y.shape, b.z.shape)).copy(), b.h), np.maximum(R[0, 0] - b.z, b.z - R[-1, 0]), end)
def outline(p, X, Y):
    """Distance to a closed outline in a plane, negative inside."""
    p = np.array(p, float); best = np.full(np.broadcast_shapes(X.shape, Y.shape), 1e9, F32); ins = np.zeros(best.shape, bool)
    for a, c in zip(p, np.roll(p, -1, 0)):
        e = c - a; t = np.clip(((X - a[0]) * e[0] + (Y - a[1]) * e[1]) / (e @ e + 1e-12), 0, 1); best = np.minimum(best, (X - a[0] - t * e[0]) ** 2 + (Y - a[1] - t * e[1]) ** 2)
        if a[1] != c[1]: ins ^= ((a[1] > Y) != (c[1] > Y)) & (X < (c[0] - a[0]) * (Y - a[1]) / (c[1] - a[1]) + a[0])
    return np.where(ins, -np.sqrt(best), np.sqrt(best)).astype(F32)
def rounded(p, k=10):
    """Closed smooth outline through dots."""
    p = np.array(p, float); n = len(p); t = np.linspace(0, 1, k, endpoint=False)[:, None]; return np.concatenate([.5 * (2 * p[i] + (p[(i + 1) % n] - p[i - 1]) * t + (2 * p[i - 1] - 5 * p[i] + 4 * p[(i + 1) % n] - p[(i + 2) % n]) * t ** 2 + (3 * p[i] - p[i - 1] - 3 * p[(i + 1) % n] + p[(i + 2) % n]) * t ** 3) for i in range(n)])
def edges(T): return np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0)
def solid(F, b, calm=2):
    """Field to triangles, voxel steps smoothed without shrinking."""
    F = np.pad(np.clip(F, -3 * b.h, 3 * b.h), 1, constant_values=3 * b.h); g = vdb.FloatGrid(3 * b.h); g.copyFromArray(F.astype(F32)); P, _, Q = g.convertToPolygons(isovalue=0.); T = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]).astype(np.int64); P = (P.astype(float) - 1) * b.h + b.lo; a, c, d = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]; T = T if (np.cross(a, c) * d).sum() > 0 else T[:, ::-1]; E = edges(T); n = np.bincount(E.ravel(), minlength=len(P))[:, None]; near = lambda X: np.stack([np.bincount(E[:, 0], X[E[:, 1], i], len(P)) + np.bincount(E[:, 1], X[E[:, 0], i], len(P)) for i in range(3)], 1) / n
    for _ in range(calm): P = P + (near(P) - P) * .5; P = P - (near(P) - P) * .53
    return P, T
def mirrored(F): return np.concatenate([F[:0:-1], F]) # for blocks that start at x = 0
def both(b): q = object.__new__(Block); q.h, q.lo, q.n = b.h, np.array([-b.lo[0] - (b.n[0] - 1) * b.h, *b.lo[1:]]), b.n; return q

# ---------------------------------------------------------------- the figure
ARM = [[12.0, .6, 132.2, 3.7], [15.4, .7, 129.2, 4.0], [18.5, 1.1, 121.5, 3.9], [21.1, 1.4, 114.4, 3.4], [23.4, 1.4, 108.2, 3.05], [25.6, .9, 102.4, 3.25], [28.3, .1, 94.8, 2.75], [31.0, -.8, 87.2, 2.1]]
LEG = [[7.2, .8, 91, 7.4], [7.9, .3, 80, 7.5], [8.2, -.1, 70, 6.9], [8.4, -.4, 58, 5.5], [8.5, -.4, 49, 4.8], [8.8, .9, 39, 4.9], [9.2, 1.5, 28, 3.9], [9.5, 1.8, 17, 3.0], [9.5, 1.8, 12, 3.0]]
FOOT = [[9.6, 3.2, 6.2, 3.1], [9.8, -2.5, 6.8, 3.3], [10.3, -9.0, 5.1, 2.8], [10.6, -14.2, 4.3, 2.0]]
TRUNK = [[138.5, 5.6, -2.8, 6.0], [136, 10.0, -4.4, 6.9], [133, 13.4, -6.2, 7.6], [129, 14.4, -7.9, 8.2], [124, 13.9, -8.5, 8.1], [118, 12.3, -8.2, 7.1], [112, 10.9, -7.7, 5.9], [107, 10.6, -7.6, 5.4], [101, 12.0, -7.8, 6.5], [95, 13.9, -7.8, 8.0], [90, 14.7, -7.4, 8.6], [85, 14.5, -6.6, 8.4], [81.5, 13.6, -5.2, 7.2]]
def trunk(b): F = loft(b, TRUNK, 2.35, 2.); F = join(F, egg(b, (6.4, -6.0, 123.6), (5.2, 4.0, 5.0)), 4.5); F = join(F, tube(b, [[0, 1.9, 136, 5.6], [0, 1.6, 140, 4.5], [0, 1.4, 146, 4.2], [0, 1.4, 150, 4.2]], k=1.), 3); return join(F, egg(b, (7.0, 4.0, 88.6), (6.8, 6.0, 7.2)), 4)
def arm(b): return join(join(tube(b, ARM, k=1.), egg(b, (15.1, .7, 129.0), (3.9, 4.5, 5.4), -18), 3), egg(b, (21.4, -.4, 115.6), (2.8, 3.0, 6), -20), 3)
def leg(b): F = join(tube(b, LEG, k=1.), egg(b, (9.2, 4.0, 38), (3.4, 3.2, 8)), 3); F = join(F, egg(b, (8.5, -3.6, 50), (2.7, 2.1, 3.2)), 3); F = join(F, egg(b, (8.6, -3.8, 73), (5.2, 4.1, 11)), 4); return join(F, tube(b, FOOT, k=1.), 2.2)
HEAD = [[166.2, 3.6, -2.4, 5.0], [165, 5.2, -4.4, 6.9], [163, 6.7, -6.4, 8.8], [160.5, 7.6, -7.6, 10.0], [157.5, 7.9, -8.1, 10.4], [154.5, 7.75, -8.1, 10.0], [152, 7.25, -7.95, 8.8], [149.6, 6.35, -7.9, 7.0], [147.6, 5.1, -7.8, 5.0], [146, 3.75, -7.65, 3.0], [144.9, 2.7, -7.35, 1.2], [143.9, 1.5, -6.7, -.8]]
def head_field(b): F = loft(b, HEAD, 2.3, 1.2); F = join(F, tube(b, [[0, 1.7, 137, 4.8], [0, 1.4, 146, 4.2], [0, 1.6, 151, 4.3]], k=1.), 1.6); e = egg(b, (8.0, 1.9, 152.6), (.85, 2.0, 3.1), 12, -14); e = meet(e, -egg(b, (8.75, 1.6, 153.0), (.55, 1.25, 2.1), 12, -14), .3); return join(F, e, .7)
def face_shape(P):
    """Sockets, nose, lips and chin as small shifts of the smooth head's front."""
    x, z = np.abs(P[:, 0]), P[:, 2]; G = lambda a, c, u, v: np.exp(-((x - a) / u) ** 2 - ((z - c) / v) ** 2); q = lambda t, v: flow(np.array(t)[::-1], np.array(v, float)[::-1], z); on = ss(1., -3., P[:, 1])
    nose = q([157, 154.6, 153, 151.6, 150.6, 150.1, 149.6, 149.1, 148.6], [0, .10, .22, .58, 1.12, 1.24, .85, .2, 0]) * np.exp(-(x / q([157, 154.6, 153, 151.3, 150.1, 149.1, 148.6], [.8, .65, .52, .56, .72, .8, .8])) ** 2)
    d = nose + .26 * G(.68, 149.8, .36, .42) - .50 * G(3.2, 153.4, 1.9, 1.5) + .20 * G(3.2, 156.4, 2.2, .8) + .20 * G(4.2, 150.4, 2., 1.6) + .24 * G(0, 147.5, 1.1, .36) + .28 * G(0, 146.7, .85, .36) - .14 * G(0, 147.1, 1.4, .15) - .14 * G(0, 146.0, 1.2, .32) + .28 * G(0, 144.9, 1.3, .8) - .10 * G(1.6, 147.2, .35, .35); P = P.copy(); P[:, 1] -= d * on; return P
def hand_field(b, only=None):
    """Palm and five fingers of her left hand, relaxed; only='glove' stops at the first joints."""
    W, T = np.array([31.6, -.9, 86.2]), np.array([.30, -.13, -.945]); T /= np.linalg.norm(T); A = np.array([0, -1., 0]); A -= T * (A @ T); A /= np.linalg.norm(A); N = np.cross(T, A); N *= -np.sign(N[0]); a = math.radians(28); A, N = A * math.cos(a) + N * math.sin(a), N * math.cos(a) - A * math.sin(a); at = lambda u, v=0., n=0.: W + T * u + A * v + N * n
    F = tube(b, [[*at(-3), 2.3], [*at(.5, .1), 2.5], [*at(3.5, .2), 3.6], [*at(6.5, .1), 3.75], [*at(8.4), 3.5]], A, .46, .5, 3.); g = only == 'glove'
    for v, L, r, y in ((2.55, 6.6, .80, 7.6), (.85, 7.4, .82, 8.2), (-.85, 6.9, .79, 8.0), (-2.45, 5.5, .70, 7.2)):
        d = T + A * v * .035; d /= np.linalg.norm(d); p = [[*at(y - 1.6, v * .92), r]]; q = at(y, v * .98); w = 0; p.append([*q, r * 1.04])
        for s, c, k in ((.45, .16, .98), (.32, .34, .92), (.23, .24, .74)):
            w += c * (1.15 - v * .06); q = q + (d * math.cos(w) + N * math.sin(w)) * L * s; p.append([*q, r * k])
            if g: p[-1][:3] = (np.array(p[-2][:3]) * .35 + q * .65).tolist(); break
        F = join(F, tube(b, p, k=.3, far=3.), .55)
    t = [[*at(1.6, 2.2, .3), 1.35], [*at(4.0, 3.7, .7), 1.15], [*at(6.3, 4.7, 1.0), .95], [*at(8.4, 5.2, 1.3), .72]]; return join(F, tube(b, t[:2] + [[*at(5.2, 4.25, .85), 1.05]] if g else t, k=.3, far=3.), 1.1)

# ---------------------------------------------------------------- parts: name -> (points, triangles, colours)
PART = {}
def put(name, F, b, colour, sym=False, calm=2, shape=None):
    P, T = solid(mirrored(F) if sym else F, both(b) if sym else b, calm); P = shape(P) if shape else P; add_part(name, P, T, colour)
def add_part(name, P, T, colour): c = colour(P) if callable(colour) else np.broadcast_to(colour, P.shape); PART[name] = P, T, np.clip(c, 0, 1)
def shade(col, amount=.05, f=lambda P: P[:, 2] * .9): return lambda P: col * (1 + amount * np.sin(f(P)))[:, None]
def folds(b, F, lines, k=1.8, sunk=.35):
    """Creases: soft ridges. Their dots are moved onto the surface of the cloth first, then melted in."""
    for q in lines:
        D = flow(np.linspace(0, 1, len(q)), np.array(q, float), np.linspace(0, 1, 9)); n = np.array(F.shape) - 2
        for _ in range(12): i = np.clip(np.round((D[:, :3] - b.lo) / b.h).astype(int), 1, n); g = np.stack([(F[tuple((i + e).T)] - F[tuple((i - e).T)]) / (2 * b.h) for e in np.eye(3, dtype=int)], 1); g /= np.linalg.norm(g, axis=1)[:, None] + 1e-6; D[:, :3] -= g * np.clip(F[tuple(i.T)] + D[:, 3] * sunk, -1.5, 1.5)[:, None] * .8
        F = join(F, tube(b, D, far=4.), k)
    return F
def make_body():
    b = Block((0, -20, 0), (24, 16, 143), .28); T, A = trunk(b), arm(b); put('body.shirt', join(meet(T - .4, np.maximum(98.5 - b.z, b.z - 139.6), .3), meet(A - .5, (b.x - 20) * F32(.344) - (b.z - 117.5) * F32(.939), .3), 2.5), b, shade(rgb('#c9d3da'), .012), True); put('body.tights', meet(join(T, leg(b), 2.5) - .1, np.maximum(b.z - 103.5, 2.3 - b.z), .4), b, shade(rgb('#5d6f8c'), .012), True)
    b = Block((12, -14, 64), (42, 8, 125), .16); put('body.arm', join(arm(b), hand_field(b), 1.), b, SKIN * .985); P, T, c = PART['body.arm']; PART['body.arm'] = np.r_[P, P * [-1, 1, 1]], np.r_[T, T[:, ::-1] + len(P)], np.r_[c, c]
    b = Block((0, -12, 136), (11, 14, 169), .13); put('body.head', head_field(b), b, SKIN, True, 4, face_shape)

def over(F, b, thick, e, k=.25): return meet(F - thick, e, k)
def make_clothes():
    b = m = Block((0, -20, 84), (37, 17, 143), .22); shirt = loft(m, [[141, 5.6, -4.2, 6.6], [136, 9.8, -6.4, 7.6], [132, 13.2, -8.8, 8.4], [124, 14.0, -11.2, 8.7], [116, 12.6, -10.0, 7.5], [108, 11.4, -8.6, 6.3], [103, 11.9, -8.3, 6.6], [100, 12.2, -7.9, 7.0]], 2.4); put('shirt', shirt, b, shade(SHIRT, .02, lambda P: P[:, 0] * 1.7 + P[:, 2] * .2), True)
    J = loft(m, [[139, 6.4, -5.0, 8.2], [136.6, 9.6, -7.0, 9.0], [133, 13.8, -9.6, 9.8], [128, 15.6, -11.8, 10.3], [122, 15.2, -12.5, 10.2], [115, 14.0, -11.8, 9.3], [109, 13.4, -11.0, 8.7], [105.8, 13.2, -10.6, 8.5], [103.0, 12.3, -9.8, 7.9]], 2.45); arm = [[p[0] + .35, p[1], p[2], r] for p, r in zip(ARM, (4.4, 5.0, 5.1, 4.8, 4.5, 4.6, 4.4, 3.9))]; J = join(J, tube(m, arm, k=1.), 2.6)
    wr = [[[21.0, -4.4, 113.4, .5], [24.6, -4.3, 111.4, .75], [28.2, -1.6, 111.2, .35]], [[21.4, -3.6, 107.6, .4], [25.4, -4.2, 106.4, .7], [29.2, -1.4, 107.2, .35]], [[20.2, 5.4, 110.6, .4], [24.4, 6.2, 109, .7], [28.8, 3.4, 108.6, .3]], [[26.0, -4.6, 97.6, .4], [29.4, -4.4, 96.4, .7], [33.0, -1.2, 97.6, .3]], [[13.8, -8.6, 127, .3], [15.4, -6.6, 122.8, .7], [15.8, -4.0, 118.6, .3]], [[13.6, 9.4, 127, .3], [15.2, 7.6, 122.5, .7], [15.6, 4.6, 118.4, .3]], [[8.6, -12.4, 109.6, .3], [12.4, -10.6, 108.2, .8], [15.6, -6.0, 108.8, .4]], [[4.0, 9.0, 108.4, .3], [9.6, 8.9, 107.6, .8], [14.4, 5.0, 108.6, .3]]]; J = folds(b, J, wr)
    wrist = np.array([31.0, -.8, 87.2]); fore = np.array([26.0, .8, 101.6]); d = (wrist - fore) / np.linalg.norm(wrist - fore); along = (m.x - F32(fore[0])) * F32(d[0]) + (m.y - F32(fore[1])) * F32(d[1]) + (m.z - F32(fore[2])) * F32(d[2]); outer = m.x > 21; J = meet(J, np.where(outer, along - 11.4, -9), .3) # sleeves end above the wrist
    gap = [[-3.0, 145], [3.0, 145], [3.4, 128], [4.2, 116], [5.9, 100], [-5.9, 100], [-4.2, 116], [-3.4, 128]]; g = outline(gap, b.x[:, 0], b.z[0])[:, None]; g = np.where(b.y < 2, g, 9.); seam = lambda P: 1 - .20 * np.exp(-((P[:, 2] - 128.6 + .10 * np.abs(P[:, 0])) / .20) ** 2) * (np.abs(P[:, 0]) < 15.4) # the yoke's seam
    put('jacket', meet(J, -g, .5), b, lambda P: JACKET * (seam(P) + .02 * np.sin(P[:, 2] * .55 + np.abs(P[:, 0]) * .3))[:, None], True)
    T = np.minimum(np.maximum(np.maximum(m.z - 106.3, 102.6 - m.z), m.x - 19), np.where(outer, np.abs(along - 10.4) - 1.25, 9)); band = meet(J - .28, T, .3); band = np.minimum(band, meet(J - .3, np.maximum(np.maximum(g - 1.5, -g), np.maximum(b.y, 102.6 - b.z)), .3)); band = meet(band, -g, .35); put('trim', band, b, shade(TRIM, .05, lambda P: np.arctan2(P[:, 1], np.abs(P[:, 0]) - np.where(np.abs(P[:, 0]) > 22, 29.5, 0)) * 34), True)
    F = np.full(J.shape, 9., F32); q = lambda x0, z0, w, h: np.maximum(np.abs(m.x - x0) - w, np.abs(m.z - z0 - .10 * (m.x - x0)) - h); front = np.maximum(b.y, 0) * 9; pocket = np.minimum(meet(J - .30, q(9.4, 116.2, 2.9, 2.9) + front, .4), meet(J - .55, q(9.4, 118.9, 3.2, 1.1) + front, .4)); put('pocket', pocket, b, shade(JACKET * .90, .02), True)
    # --- scarf: two loops round the neck and one tail
    b = Block((-15, -21, 104), (15, 14, 146), .2); S = np.full(tuple(b.n), 9., F32); th = np.linspace(0, 2 * math.pi, 33); wob = lambda k, p: np.sin(th * k + p)
    for rx, ry, cy, z0, tilt, r, p in ((9.0, 9.0, .3, 137.4, 2.5, 2.9, .3), (7.4, 7.2, .9, 140.4, 1.9, 2.35, 2.2)): S = join(S, tube(b, np.c_[(rx + .3 * wob(3, p)) * np.sin(th), cy - (ry + .3 * wob(4, p)) * np.cos(th), z0 - tilt * np.cos(th) + .25 * wob(3, p + 1), r + .22 * wob(5, p)], (0, 0, 1), .80, .3, 3.), .35)
    S = join(S, tube(b, [[2.2, -11.2, 137.4, 1.7], [4.2, -12.6, 134.8, 2.7], [5.6, -12.8, 132.0, 1.8]], None, 1., .3, 3.), .6); S += (.16 * np.sin(b.z * 2.6 + 2.2 * np.sin(np.arctan2(b.x, -b.y) * 2.))).astype(F32) * (b.z > 131.5); put('scarf', S, b, lambda P: SCARF * (1 + .05 * np.sin(P[:, 2] * 2.6 + 2.2 * np.sin(np.arctan2(P[:, 0], -P[:, 1]) * 2)))[:, None])
    t = np.linspace(0, 1, 9); path = np.c_[4.8 + 3.6 * t, np.interp(t, [0, .12, .3, .6, 1], [-12.6, -14.0, -14.55, -14.45, -13.5]), 133 - 24.5 * t, 2.7 + 1.1 * t]; tail = tube(b, path, (1, .1, 0), .24, .2, 3.) + (.18 * np.sin((b.x - .147 * (133 - b.z)) * 2.4)).astype(F32); z = b.z + .15 * (b.x - 7)
    put('scarf tail', np.maximum(tail, 109.6 - z), b, lambda P: np.where((np.abs(P[:, 2] + .15 * (P[:, 0] - 7) - 113.3) < .75)[:, None] | (np.abs(P[:, 2] + .15 * (P[:, 0] - 7) - 116.0) < .45)[:, None], CREAM, SCARF * (1 + .05 * np.sin((P[:, 0] - .147 * (133 - P[:, 2])) * 2.4))[:, None])); fr = np.abs(((b.x + .1 * b.z) / .95) % 1 - .5) * .95 - .30; put('fringe', np.maximum(meet(tail + .05, np.maximum(z - 109.7, 106.6 - z), .1), fr), b, SCARF * .93, calm=1)
    # --- trousers, belt, boots
    b = Block((0, -20, 0), (24, 18, 108), .22); leg = lambda r: [[p[0], p[1], p[2], q] for p, q in zip(LEG, r)]; low = loft(b, [r if r[0] > 81.6 else [79, *r[1:]] for r in TRUNK if r[0] < 108], 2.35, 1.); low = join(low, egg(b, (7.0, 4.0, 88.6), (6.8, 6.0, 7.2)), 4) - .75; tr = [[7.2, .6, 91, 8.3], [8.1, .3, 80, 8.7], [8.6, .0, 70, 8.3], [9.0, -.2, 59, 7.2], [9.2, -.2, 50, 6.6], [9.4, .8, 41, 6.6], [9.6, 1.2, 34.6, 7.0], [9.6, 1.4, 31, 6.0], [9.6, 1.5, 27, 4.8]]; L = join(low, tube(b, tr, k=1.), 2.2); L = folds(b, L, [[[3.0, -7.2, 87, .4], [8.6, -9.0, 85.4, .6], [13.6, -5.6, 87.6, .3]]], 2.2)
    wr = [[[4.2, -5.8, 53.6, .4], [8.8, -7.1, 51.8, .65], [14.4, -5.0, 53.8, .4]], [[4.0, -5.6, 46.6, .4], [9.2, -6.9, 45.4, .55], [15.0, -4.0, 47.0, .4]], [[4.0, 6.0, 51.6, .4], [9.4, 7.0, 49.6, .65], [15.0, 4.9, 51.2, .4]], [[3.6, -4.4, 38.4, .4], [9.2, -6.3, 37.0, .55], [15.6, -3.0, 38.6, .4]], [[4.2, 6.0, 40.0, .4], [9.6, 7.9, 38.4, .55], [15.8, 5.0, 40.2, .4]], [[2.6, -7.0, 79, .4], [4.4, -8.2, 74.6, .7], [8, -9.0, 71, .3]], [[5.4, 9.6, 80.6, .3], [9.4, 9.6, 79.4, .7], [14.4, 7.2, 80.6, .3]]]; L = folds(b, L, wr, 2.2); L = meet(L, b.z - 103.4, .3); put('trousers', L, b, shade(CLOTH, .03, lambda P: P[:, 2] * .8 + np.abs(P[:, 0]) * .5), True)
    q = np.maximum(np.abs(b.y + .4 - .06 * (b.z - 66)) - 4.3, np.abs(b.z - 66.4) - 5.2); f = np.maximum(np.abs(b.y + .4 - .06 * (b.z - 66)) - 4.7, np.abs(b.z - 71.2) - 1.6); side = np.maximum(9.5 - b.x, 0) * 9; put('trouser pocket', np.minimum(meet(L - .45, q + side, .4), meet(L - .75, f + side, .35)), b, CLOTH * .90, True)
    top = b.z + .0 * b.y; put('belt', meet(low - .85, np.abs(top - 100.4) - 1.75, .35), b, shade(LEATHER, .02), True); loops = np.minimum(np.maximum(np.abs(b.x - 8.2) - .7, b.y), np.maximum(np.abs(b.x - 7.6) - .7, -b.y)); put('belt loops', meet(low - 1.25, np.maximum(np.abs(top - 100.4) - 2.35, loops), .3), b, CLOTH * .95, True)
    shaft = join(tube(b, [[9.6, 1.6, 31.5, 6.0], [9.6, 1.6, 26, 5.6], [9.7, 1.8, 19, 4.7], [9.7, 1.9, 13, 4.35], [9.7, 2.0, 8, 4.35]], k=1.), tube(b, [[9.7, 3.2, 6.2, 4.2], [9.9, -2.0, 7.0, 4.3], [10.4, -9.2, 5.3, 4.1], [10.8, -14.0, 4.6, 3.4]], k=1.), 2.4); boot = meet(shaft, np.maximum(b.z - 31, 1.2 - b.z), .4); cr = [[[6.0, -2.4, 14.6, .3], [10.2, -3.9, 13.4, .6], [14.6, -2.2, 14.8, .3]], [[5.4, -.6, 19.4, .3], [10.2, -3.7, 18.2, .55], [15.2, -.4, 19.6, .3]]]; boot = folds(b, boot, cr, 1.4); put('boots', boot, b, shade(LEATHER * 1.12, .03), True)
    put('boot cuffs', meet(shaft - .75, np.maximum(27.3 - b.z - .06 * b.y, b.z - 32.2), .5), b, shade(LIGHT, .03), True); t = b.z + .42 * (b.y + 4); put('boot straps', meet(boot - .5, np.maximum(np.abs(t - 9.4) - 1.15, b.y - 4), .3), b, LIGHT * .92, True)
    foot = rounded([[13.6, 6.2], [9.7, 7.9], [5.8, 6.2], [5.4, 1.0], [5.8, -5], [6.1, -10], [7.7, -15.6], [10.9, -17.7], [14.1, -15.6], [15.0, -10], [14.4, -4], [14.0, 1]]); o = outline(foot, b.x[:, :, 0], b.y[:, :, 0])[:, :, None]; arch = np.maximum(np.abs(b.y + 1.0) - 2.6, b.z - 1.3); put('soles', meet(meet(o, np.maximum(-b.z, b.z - 2.9), .35), -arch, .3), b, SOLE, True)
    # --- brass: buckle, strap buckles, snaps
    b = Block((-4, -14, 96), (4, -5, 105), .09); y0 = -9.25; r = lambda w, h, k: np.maximum(np.abs(b.x) - w + k, np.abs(b.z - 100.4) - h + k) - k; ring = meet(np.maximum(r(3.0, 2.5, .3), -r(1.95, 1.5, .1)), np.abs(b.y - y0 - .035 * b.x ** 2) - .42, .25); pin = tube(b, [[-2.6, y0 - .2, 100.4, .3], [0, y0 - .45, 100.4, .3], [2.2, y0 - .25, 100.4, .28]], far=2.); put('buckle', np.minimum(ring, pin), b, BRASS, calm=1)
    for s in (1, -1):
        V = []
        for c, r in (((9.4 * s, -12.35, 118.7), .55),): b = Block(np.array(c) - 1.4, np.array(c) + 1.4, .08); V.append(solid(egg(b, c, (r, .42, r)), b))
        c = (14.45 * s, -3.6, 9.3); b = Block(np.array(c) - 2.4, np.array(c) + 2.4, .08); u = b.y - c[1]; v = b.z - c[2] + .42 * u; q = np.maximum(np.maximum(np.abs(u) - 1.5, np.abs(v) - 1.5), -np.maximum(np.abs(u) - .85, np.abs(v) - .85)); V.append(solid(meet(q, np.abs(b.x - c[0]) - .5, .2), b)); n = 0; PP, TT = [], []
        for P, T in V: PP.append(P); TT.append(T + n); n += len(P)
        add_part('studs ' + 'LR'[s < 0], np.concatenate(PP), np.concatenate(TT), BRASS)
    # --- fingerless gloves
    b = Block((20, -14, 62), (42, 8, 96), .14); H = hand_field(b, 'glove') - .26; w = tube(b, [[28.6, .1, 95, 3.35], [31.4, -.85, 86.6, 2.75], [31.9, -1.0, 85.2, 2.75]], far=3., k=.5); d = np.array([.30, -.13, -.945]); u = (b.x - 31.6) * F32(d[0]) + (b.y + .9) * F32(d[1]) + (b.z - 86.2) * F32(d[2]); g = join(H, meet(w, -u - 3.4, .3), .8); cuff = meet(join(H, w, .8) - .32, np.abs(u + 1.2) - 1.2, .3); mir = lambda n, F, c: (put(n, F, b, c), PART.__setitem__(n, (np.r_[PART[n][0], PART[n][0] * [-1, 1, 1]], np.r_[PART[n][1], PART[n][1][:, ::-1] + len(PART[n][0])], np.r_[PART[n][2], PART[n][2]]))); mir('gloves', g, shade(LEATHER * .92, .02)); mir('glove straps', cuff, LIGHT * .92)

# ---------------------------------------------------------------- hair
C0, R0 = np.array([0, 1.1, 157.6]), np.array([8.35, 9.6, 9.6]); ARC = 14.5
def place(phi, u, lift):
    """Point on the hair: phi = degrees round the head (0 face, 90 her left, 180 back), u = centimetres from the crown down, lift = distance from the skull."""
    phi, u, lift = np.broadcast_arrays(np.asarray(phi, float), np.asarray(u, float), np.asarray(lift, float)); a = np.radians(phi); e = np.radians(90 * (1 - np.minimum(u, ARC) / ARC)); out = np.maximum(u - ARC, 0); k = 1 - .017 * out - .0010 * out ** 2; d = np.stack([np.sin(a), -np.cos(a), np.zeros_like(a)], -1); r = R0 + lift[..., None]
    p = C0 + np.stack([d[..., 0] * np.cos(e) * r[..., 0] * k, d[..., 1] * np.cos(e) * r[..., 1] * k, np.sin(e) * r[..., 2]], -1); p[..., 2] -= out; p[..., 1] += .8 * np.maximum(1 - u / ARC, 0); return p
def lock(phi, u, lift, width, thick=.30, flick=0., shade_=0., n=26, m=14):
    """One lock: a pointed, slightly ridged strip that follows the head from the crown to its own tip."""
    t = np.linspace(0, 1, n); k = np.linspace(0, 1, len(phi)); P = place(flow(k, phi, t), flow(k, u, t), flow(k, lift, t) + flick * ss(.62, 1, t) ** 1.5); T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; N = P - (C0 - [0, 0, 1]); N[:, 2] *= np.where(P[:, 2] < C0[2], .25, 1); N -= T * (N * T).sum(1)[:, None]; N /= np.linalg.norm(N, axis=1)[:, None]; A = np.cross(T, N); w = width * np.interp(t, [0, .12, .45, .75, .92, 1], [.45, .75, 1, .72, .32, .02]); a = np.linspace(0, 2 * math.pi, m, endpoint=False); c, s = np.cos(a), np.sin(a); prof = np.where(s > 0, (1 - np.abs(c) ** 1.35), -.55 * (1 - np.abs(c) ** 2.2)); h = w * thick * 2 * np.interp(t, [0, .3, 1], [.7, 1, 1.15])
    V = (P[:, None] + A[:, None] * (w[:, None] * c)[..., None] + N[:, None] * (h[:, None] * prof)[..., None]).reshape(-1, 3); i = np.arange(n - 1)[:, None] * m + np.arange(m); j = np.arange(n - 1)[:, None] * m + (np.arange(m) + 1) % m; F = np.concatenate([np.stack([i, i + m, j], -1).reshape(-1, 3), np.stack([j, i + m, j + m], -1).reshape(-1, 3), [[0, (q + 1) % m, q] for q in range(1, m)], [[(n - 1) * m, (n - 1) * m + q, (n - 1) * m + (q + 1) % m] for q in range(1, m)]])
    uu = np.repeat(flow(k, u, t), m); tt = np.repeat(t, m); cc = np.tile(c, n); ss_ = np.tile(s, n); band = np.exp(-((uu - 8.4 + 1.1 * np.cos(cc * 2.2)) / 1.5) ** 2) * (1 - np.abs(cc)) ** .6 * (ss_ > 0); base = HAIR * (1 + shade_); col = base * (.74 + .30 * ss(0, .35, tt) - .30 * np.abs(cc) ** 4 + .10 * ss(.6, 1, tt))[:, None]; col = col + (rgb('#d79ac0') - col) * (band * .62)[:, None]; return V, F, col
def make_hair():
    b = Block((-12, -12, 143), (12, 15, 170), .16); m = object.__new__(Block); m.__dict__.update(b.__dict__); m.x = np.abs(b.x); cap = egg(b, C0, R0 - .1); low = tube(b, [[0, 4.4, 156, 6.6], [0, 4.0, 150, 5.4], [0, 3.6, 146, 4.0]], (1, 0, 0), .84, .5, 3.); cap = join(cap, low, 2.); y, z = b.y, b.z
    hole = np.maximum(y + 1.9 - .55 * (z - 155), z - 162.6); hole = np.minimum(hole, np.maximum(y - 3.6, z - 155.4)); cap = meet(cap, -hole, .4); put('hair cap', cap, b, lambda P: HAIR * .92 * np.ones((len(P), 1))); V = []; r = lambda a: float(rng.uniform(-a, a)); add = lambda *a, **k: V.append(lock(*a, **k)); tone = lambda: r(.07)
    for i in range(15): # nape, the longest
        p = 98 + 164 * i / 14 + r(3); add([180 + (p - 180) * .80, p, p + (180 - p) * .16 + r(6)], [9, 17, 27.4 + r(1.3) - 2.6 * abs(p - 180) / 80], [-.1, .1, -.35], 1.75 + r(.2), .26, .9 + r(.5), tone() - .08)
    for i in range(19): # middle layer
        p = 80 + 200 * i / 18 + r(4); add([180 + (p - 180) * .86, p, p + r(11)], [5.5, 13.5, 22.0 + r(1.9) - 1.2 * abs(p - 180) / 96], [.35, 1.15, .75], 1.95 + r(.25), .26, 1.0 + r(.6), tone() - .02)
    for i in range(18): # upper layer
        p = 64 + 232 * i / 17 + r(5); add([180 + (p - 180) * .8 + 6, p, p + r(13)], [1.6, 9, 17.2 + r(2.2)], [.55, 1.5, 1.3], 2.15 + r(.3), .25, 1.0 + r(.6), tone())
    for i in range(13): # crown whorl
        p = 20 + 320 * i / 12 + r(6); add([p + 24, p + 8, p + r(8)], [.2, 5, 11.6 + r(1.7)], [.75, 1.7, 1.9], 1.75 + r(.25), .24, .75 + r(.3), tone() + .03)
    # both sides alike, because one side picture has to speak for both: a long lock in front of the ear, the rest tucked behind it
    for q in (([40, 58, 66, 63], [4, 11, 17.5, 22.6], [.9, 1.8, 1.45, .9], 1.5), ([50, 69, 76, 73], [4, 11, 18, 26.0], [.8, 1.65, 1.35, .5], 1.75), ([58, 80, 87, 86], [4, 10, 15.4, 20.4], [.7, 1.45, 1.5, 1.2], 1.7), ([64, 90, 108, 118], [4, 10, 15.6, 24.4], [.6, 1.35, 1.45, .8], 1.95), ([70, 92, 99, 99], [6, 12, 17.5, 23.6], [.9, 1.6, 2.0, 2.3], .85)):
        for s in (1, -1): add([v * s for v in q[0]], *q[1:], shade_=tone())
    # fringe: parted on her left, swept to her right
    for q in (([26, 14, 2, -4], [4.2, 9.4, 13.2, 15.4], [1.0, 1.75, 1.75, 1.2], 1.45), ([22, 4, -10, -16], [4.0, 9.0, 13.2, 17.0], [1.05, 2.0, 1.95, 1.2], 1.6), ([18, -10, -24, -30], [3.8, 9.0, 13.6, 16.6], [1.0, 2.0, 1.95, 1.35], 1.6), ([14, -20, -38, -44], [3.7, 9.0, 13.8, 18.0], [.98, 2.0, 1.9, 1.25], 1.65), ([10, -32, -50, -55], [3.6, 9.0, 14.0, 18.8], [.95, 1.9, 1.75, 1.2], 1.6), ([28, 25, 17, 13], [4.6, 9.2, 12.4, 14.2], [.9, 1.45, 1.35, 1.0], .9), ([4, -36, -58, -66], [3.4, 8.2, 13.0, 17.2], [.85, 1.6, 1.6, 1.3], 1.9), ([32, 40, 46, 48], [4.4, 9.2, 13.4, 17.4], [1.0, 1.75, 1.6, 1.0], 1.5), ([36, 52, 59, 60], [4.2, 9.6, 14.2, 20.0], [.9, 1.7, 1.4, .8], 1.5), ([24, 8, -7, -11], [4.4, 9.2, 12.6, 14.6], [1.2, 2.2, 2.3, 1.8], .85), ([16, -18, -34, -36], [3.9, 9.0, 13.0, 15.6], [1.2, 2.3, 2.35, 1.9], .85)): add(*q, shade_=tone() + .03, thick=.27)
    for q in (([190, 178, 160], [.4, 2.6, 5.2], [.8, 2.3, 3.0], .85), ([160, 140, 120], [.6, 3.0, 6], [.8, 2.0, 2.6], .8), ([215, 215, 208], [.6, 3.0, 5.6], [.8, 1.9, 2.5], .7)): add(*q, shade_=.05, thick=.4)
    n = 0; P, T, c = [], [], []
    for v, f, k in V: P.append(v); T.append(f + n); c.append(k); n += len(v)
    add_part('hair', np.concatenate(P), np.concatenate(T), np.concatenate(c))
def make_earring():
    x, y, z = 8.15, 1.3, 150.3; b = Block((x - 1.6, y - 1.8, z - 6.0), (x + 1.4, y + 1.8, z + .9), .06); a = np.linspace(0, 2 * math.pi, 25); put('earring', np.minimum(tube(b, np.c_[np.full(25, x), y + .95 * np.sin(a), z - 1.0 + .95 * np.cos(a), np.full(25, .20)], far=1.5), np.minimum(tube(b, [[x, y, z - 1.9, .16], [x, y, z - 2.5, .16]], far=1.5), tube(b, [[x, y, z - 2.3, .30], [x, y, z - 2.6, .62], [x, y, z - 2.8, .62]], far=1.5, k=.2))), b, BRASS); put('earring drop', join(egg(b, (x, y, z - 3.9), (.62, .72, 1.05)), tube(b, [[x, y, z - 3.4, .5], [x, y, z - 2.6, .3]], far=1.5), .5), b, rgb('#e8624a'))
    for k in ('earring', 'earring drop'): P, T, c = PART[k]; PART[k] = np.r_[P, P * [-1, 1, 1]], np.r_[T, T[:, ::-1] + len(P)], np.r_[c, c]

# ---------------------------------------------------------------- the painted face: a picture seen from the front, x -9..9, z 140..158 cm
FACE, N = (-9., 140., 18.), 1536
def paint_face():
    u = np.arange(N) / N * FACE[2]; X, Z = np.meshgrid((FACE[0] + u).astype(F32), (FACE[1] + u).astype(F32)); im = np.ones((N, N, 3), F32) * SKIN; px = FACE[2] / N
    def lay(m, col): im[:] = im * (1 - m[..., None]) + np.asarray(col, F32) * m[..., None]
    def inside(p, soft=1.2):
        m = np.zeros((N, N), F32); q = np.array(p, float); lo, hi = np.clip((np.array([q.min(0), q.max(0)]) + [[-.3], [.3]] - FACE[:2]) / px, 0, N).astype(int); sl = slice(lo[1], hi[1]), slice(lo[0], hi[0]); m[sl] = np.clip(.5 - outline(q, X[sl], Z[sl]) / (soft * px), 0, 1); return m
    def fill(p, col, soft=1.2, amount=1.): lay(inside(p, soft) * amount, col)
    def line(p, w, col, amount=1.):
        P = np.array(p, float); t = np.linspace(0, 1, 40); q = flow(np.linspace(0, 1, len(P)), P, t); k = np.gradient(q, axis=0); k /= np.linalg.norm(k, axis=1)[:, None]; s = np.interp(t, np.linspace(0, 1, len(w)), w)[:, None]; m = np.c_[-k[:, 1], k[:, 0]]; fill(np.r_[q + m * s, (q - m * s)[::-1]], col, 1.5, amount)
    glow = lambda x, z, a, c, col, k: lay(k * np.exp(-((np.abs(X) - x) / a) ** 2 - ((Z - z) / c) ** 2), col); dark = HAIR * .40; glow(4.5, 150.3, 1.5, .85, rgb('#ef9a86'), .50); glow(0, 149.9, .6, .45, rgb('#eda287'), .30); glow(3.2, 155.3, 1.9, .6, rgb('#e9b295'), .30); lay(.35 * ss(145.2, 142.6, Z), rgb('#e0a98a'))
    for s in (1, -1):
        M = lambda p: np.array(p, float) * [s, 1]; up = M([[1.48, 152.65], [1.80, 153.75], [2.50, 154.62], [3.40, 154.86], [4.30, 154.42], [4.88, 153.35]]); low = M([[4.62, 152.25], [3.85, 151.55], [2.95, 151.42], [2.05, 151.85]]); hole = rounded(np.r_[up, low], 12); keep = im.copy(); fill(hole, rgb('#fdf9f5')); c = np.array([3.16 * s, 153.12]); d = np.hypot((X - c[0]) / 1.13, (Z - c[1]) / 1.68); r = lambda k, soft=.02: np.clip((k - d) / soft + .5, 0, 1); h = ss(151.7, 154.6, Z)[..., None]
        lay(r(1.), rgb('#4a2413')); lay(r(.90), (rgb('#f3b84e') * (1 - h) + rgb('#7a3a1c') * h).astype(F32)); lay(r(.42), rgb('#2a130d')); lay(.85 * np.exp(-((X - c[0]) / .70) ** 2 - ((Z - 152.05) / .36) ** 2) * r(.88), rgb('#ffe08c')); lay(np.clip(1.6 - np.hypot((X - c[0] + .42) / .34, (Z - 153.95) / .42) * 1.4, 0, 1), (1, 1, 1)); lay(np.clip(1.5 - np.hypot((X - c[0] - .46) / .18, (Z - 152.40) / .20) * 1.4, 0, 1) * .9, (1, 1, 1)); lay(.38 * ss(153.7, 154.7, Z) * inside(hole), rgb('#7d6a86')); ins = inside(hole)[..., None]; im[:] = im * ins + keep * (1 - ins)
        line(np.r_[M([[1.36, 152.42]]), up, M([[5.26, 153.02]])], [.03, .09, .17, .22, .24, .21, .03], dark); line(M([[4.65, 154.2], [5.05, 154.12], [5.42, 154.3]]), [.12, .08, .01], dark); line(M([[4.85, 153.0], [4.62, 152.2], [3.85, 151.48], [2.95, 151.34], [2.15, 151.7]]), [.09, .06, .045, .035, .015], dark * 1.6); line(M([[1.9, 155.05], [2.7, 155.55], [3.6, 155.62], [4.6, 155.12]]), [.02, .045, .05, .02], rgb('#c98672')); line(M([[1.45, 156.45], [2.4, 156.98], [3.5, 157.12], [4.5, 156.8], [5.2, 156.2]]), [.12, .19, .17, .11, .02], HAIR * .60)
    fill(rounded([[-1.15, 147.22], [-.6, 147.50], [-.22, 147.62], [0, 147.55], [.22, 147.62], [.6, 147.50], [1.15, 147.22], [.6, 147.06], [0, 147.0], [-.6, 147.06]]), rgb('#e3907f'), 8, .85); fill(rounded([[-1.0, 147.10], [-.5, 147.0], [0, 146.97], [.5, 147.0], [1.0, 147.10], [.6, 146.62], [0, 146.44], [-.6, 146.62]]), rgb('#eb9f8f'), 10, .85); lay(.40 * np.exp(-((X) / .36) ** 2 - ((Z - 146.75) / .11) ** 2), rgb('#ffdfd3')); line([[-1.66, 147.42], [-1.35, 147.20], [-.65, 147.05], [0, 147.0], [.65, 147.05], [1.35, 147.20], [1.66, 147.42]], [.03, .055, .05, .045, .05, .055, .03], rgb('#8c3a35')); line([[-.24, 149.52], [0, 149.45], [.24, 149.52]], [.02, .04, .02], rgb('#c47a63'), .8)
    return np.dstack([im, np.ones((N, N, 1), F32)])

# ---------------------------------------------------------------- pictures
def linear(c): return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
def mesh(name, P, T, c, tex=None):
    me = bpy.data.meshes.new(name); me.from_pydata(P.tolist(), [], T.tolist()) if len(T) < 5000 else fast(me, P, T); me.shade_smooth(); o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o); me.color_attributes.new('col', 'FLOAT_COLOR', 'POINT').data.foreach_set('color', np.c_[linear(c), np.ones(len(P))].astype(F32).ravel()); m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; s = nt.nodes['Principled BSDF']; metal = np.allclose(c.mean(0), BRASS, atol=.02); s.inputs['Roughness'].default_value = .38 if metal else .75 if tex is None else .6; s.inputs['Specular IOR Level'].default_value = .6 if metal else .15
    if tex is not None: uv = me.uv_layers.new(name='UVMap'); q = (P[:, [0, 2]] - FACE[:2]) / FACE[2]; q = np.where((P[:, 1] > 3)[:, None], [.02, .75], q); uv.data.foreach_set('uv', q[T].astype(F32).ravel()); a = nt.nodes.new('ShaderNodeTexImage'); a.image = tex; a.extension = 'EXTEND'
    else: a = nt.nodes.new('ShaderNodeVertexColor'); a.layer_name = 'col'
    nt.links.new(a.outputs['Color'], s.inputs['Base Color']); me.materials.append(m); return o
def fast(me, P, T): me.vertices.add(len(P)); me.vertices.foreach_set('co', P.astype(F32).ravel()); me.loops.add(3 * len(T)); me.loops.foreach_set('vertex_index', T.astype(np.int32).ravel()); me.polygons.add(len(T)); me.polygons.foreach_set('loop_start', np.arange(0, 3 * len(T), 3, dtype=np.int32)); me.update(calc_edges=True)
def stage():
    bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; sc.render.engine = 'CYCLES'; sc.cycles.samples = int(OPT.get('samples', 48)); sc.cycles.use_denoising = True; sc.cycles.max_bounces = 3; sc.render.film_transparent = True; sc.view_settings.view_transform = 'Standard'; w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (1, 1, 1, 1); w.node_tree.nodes['Background'].inputs[1].default_value = .62; w.light_settings.distance = 20; l = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN')); l.data.energy = 1.75; l.data.angle = math.radians(70); sc.collection.objects.link(l); c = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); c.data.type = 'ORTHO'; c.data.clip_end = 1000; sc.collection.objects.link(c); sc.camera = c; return sc, c, l
def take(sc, cam, sun, view, path, size, frame):
    from mathutils import Vector
    a = math.radians(dict(front=0, side=90, back=180).get(view) if view in ('front', 'side', 'back') else float(view)); n = Vector((math.sin(a), -math.cos(a), 0)); x, z, wide, high = frame; cam.location = Vector((0, 0, z)) + n * 300 + Vector((math.cos(a), math.sin(a), 0)) * x; cam.rotation_euler = (-n).to_track_quat('-Z', 'Y').to_euler(); side = Vector((math.cos(a), math.sin(a), 0)); sun.rotation_euler = (n * -1 + side * .35 + Vector((0, 0, -.75))).to_track_quat('-Z', 'Y').to_euler(); cam.data.ortho_scale = max(wide, high); sc.render.resolution_x, sc.render.resolution_y = int(size * wide / high), size; sc.render.filepath = path; sc.render.image_settings.file_format = 'PNG'; sc.render.image_settings.color_mode = 'RGBA'; bpy.ops.render.render(write_still=True); im = bpy.data.images.load(path); im.colorspace_settings.name = 'Non-Color'; w, h = im.size; q = np.empty(w * h * 4, F32); im.pixels.foreach_get(q); q = q.reshape(h, w, 4); q[..., :3] = q[..., :3] * q[..., 3:] * 1 + 1 - q[..., 3:]; q[..., 3] = 1; bpy.data.images.remove(im); im = bpy.data.images.new('o', w, h); im.colorspace_settings.name = 'Non-Color'; im.pixels.foreach_set(q.ravel()); im.filepath_raw = path; im.file_format = 'PNG'; sc.render.image_settings.color_mode = 'RGB'; im.save(); bpy.data.images.remove(im)
SETS = dict(dressed=('body.arm', 'body.head', 'shirt', 'jacket', 'trim', 'pocket', 'scarf', 'scarf tail', 'fringe', 'trousers', 'trouser pocket', 'belt', 'belt loops', 'boots', 'boot cuffs', 'boot straps', 'soles', 'buckle', 'studs L', 'studs R', 'gloves', 'glove straps', 'hair cap', 'hair', 'earring', 'earring drop'), body=('body.arm', 'body.head', 'body.shirt', 'body.tights', 'hair cap', 'hair'))
def normal(P, T): return np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
def save_truth(path, total=46000):
    """Points spread evenly over every part; 'seen' = visible from somewhere when she is dressed."""
    V, F, o = [], [], 0
    for k in SETS['dressed']: P, T, _ = PART[k]; V.append(P); F.append(T + o); o += len(P)
    tree = BVHTree.FromPolygons(np.concatenate(V).tolist(), np.concatenate(F).tolist()); a = np.linspace(0, 2 * math.pi, 16, endpoint=False); D = np.concatenate([np.c_[np.sin(a) * math.cos(e), np.cos(a) * math.cos(e), np.full(16, math.sin(e))] for e in (-.5, 0, .5)]); area = {k: np.linalg.norm(normal(P, T), axis=1) / 2 for k, (P, T, _) in PART.items()}; whole = sum(v.sum() for v in area.values()); pts, names, seen, r = [], [], [], np.random.default_rng(1)
    for k, (P, T, _) in PART.items():
        n = int(max(total * area[k].sum() / whole, 300)); i = r.choice(len(T), n, p=area[k] / area[k].sum()); u, v = r.random((2, n)); u, v = np.where(u + v > 1, 1 - u, u), np.where(u + v > 1, 1 - v, v); q = P[T[i, 0]] + (P[T[i, 1]] - P[T[i, 0]]) * u[:, None] + (P[T[i, 2]] - P[T[i, 0]]) * v[:, None]; N_ = normal(P, T)[i]; N_ /= np.linalg.norm(N_, axis=1)[:, None] + 1e-9; s = np.zeros(n, bool)
        if k in SETS['dressed']:
            for j in range(n):
                p = (q[j] + N_[j] * .03).tolist(); s[j] = any(tree.ray_cast(p, d.tolist())[0] is None for d in D[D @ N_[j] > .15])
        pts.append(q / 100); names += [k] * n; seen.append(s)
    lab, idx = np.unique(names, return_inverse=True); np.savez_compressed(path, points=np.round(np.concatenate(pts), 4).astype(F32), part=idx.astype(np.uint8), names=lab, seen=np.concatenate(seen)); print('truth', len(idx), 'points', os.path.getsize(path) // 1024, 'KB')
if __name__ == '__main__':
    import time; t0 = time.time(); make_body(); print('body', round(time.time() - t0, 1)); make_clothes(); print('clothes', round(time.time() - t0, 1)); make_hair(); make_earring(); print('hair', round(time.time() - t0, 1), sum(len(v[1]) for v in PART.values()), 'triangles'); face = paint_face(); size = int(OPT.get('size', 2200)); views = OPT.get('views', 'front,side,back').split(','); f = [float(v) for v in OPT['zoom'].split(',')] if 'zoom' in OPT else None
    for s in OPT.get('sets', 'dressed,body').split(','):
        sc, cam, sun = stage(); im = bpy.data.images.new('face', N, N); im.pixels.foreach_set(face.astype(F32).ravel()); im.pack()
        for k in SETS[s]: mesh(k, *PART[k], im if k == 'body.head' else None)
        for v in views: take(sc, cam, sun, v, os.path.join(OUT, ('' if s == 'dressed' else 'body_') + v + '.png'), size, (f[0], f[1], f[2], f[2]) if f else (0, 85, 96 if v != 'side' else 60, 178)); print(s, v, round(time.time() - t0, 1), flush=True)
    if 'zoom' not in OPT and 'views' not in OPT: save_truth(os.path.join(OUT, 'truth.npz'))
