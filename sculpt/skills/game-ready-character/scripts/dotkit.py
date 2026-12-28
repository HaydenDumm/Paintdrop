"""Shapes from dots, used by dots.py. Everything here is measured in canvas units: x across the front picture (0 = middle, her left hand at +), d depth as the side picture
shows it (0 = middle, her face at -), y rows (0 = top of the figure, 1000 = soles). One unit = height / 1000. A solid is a field of distances: below 0 inside."""
import numpy as np
if __package__:
    from . import limbs
else:
    import limbs
F32 = np.float32

# ---------------------------------------------------------------- curves
def curve(t, v, q, soft=False):
    """Smooth curve through dots (t, v) read at q. Never overshoots, unless soft (rounder, for paths)."""
    t = np.asarray(t, float) + np.arange(len(t)) * 1e-4; v = np.asarray(v, float); q = np.clip(q, t[0], t[-1])
    if len(t) == 1: return np.full(np.shape(q), v[0], F32)
    h = np.diff(t); s = np.diff(v) / h; m = np.r_[s[0], np.zeros(len(t) - 2), s[-1]]
    if len(t) > 2:
        if soft: m[1:-1] = (v[2:] - v[:-2]) / (t[2:] - t[:-2])
        else: a, b = s[:-1], s[1:]; w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]; ok = a * b > 0; m[1:-1] = np.where(ok, (w1 + w2) / np.where(ok, w1 / np.where(ok, a, 1) + w2 / np.where(ok, b, 1), 1), 0)
    i = np.clip(np.searchsorted(t, q, 'right') - 1, 0, len(h) - 1); u = (q - t[i]) / h[i]; u2, u3 = u * u, u * u * u
    return ((2 * u3 - 3 * u2 + 1) * v[i] + (u3 - 2 * u2 + u) * h[i] * m[i] + (3 * u2 - 2 * u3) * v[i + 1] + (u3 - u2) * h[i] * m[i + 1]).astype(F32)
def loop(p, step=2.):
    """Closed smooth outline through dots; a dot given twice is a sharp corner."""
    p = np.asarray(p, float)[:, :2]; n = len(p); m = (np.roll(p, -1, 0) - np.roll(p, 1, 0)) / 2; out = []
    for i in range(n):
        a, b, ma, mb = p[i], p[(i + 1) % n], m[i], m[(i + 1) % n]; L = np.hypot(*(b - a))
        if L < 1e-6: continue
        u = np.linspace(0, 1, max(int(L / step), 1), endpoint=False)[:, None]; k = lambda v: v * min(1, L / (np.hypot(*v) + 1e-9)); ma, mb = k(ma), k(mb)
        out.append((2 * u ** 3 - 3 * u ** 2 + 1) * a + (u ** 3 - 2 * u ** 2 + u) * ma + (3 * u ** 2 - 2 * u ** 3) * b + (u ** 3 - u ** 2) * mb)
    return np.concatenate(out)
def polydist(p, x, y):
    """Distance to a closed outline on the open grid x (nx,1), y (1,ny); negative inside."""
    best = np.full((x.size, y.size), 1e9, F32); ins = np.zeros((x.size, y.size), bool); x, y = x.reshape(-1, 1).astype(F32), y.reshape(1, -1).astype(F32)
    for a, b in zip(p, np.roll(p, -1, 0)):
        e = b - a; w = (x - a[0]) * e[0] + (y - a[1]) * e[1]; t = np.clip(w / (e @ e + 1e-12), 0, 1); best = np.minimum(best, (x - a[0] - t * e[0]) ** 2 + (y - a[1] - t * e[1]) ** 2)
        if a[1] != b[1]: ins ^= ((a[1] > y) != (b[1] > y)) & (x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0])
    best = np.sqrt(best); return np.where(ins, -best, best).astype(F32)

# ---------------------------------------------------------------- fields
def smin(a, b, k):
    if np.ndim(k) == 0 and k <= 0: return np.minimum(a, b)
    h = np.maximum(k - np.abs(a - b), 0) / k; return np.minimum(a, b) - h * h * k * .25
def smax(a, b, k): return -smin(-a, -b, k)
def even(a, h):
    """Turn a field that is only right at its surface into real distances nearby."""
    if min(a.shape) < 3: return a
    g = np.gradient(a, h); return a / np.clip(np.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2), .4, 5)
class Box:
    """A block of voxels aligned to multiples of h, with open coordinate grids x, d, y."""
    def __init__(s, lo, hi, h, whole=None):
        s.h = h; s.lo = np.floor(np.asarray(lo, float) / h).astype(int) if whole is None else lo; s.n = (np.ceil(np.asarray(hi, float) / h).astype(int) - s.lo + 1) if whole is None else hi
        c = [((np.arange(n) + l) * h).astype(F32) for n, l in zip(s.n, s.lo)]; s.x, s.d, s.y = c[0][:, None, None], c[1][None, :, None], c[2][None, None, :]
    def cut(s, lo, hi):
        a = np.maximum(np.floor(np.asarray(lo, float) / s.h).astype(int) - s.lo, 0); b = np.minimum(np.ceil(np.asarray(hi, float) / s.h).astype(int) - s.lo + 1, s.n)
        if (b - a < 1).any(): return None, None
        return tuple(slice(i, j) for i, j in zip(a, b)), Box(a + s.lo, b - a, s.h, True)
FAR = 60.
MARGIN = 11. # how far around a part its distances are known; dots.py widens it when layers lie on layers

def ring_table(p):
    R = np.array([list(r) + [None] * (6 - len(r)) for r in p['rings']], object); y = R[:, 0].astype(float); o = np.argsort(y, kind='stable'); R = R[o]; y = y[o]; l, r = R[:, 1].astype(float), R[:, 2].astype(float); ax = p.get('d', 0.); ratio = p.get('ratio', .72)
    def depth(col, sg): # null: taken from the rows above and below that have a number; none at all: from the width
        have = [i for i, v in enumerate(R[:, col]) if v is not None]
        if len(have) < 2: return np.array([ax + sg * (b - a) / 2 * ratio if v is None else v for v, a, b in zip(R[:, col], l, r)], float)
        return np.where([v is None for v in R[:, col]], curve(y[have], [float(R[i, col]) for i in have], y), [0. if v is None else float(v) for v in R[:, col]]).astype(float)
    f, k = depth(3, -1), depth(4, 1); s = np.array([p.get('square', 2.2) if v is None else v for v in R[:, 5]], float)
    return y, l, r, f, k, s
def bump(q, v, X, Y):
    """Smooth surface over the plane that has the value v[i] at the dot q[i] and fades to nothing a few dots further on."""
    D = np.sqrt(((q[:, None] - q[None]) ** 2).sum(2)); near = np.sort(D + np.eye(len(q)) * 1e9, 1)[:, :3].mean(1) if len(q) > 3 else np.full(len(q), 12.); r = np.clip(near * 2.6, 8, 90)
    # Column j is the actual influence of landmark j on all the others,
    # using that landmark's radius at both solve and evaluation time.
    w = lambda t: np.clip(1 - t, 0, 1) ** 4 * (4 * t + 1)
    A = w(D / r[None, :])
    a = np.linalg.lstsq(np.vstack((A, .02 * np.eye(len(q)))), np.r_[v, np.zeros(len(q))], rcond=None)[0]
    out = np.zeros(np.broadcast(X, Y).shape, F32)
    for c, k, h in zip(q, a, r): out += (k * w(np.sqrt((X - c[0]) ** 2 + (Y - c[1]) ** 2) / h)).astype(F32)
    return out
def through(q, v, X, Y):
    """The smoothest surface over the plane through the values v at the dots q, everywhere (thin plate)."""
    U = lambda r2: .5 * r2 * np.log(r2 + 1e-9); n = len(q); m = q.mean(0); s = np.ptp(q, 0).max() + 1e-6; q = (q - m) / s; A = np.zeros((n + 3, n + 3)); A[:n, :n] = U(((q[:, None] - q[None]) ** 2).sum(2)) + np.eye(n) * 1e-4; A[:n, n] = A[n, :n] = 1; A[:n, n + 1:] = q; A[n + 1:, :n] = q.T; w = np.linalg.lstsq(A, np.r_[v, 0, 0, 0], rcond=None)[0]; X, Y = (X - m[0]) / s, (Y - m[1]) / s; out = w[n] + w[n + 1] * X + w[n + 2] * Y
    for c, k in zip(q, w): out = out + k * U((X - c[0]) ** 2 + (Y - c[1]) ** 2)
    return out.astype(F32)
def pulled(p, table, b):
    """Dots with a depth on a rings part (points: [[x, y, d], ...]): the depth coordinate is bent so that the surface runs through them."""
    y, l, r, f, k, s = table; q = np.array(p['points'], float); c = lambda v: curve(y, v, q[:, 1]).astype(float); L, R, A, B, e = c(l), c(r), c(f), c(k), c(s); cx, hx, cd, hd = (L + R) / 2, (R - L) / 2, (A + B) / 2, (B - A) / 2; u = np.abs((q[:, 0] - cx) / np.maximum(hx, .3)); ok = (u < .985) & (q[:, 1] > y[0]) & (q[:, 1] < y[-1]); q, u, cd, hd, e = q[ok], u[ok], cd[ok], hd[ok], e[ok]; h = hd * (1 - u ** e) ** (1 / e); out = b.d; X, Y = b.x[:, :, 0], b.y[:, 0]
    mid = curve(y, (f + k) / 2, np.clip(b.y, y[0], y[-1])); half = np.maximum(curve(y, (k - f) / 2, np.clip(b.y, y[0], y[-1])), 2.)
    for sg in (-1, 1):
        m = (q[:, 2] - cd) * sg >= 0
        if m.any(): v = q[m, 2] - (cd[m] + sg * h[m]); lim = hd[m] * .85; out = out - bump(q[m, :2], np.clip(v, -lim, lim), X, Y)[:, None, :] * (lambda t: t * t * (3 - 2 * t))(np.clip((b.d - mid) * sg / half * 1.6, 0, 1))
    return out
def rings(p, b):
    y, l, r, f, k, s = table = ring_table(p); dd = pulled(p, table, b) if p.get('points') else b.d; tilt = p.get('tilt', 0.); ye = b.y + (b.d - (f + k).mean() / 2) * tilt if tilt else b.y; q = np.clip(ye, y[0], y[-1]); g = lambda v: curve(y, v, q)
    L, R, A, B = g(l), g(r), g(f), g(k); cx, hx, cd, hd = (L + R) / 2, np.maximum((R - L) / 2, .3), (A + B) / 2, np.maximum((B - A) / 2, .3); top, bot = p.get('cap', [0, 0])
    for c, dist in ((top, q - y[0]), (bot, y[-1] - q)):
        if c: m = np.sqrt(np.clip(1 - np.clip(1 - dist / c, 0, 1) ** 2, .0004, 1)); hx = hx * m; hd = hd * m
    X, Y = b.x - cx, dd - cd; rho = np.sqrt(X * X + Y * Y)
    if p.get('seat'):
        Y = limbs.seat(X,Y,q,hd,p['seat'])
    if p.get('pectorals'):
        Y = limbs.pectorals(X,Y,q,hx,hd,p['pectorals'])
    if p.get('folds'): n, amp = p['folds'][:2]; grow = np.clip((q - y[0]) / (y[-1] - y[0]), 0, 1) ** .8; m = 1 + amp * grow * np.cos(n * np.arctan2(X / hx, -Y / hd) + (p['folds'][2] if len(p['folds']) > 2 else 0)) / np.maximum((hx + hd) / 2, 1); hx, hd = hx * m, hd * m
    if p.get('kind') == 'limb':
        inner, fore, e = limbs.sections(p, (q-y[0])/max(y[-1]-y[0], 1.e-6))
        e = e.astype(F32)
        right = 1 if (l+r).mean() >= 0 else -1
        U = limbs.skew(X/hx, right*inner.astype(F32))
        V = limbs.skew(Y/hd, fore.astype(F32))
    else:
        e = g(s)
        U, V = X/hx, Y/hd
    if p.get('sole'):
        U,V,e,rise = limbs.sole(X,Y,hx,hd,q,y[0],y[-1],1 if (l+r).mean()>=0 else -1,p['sole'])
    u = (np.abs(U) ** e + np.abs(V) ** e) ** (1 / e)
    side = np.where(u > .08, rho * (1 - 1 / np.maximum(u, .08)), -np.minimum(hx, hd)).astype(F32); side = np.broadcast_to(side, b.n).copy(); side = even(side, b.h); end = np.maximum(y[0] - ye, ye - y[-1])
    if p.get('sole'):
        end = np.maximum(y[0]-ye,ye-y[-1]+rise)
    if p.get('hollow'): t = max(p['hollow'], 1.6 * b.h); side = np.maximum(side, -(side + t)); return smax(side, end, min(1.5, t))
    return smax(side, end, p.get('round', 3.))
def tube_line(p):
    """Dense path of a tube: points (x, d, y), half widths across and deep, the direction 'across'."""
    if '_line' in p: return p['_line']
    q = [list(v) + [None] * (5 - len(v)) for v in p['dots']]; a, y, r = (np.array([v[i] for v in q], float) for i in range(3)); dep = np.array([p.get('d', 0.) if v[3] is None else v[3] for v in q], float); rd = np.array([max(v[2] * p.get('flat', 1.), .6) if v[4] is None else v[4] for v in q], float); side = p.get('view') == 'side'
    P = np.stack([dep, a, y] if side else [a, dep, y], 1); t = np.r_[0, np.cumsum(np.maximum(np.linalg.norm(np.diff(P, axis=0), axis=1), 1e-3))]; step = float(np.clip(.09 * np.median(r), 1., 4)); s = np.linspace(0, t[-1], max(int(t[-1] / step), 2) + 1)
    C = np.stack([curve(t, P[:, i], s, True) for i in range(3)], 1).astype(float); rr = np.maximum(curve(t, r, s), .6); rb = np.maximum(curve(t, rd, s), .5); T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1)[:, None] + 1e-9
    V = np.array([1., 0, 0] if side else [0, 1., 0]); A = np.cross(T, V); n_ = np.linalg.norm(A, axis=1); A[n_ < .02] = [0, 1., 0] if side else [1., 0, 0]; A /= np.linalg.norm(A, axis=1)[:, None] + 1e-6 # a horn that points at the viewer has no 'across' of its own
    if p.get('twist'): # degrees per dot or one number: turns a ribbon or a lock around its own path
        tw = np.radians(np.broadcast_to(np.asarray(p['twist'], float), len(t))); w = curve(t, tw, s, True)[:, None]; A = A * np.cos(w) + np.cross(T, A) * np.sin(w)
    p['_line'] = (C, rr, rb, A); return p['_line']
def tube(p, b):
    if p.get('kind') == 'limb' and p.get('rows') is True:
        return rings(limbs.loft(p), b)
    C, rr, rb, A = tube_line(p); out = np.full(b.n, FAR, F32); way = np.diff(C, axis=0); way /= np.linalg.norm(way, axis=1)[:, None] + 1e-9; turn = np.r_[0, np.tan(np.arccos(np.clip((way[1:] * way[:-1]).sum(1), .3, 1)) * .52), 0]
    offsets = limbs.tube_offsets(p,C,A) if p.get('kind') == 'limb' else None
    for i in range(len(C) - 1):
        a, c = C[i], C[i + 1]; r = max(rr[i], rr[i + 1], rb[i], rb[i + 1]); r = (r if i in (0, len(C) - 2) else r * np.sqrt(np.clip(1 - way[i] ** 2, 0, 1)) + r * turn[i:i + 2].max()) + MARGIN; sl, s = b.cut(np.minimum(a, c) - r, np.maximum(a, c) + r)
        if sl is None: continue
        e = c - a; L = np.sqrt(e @ e) + 1e-9; T = e / L; Q = A[i] - T * (A[i] @ T); Q /= np.linalg.norm(Q) + 1e-9; B = np.cross(T, Q); X, D, Y = s.x - F32(a[0]), s.d - F32(a[1]), s.y - F32(a[2]); dot = lambda v: X * F32(v[0]) + D * F32(v[1]) + Y * F32(v[2])
        w = dot(T); t = np.clip(w / L, 0, 1); u, v, z = dot(Q), dot(B), w - t * F32(L); Q1 = A[i + 1] - T * (A[i + 1] @ T); Q1 /= np.linalg.norm(Q1) + 1e-9
        if .5 < Q @ Q1 < .99999: a_ = np.arccos(min(Q @ Q1, 1.)) * np.sign(Q1 @ B) * t; ca, sa = np.cos(a_), np.sin(a_); u, v = u * ca + v * sa, v * ca - u * sa # 'across' turns evenly along the piece: no rings on twisted locks
        ra, rd = rr[i] + (rr[i + 1] - rr[i]) * t, rb[i] + (rb[i + 1] - rb[i]) * t; lo = np.minimum(ra, rd); k = p.get('square', 2.); far = np.sqrt(u * u + v * v)
        if i: z = np.where(z < 0, np.minimum(z + far * F32(turn[i]) + .12, 0), z) # the wedge on the outside of a bend belongs to the tube
        if i < len(C) - 2: z = np.where(z > 0, np.maximum(z - far * F32(turn[i + 1]) - .12, 0), z)
        if offsets is None:
            q = (u / ra) ** 2 + (v / rd) ** 2 + (z / lo) ** 2 if k == 2 else (np.abs(u / ra) ** k + np.abs(v / rd) ** k + np.abs(z / lo) ** k) ** (2 / k)
        else:
            du,dv,k = (start+(end-start)*t for start,end in zip(offsets[i], offsets[i+1]))
            q = (np.abs(limbs.skew(u/ra,du))**k + np.abs(limbs.skew(v/rd,dv))**k + np.abs(z/lo)**k)**(2/k)
        q = np.sqrt(q); m = np.sqrt(u * u + v * v + z * z); out[sl] = np.minimum(out[sl], np.where(q > .08, m * (1 - 1 / np.maximum(q, .08)), -lo))
    lim = MARGIN - 4; near = out < lim; return np.where(near, even(out, b.h), np.maximum(out, lim)) # further out the blocks end and the numbers jump
def ball(p, b):
    """A rounded volume of the body: biceps, calf, breast, seat, cheek, knee. at = middle [x, y, d], size = half width, half height, half depth;
    drop 0..0.5 = fuller below, lean / pitch = degrees its top tips outward (front view) / backward (side view)."""
    c = p['at']; rx, ry, rd = p['size']; X, D, Y = b.x - F32(c[0]), b.d - F32(c[2]), b.y - F32(c[1]); a, t = np.radians(p.get('lean', 0.)), np.radians(p.get('pitch', 0.))
    if a: X, Y = X * F32(np.cos(a)) + Y * F32(np.sin(a)), Y * F32(np.cos(a)) - X * F32(np.sin(a))
    if t: D, Y = D * F32(np.cos(t)) + Y * F32(np.sin(t)), Y * F32(np.cos(t)) - D * F32(np.sin(t))
    k = 1 + p.get('drop', 0.) * np.clip(Y / ry, -1, 1)
    u, v, w = X / (rx * k), D / (rd * k), Y / ry
    if p.get('pads'):
        u,v,w = limbs.pads(u,v,w,p['pads'])
    q = np.sqrt(u * u + v * v + w * w); g = np.sqrt((u / (rx * k)) ** 2 + (v / (rd * k)) ** 2 + (w / ry) ** 2); return (np.where(q > .1, q * (q - 1) / np.maximum(g, 1e-6), -min(rx, ry, rd)) * np.ones(b.n, F32)).astype(F32)
def plane(p, b):
    """The outline of a plate or layer as distances in its own view, and the coordinate that looks away from the viewer."""
    s = p.get('view') == 'side'; q = loop(p['dots']) if p.get('smooth', True) else np.asarray(p['dots'], float)[:, :2]; e = polydist(q, b.d if s else b.x, b.y); return (e[None] if s else e[:, None]), (b.x if s else b.d), s
def plate(p, b):
    e, dep, s = plane(p, b)
    if 'from' in p: return np.maximum(np.maximum(p['from'] - dep, dep - p['to']), e).astype(F32) * np.ones(b.n, F32)
    P = np.array([list(v) + [p.get('d', 0.)] * (3 - len(v)) for v in p['dots']] + [list(v) for v in p.get('points', [])], float); c = P.mean(0); a = np.linalg.lstsq(np.c_[P[:, :2] - c[:2], np.ones(len(P))], P[:, 2], rcond=None)[0]; U = (b.d if s else b.x) - c[0]; mid = a[0] * U + a[1] * (b.y - c[1]) + a[2]; _, i = np.unique(P[:, :2], axis=0, return_index=True); Q = P[np.sort(i)]
    if len(Q) > 3 and np.abs(a[0] * (Q[:, 0] - c[0]) + a[1] * (Q[:, 1] - c[1]) + a[2] - Q[:, 2]).max() > 1: g = (b.d if s else b.x).ravel()[:, None]; m = through(Q[:, :2], Q[:, 2], g, b.y.reshape(1, -1)); mid = np.clip(m[None] if s else m[:, None], Q[:, 2].min() - 8, Q[:, 2].max() + 8) # a bent sheet: it runs through the depth of every dot
    if p.get('bow'): mid = mid + p['bow'] * (U / (np.ptp(P[:, 0]) / 2)) ** 2
    t = max(p.get('thick', 3.), .8 * b.h); puff = p.get('puff', .5); w = max(t * 1.5, 1.5); half = t * (1 - puff + puff * np.sqrt(np.clip(1 - np.clip(1 + e / w, 0, 1) ** 2, 0, 1))); return smax(even((np.abs(dep - mid) - half) * np.ones(b.n, F32), b.h), e, min(1., t))
def layer(p, b, under):
    """Cloth, belts, trims: the solid below, grown by 'thick' where the outline (or the rows) says so."""
    t = p.get('thick', 3.)
    if 'rows' in p: y0, y1 = p['rows']; ye = b.y + (b.d - p.get('d', 0.)) * p.get('tilt', 0.); e = np.maximum(y0 - ye, ye - y1)
    if 'dots' in p: q, dep, s = plane(p, b); e = np.maximum(e, q) if 'rows' in p else q
    out = smax(under - t, e * np.ones(b.n, F32), min(1.2, t)); face = p.get('face', 'all' if 'dots' not in p else 'front')
    if face != 'all': # only the half that the viewer sees
        ax = 0 if s else 1; ins = under < 0; n = b.n[ax]; has = ins.any(ax, keepdims=True); i0 = np.argmax(ins, ax, keepdims=True); i1 = n - 1 - np.argmax(np.flip(ins, ax), ax, keepdims=True); m = ((i0 + i1) / 2 + b.lo[ax]) * b.h; m = np.where(has, m, m[has].mean() if has.any() else 0)
        away = (dep - m) * (-1 if s else 1); out = np.maximum(out, away if face == 'front' else -away)
    if p.get('gap'): out = np.maximum(out, -(under - p['gap'])) # leaves room below: a loose cuff
    return out.astype(F32)

def reach(p, parts):
    """Corners (x, d, y) of the block a part can fill."""
    k = p['kind']; M = MARGIN
    if k == 'ball': c = np.array(p['at'], float)[[0, 2, 1]]; r = np.array(p['size'], float)[[0, 2, 1]] * (1 + p.get('drop', 0.)); r = np.full(3, r.max()) if p.get('lean') or p.get('pitch') else r; return c - r - M, c + r + M
    if k == 'rings':
        y, l, r, f, b, _ = ring_table(p); a = p['folds'][1] if p.get('folds') else 0; t = abs(p.get('tilt', 0.)) * (b.max() - f.min()); z = [v[2] for v in p.get('points', [])] or [0.]; return np.array([l.min() - a - M, min(f.min() - a, *z) - M, y[0] - t - M]), np.array([r.max() + a + M, max(b.max() + a, *z) + M, y[-1] + t + M])
    if k in ('tube','limb'): C, rr, rb, _ = tube_line(p); r = np.maximum(rr, rb)[:, None] + M; return (C - r).min(0), (C + r).max(0)
    q = np.asarray([v[:2] for v in p['dots']], float) if 'dots' in p else None; s = p.get('view') == 'side'
    if k == 'plate':
        z = [v[2] for v in p['dots'] + p.get('points', []) if len(v) > 2] or [p.get('d', 0.)]; z = z if np.ptp(z) < 2 else [min(z) - 8, max(z) + 8]; lo, hi = (p['from'], p['to']) if 'from' in p else (min(z) - p.get('thick', 3.) - abs(p.get('bow', 0)) - M, max(z) + p.get('thick', 3.) + abs(p.get('bow', 0)) + M); a, b = q.min(0) - M, q.max(0) + M
        return (np.array([lo, a[0], a[1]]), np.array([hi, b[0], b[1]])) if s else (np.array([a[0], lo, a[1]]), np.array([b[0], hi, b[1]]))
    R = [reach(parts[i], parts) for i in p['_on'] if not parts[i].get('cut')]; lo = np.min([r[0] for r in R], 0) - p.get('thick', 3.); hi = np.max([r[1] for r in R], 0) + p.get('thick', 3.)
    if 'rows' in p: t = abs(p.get('tilt', 0.)) * 80; lo[2] = max(lo[2], p['rows'][0] - t - M); hi[2] = min(hi[2], p['rows'][1] + t + M)
    if q is not None: i = 1 if s else 0; a, b = q.min(0) - M, q.max(0) + M; lo[i], hi[i], lo[2], hi[2] = max(lo[i], a[0]), min(hi[i], b[0]), max(lo[2], a[1]), min(hi[2], b[1])
    return lo, hi
def field(i, parts, box):
    """One part on a block of voxels: the slice it touches and its distances there."""
    p = parts[i]; sl, b = box.cut(*reach(p, parts))
    if sl is None: return None, None
    return sl, (rings(p, b) if p['kind'] == 'rings' else tube(p, b) if p['kind'] in ('tube','limb') else plate(p, b) if p['kind'] == 'plate' else ball(p, b) if p['kind'] == 'ball' else layer(p, b, solid(p['_on'], parts, b)[0]))
def melt(p):
    """How softly a part runs into its group when nothing is said: a thin wire must not swell where it crosses another."""
    if 'blend' in p: return p['blend']
    k = p['kind']; return 0 if k in ('layer', 'plate') else 2.5 if p['group'] == 'hair' else 12 if k == 'ball' else min(6, 1.5 * max(v[2] for v in p['dots'])) if k in ('tube','limb') else 6
def solid(ids, parts, box):
    """Several parts joined; the second result says which part each voxel belongs to."""
    out = np.full(box.n, FAR, F32); who = np.full(box.n, -1, np.int16)
    for i in ids:
        sl, a = field(i, parts, box)
        if sl is None: continue
        o = out[sl]
        if parts[i].get('cut'): out[sl] = np.maximum(o, -a); continue
        who[sl] = np.where(a < o, i, who[sl])
        p = parts[i]
        k = melt(p)
        if p.get('kind') == 'ball' and 'blend_below' in p:
            y = box.y[:,:,sl[2]]
            weight = np.clip(.5+(y-p['at'][1])/max(.8*p['size'][1],.1),0.,1.)
            k = np.maximum(.001, k+(float(p['blend_below'])-k)*weight)
        out[sl] = smin(o, a, k)
    return out, who

# ---------------------------------------------------------------- ready-made: a hand from three dots
def hand(p):
    """wrist, tip (of the middle finger), thumb = [x, y, d]. Fingers lie along front-back when the arm hangs; 'turn' rolls the hand, 'curl' 0..1 closes it."""
    v = lambda k: np.array([p[k][0], p[k][2] if len(p[k]) > 2 else 0., p[k][1]], float)
    W, tip = v('wrist'), v('tip'); s = 1 if W[0] >= 0 else -1; T = tip - W; L = np.linalg.norm(T); T /= L; q = np.array([0, -1., 0]) if abs(T[1]) < .95 else np.array([-s, 0., 0]); A = q - T * (q @ T); A /= np.linalg.norm(A); N = np.cross(T, A) * -s # A towards the thumb, N out of the palm
    a = np.radians(p.get('turn', 0.)); A, N = A * np.cos(a) + N * np.sin(a) * s, N * np.cos(a) - A * np.sin(a) * s; w = p.get('width', L * .40); curl = p.get('curl', .25); r = w * .125; out = []
    def add(name, pts, rr, rb, across): out.append(dict({k: v for k, v in p.items() if k not in ('wrist', 'tip', 'thumb', 'kind', 'name')}, name=f"{p['name']}.{name}", kind='tube', blend=2.5, snap=False, _raw=(np.array(pts), rr, rb, across), **({} if name == 'palm' else {'_pts': np.array(pts)[-4:]})))
    arc = p.get('palm_arc',0.)*np.array([s,0.,0.])
    thickness = p.get('palm_depth',1.)
    # A wide forearm entering a rolled palm needs a rounder transition.
    # The tangent is carried across the first metacarpal section only.
    wrist=p.get('wrist_r',w*.33)
    roundness=np.clip((wrist/w-.31)*12.,0.,1.) if p.get('round_wrist') and w>0 else 0.
    add('palm', [W, W + T * L * .16 + arc*.3, W + T * L * .34 + arc*.85, W + T * L * .47 + arc], [p.get('wrist_r', w * .33), w * .42, w * .5, w * .46], [wrist * (.75+.18*roundness), max(w * .22 * thickness, .85*wrist*roundness), w * .2 * thickness, w * .15 * thickness], A)
    for j, (o, k) in enumerate(((.375, .92), (.125, 1.), (-.125, .95), (-.375, .78))):
        b = W + T * L * (.46 - .025 * abs(o - .1) * 4) + A * o * w + arc; d = T + A * o * p.get('spread',.16); d /= np.linalg.norm(d); f = L * .54 * k; pts = [b - d * L * .08, b]; ang = 0
        for seg, c in ((.46, .35), (.31, .75), (.23, .6)): ang += c * curl * (1 + .15 * j); pts.append(pts[-1] + (d * np.cos(ang) + N * np.sin(ang)) * f * seg)
        add('finger%d' % (j + 1), pts, [r * .9, r * 1.05, r * 1.02, r * .92, r * .72], [r * .8, r * 1., r, r * .88, r * .66], A)
    th = v('thumb') if 'thumb' in p else W + T * L * .52 + A * w * .85 + N * w * .15; b = W + T * L * .12 + A * w * .28 + N * w * .06; m = (b + th) / 2 + A * w * .16; add('thumb', [b, m, m + (th - m) * .55, th], [r * 1.5, r * 1.45, r * 1.15, r * .8], [r * 1.4, r * 1.25, r * 1., r * .7], T); return out
def raw_line(p):
    P, r, rb, A = p.pop('_raw'); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; s = np.linspace(0, t[-1], max(int(t[-1] / 1.2), 2) + 1); C = np.stack([curve(t, P[:, i], s, True) for i in range(3)], 1).astype(float); p['_line'] = (C, curve(t, r, s), curve(t, rb, s), np.tile(A, (len(s), 1)))
