"""Paint tools for a character's paint.py:   from texkit import *
Every texel knows where on the body it sits, so mistakes are found by place and refilled from the right colour beside them.

arrays, one row per covered texel:  c colour, p position (x y z, ax = |x|), cv relief (0 fine, 1 wide; .5 = flat), ao, face (bool: on the flat face piece), part (index into materials.json parts)
masks you fill in:                  skin, hair (bool), shine (0..1; .85 = pearl/enamel, 1 = metal, eyes are set by draw_face)
tools: near share fix seen above majority settle despeckle tone crisp relief even_hair draw_face finish | curve path shape dist inside lay (drawing) | hsv ss"""
from kit import *
import brush as _brush
from brush import noise
cfg = settings(); sp = Space(cfg); STEP = int(os.environ.get('QUICK', 1)); R = cfg.SIZE // STEP # QUICK=2: a quarter of the texels, for trying things out
_get = lambda name: np.load(w(name), mmap_mode='r')[::STEP, ::STEP]; _C = _get('color.npy').astype(np.float32); _PL = _get('place.npy'); hit = (_C[..., 0] >= 0) & ~np.isnan(_PL[..., 0]); idx = np.flatnonzero(hit.ravel())
c = _C.reshape(-1, 3)[idx].clip(0, 1); p = _PL.reshape(-1, 3)[idx]; x, y, z = p.T; ax = abs(x); n = len(p); cv = _get('curv.npy').reshape(-1, 3)[idx].astype(np.float32).clip(0, 1); ao = _get('ao.npy').reshape(-1)[idx].astype(np.float32); part = _get('part.npy').reshape(-1)[idx] if os.path.exists(w('part.npy')) else np.zeros(n, np.int16); label = _get('label.npy').reshape(-1)[idx] if os.path.exists(w('label.npy')) else None; LABELS = __import__('json').load(open(w('materials.json'))).get('labels'); del _C, _PL
skin, hair, shine = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, np.float32); H = float(z.max())
def _chart(want=0):
    with bpy.data.libraries.load(w('low.blend')) as (a, b): b.meshes = [m for m in a.meshes if m.startswith('low')]
    me = max(b.meshes, key=lambda m: len(m.polygons)); nf = len(me.polygons); reg = np.empty(nf, np.int32); me.attributes['region'].data.foreach_get('value', reg); U = np.empty(nf * 6, np.float32); me.uv_layers['UVMap'].data.foreach_get('uv', U); U = U.reshape(-1, 3, 2) * R; o = np.zeros((R, R), bool)
    for t in U[reg == want]:
        lo = np.floor(t.min(0)).astype(int); hi = np.ceil(t.max(0)).astype(int); X, Y = np.meshgrid(np.arange(lo[0], hi[0] + 1) + .5, np.arange(lo[1], hi[1] + 1) + .5); a, b_, q = t; e = lambda p0, p1: (p1[0] - p0[0]) * (Y - p0[1]) - (p1[1] - p0[1]) * (X - p0[0]); s = np.stack([e(a, b_), e(b_, q), e(q, a)]); m = (s >= -1e-3).all(0) | (s <= 1e-3).all(0); o[Y.astype(int)[m], X.astype(int)[m]] = True
    return o.ravel()[idx]
face = _chart(); log('texels', n, 'of them face', int(face.sum()))

def near(src, vals, q, h, blur=1):
    """Average of vals over the texels in src (mask or weights) around every point of q, from the finest cells (h metres) that hold any."""
    src = np.asarray(src); on = src > 0; P, V = p[on], np.asarray(vals)[on]; W = None if src.dtype == bool else src[on].astype(np.float32); out = np.zeros((len(q), V.shape[1]), np.float32); need = np.ones(len(q), bool)
    if not len(P) or not len(q): return out
    lo = np.minimum(P.min(0), q.min(0)) - .01; hi = np.maximum(P.max(0), q.max(0)) + .01
    while need.any() and h < .3:
        dim = np.ceil((hi - lo) / h).astype(int) + 4; k = ((P - lo) / h).astype(int) + 1; k = np.ravel_multi_index(k.T, dim); N = int(dim.prod()); a = np.stack([np.bincount(k, V[:, i] if W is None else V[:, i] * W, N) for i in range(V.shape[1])] + [np.bincount(k, W, N)]).reshape(-1, *dim).astype(np.float32)
        for _ in range(blur):
            for j in (1, 2, 3): a = a * .5 + (np.roll(a, 1, j) + np.roll(a, -1, j)) * .25
        i = np.flatnonzero(need); f = (q[i] - lo) / h + .5; f0 = np.floor(f).astype(int); t = (f - f0).astype(np.float32); acc = np.zeros((a.shape[0], len(i)), np.float32); a = a.reshape(a.shape[0], -1); base = np.ravel_multi_index(f0.T, dim)
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1): acc += a[:, base + dx * dim[1] * dim[2] + dy * dim[2] + dz] * ((t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1]) * (t[:, 2] if dz else 1 - t[:, 2]))
        ok = acc[-1] > 1e-3; out[i[ok]] = (acc[:-1, ok] / acc[-1, ok]).T; need[i[ok]] = False; h *= 2
    return out
def share(flag, where, q, h, blur=1): """How much of the neighbourhood (0..1) carries the flag."""; return near(where, np.asarray(flag)[:, None].astype(np.float32), q, h, blur)[:, 0]
def fix(bad, good, h=.004, name=''):
    """Refill bad texels from good ones beside them."""
    if bad.any(): c[bad] = near(good & ~bad, c, p[bad], h)
    log(f'{name}: {int(bad.sum())} texels')
def seen(view, polys, depth=.004):
    """Texels visible from a side, inside pixel outlines traced on a look.py picture. view = x,y,z,angle,metres,width,height (level camera)."""
    cx, cy, cz, ang, size, wd, h = view; a = np.radians(ang); nn = np.array([np.sin(a), -np.cos(a), 0]); rt = np.array([np.cos(a), np.sin(a), 0]); k = max(wd, h) / size; q = p - [cx, cy, cz]; u = q @ rt * k + wd / 2; v = h / 2 - q[:, 2] * k; d = q @ nn; out = np.zeros(n, bool); s = np.flatnonzero((u > 0) & (u < wd - 1) & (v > 0) & (v < h - 1) & (abs(d) < .25)); g = v[s].astype(int) // 3 * (wd // 3 + 1) + u[s].astype(int) // 3; far = np.full((h // 3 + 1) * (wd // 3 + 1), -9.); np.maximum.at(far, g, d[s]); vis = d[s] > far[g] - depth; Q = np.stack([u[s], v[s]], 1)
    for pol in polys: out[s[inside(Q, np.array(pol, float)) & vis]] = True
    return out
def majority(flag, where, r=13):
    """Like share(), but along the surface (in the texture): for thin things such as ear rims, where the hair behind would bleed in."""
    def box(v):
        a = np.zeros(R * R, np.float32); a[idx] = v; a = a.reshape(R, R)
        for j in (0, 1): k = np.cumsum(np.concatenate([np.zeros_like(a.take(range(r + 1), j)), a, np.zeros_like(a.take(range(r), j))], j), j, dtype=np.float64); a = (k.take(range(2 * r + 1, 2 * r + 1 + R), j) - k.take(range(0, R), j)).astype(np.float32)
        return a.ravel()[idx]
    return box(np.asarray(flag) & where) / np.maximum(box(where), 1)
def above(seed, area, y0=.01, tol=.0010, points=1300, stiff=2e-4):
    """How far each texel stands out in front of the bare skin (metres; nan outside area). seed = texels that look like skin; wrongly painted lock tips among them are found and dropped.
    A thin sheet is stretched over the seeds in cylinder coordinates about the head's axis x=0, y=y0. A lock lying on a cheek is a millimetre or more above it, whatever colour the AI gave it. Use it on one smooth area at a time (face above the jaw; not face and neck together)."""
    flatten = lambda i: np.stack([np.arctan2(x[i], -(y[i] - y0)) * .09, z[i]], 1).astype(np.float64); s = np.flatnonzero(seed); s = np.random.default_rng(2).choice(s, min(len(s), 12000), replace=False); A = flatten(s); rs = np.hypot(x[s], y[s] - y0).astype(np.float64); ok = np.ones(len(s), bool); U_ = lambda d2: .5 * d2 * np.log(d2 + 1e-12); sz = .05
    def sheet_(ids): # thin-plate spline with some stiffness
        k = np.random.default_rng(3).choice(ids, min(points, len(ids)), replace=False); q = A[k] / sz; m = len(k); M = np.zeros((m + 3, m + 3)); M[:m, :m] = U_(((q[:, None] - q[None]) ** 2).sum(2)) + np.eye(m) * stiff * m; T_ = np.c_[np.ones(m), q]; M[:m, m:] = T_; M[m:, :m] = T_.T; co = np.linalg.solve(M, np.r_[rs[k], 0, 0, 0]); return lambda Q: np.concatenate([U_(((v[:, None] / sz - q[None]) ** 2).sum(2)) @ co[:m] + np.c_[np.ones(len(v)), v / sz] @ co[m:] for v in np.array_split(Q, max(len(Q) // 4000, 1))])
    for t in (4, 2.5, 1.7, 1.2, 1): f = sheet_(np.flatnonzero(ok)); e = rs - f(A); ok = (e < t * tol) & (e > -4 * t * tol)
    i = np.flatnonzero(area); Q = flatten(i); lo, hi = Q.min(0), Q.max(0); g = .0015; nx, nz = (np.ceil((hi - lo) / g) + 2).astype(int); gx, gz = np.meshgrid(lo[0] + np.arange(nx) * g, lo[1] + np.arange(nz) * g, indexing='ij'); S_ = f(np.stack([gx.ravel(), gz.ravel()], 1)).reshape(nx, nz); q = (Q - lo) / g; j = np.floor(q).astype(int); t = q - j; v = S_[j[:, 0], j[:, 1]] * (1 - t[:, 0]) * (1 - t[:, 1]) + S_[j[:, 0] + 1, j[:, 1]] * t[:, 0] * (1 - t[:, 1]) + S_[j[:, 0], j[:, 1] + 1] * (1 - t[:, 0]) * t[:, 1] + S_[j[:, 0] + 1, j[:, 1] + 1] * t[:, 0] * t[:, 1]
    o = np.full(n, np.nan, np.float32); o[i] = np.hypot(x[i], y[i] - y0) - v; log(f'skin surface: {ok.mean() * 100:.0f}% of the seeds lie on it, spread {np.std(e[ok]) * 1000:.2f} mm'); return o
def of(*names):
    """Texels of a base made from dots, by material (skin hair cloth leather metal gem), group or part name."""
    if label is None: sys.exit('of(): this sculpt has no labels (only bases made by the dots stage have them); choose by colour and place instead')
    k = [i for i, q in enumerate(zip(LABELS['names'], LABELS['groups'], LABELS['kinds'])) if any(a in q or a == q[0].rstrip("'").split('.')[0] for a in names)]; return np.isin(label, k)
def clean(h=.004, cell=.008):
    """Labelled bases only: wherever a part shows the colour of a part beside it instead of its own, it gets its own back. Patterns a part really has stay."""
    col = [np.array([int(s[i:i + 2], 16) / 255 for i in (1, 3, 5)]) if s else None for s in LABELS['colors']]; ids = [i for i in np.unique(label) if i >= 0 and col[i] is not None]; g = ((p - p.min(0)) / cell).astype(int) + 1; dim = g.max(0) + 2; k = np.ravel_multi_index(g.T, dim); occ = {}
    for i in ids: o = np.zeros(dim, bool); o.ravel()[k[label == i]] = True; q = o.copy(); [q.__ior__(np.roll(o, s, a)) for a in range(3) for s in (1, -1)]; occ[i] = q.ravel()
    off = lambda v, m: np.linalg.norm(v - np.clip((v @ m) / (m @ m + 1e-6), .45, 1.9)[:, None] * m, axis=1); wrong = np.zeros(n, bool)
    for i in ids:
        t = np.flatnonzero(label == i); d0 = off(c[t], col[i]); s = d0 > .10; t, d0 = t[s], d0[s]
        if not len(t): continue
        for j in ids:
            if j == i or np.linalg.norm(col[i] - col[j]) < .12: continue
            m = occ[j][k[t]]
            if m.any(): wrong[t[m]] |= off(c[t[m]], col[j]) < .6 * d0[m]
    wrong &= ~face; tot = 0
    for i in ids:
        t = label == i; b = wrong & t
        if not b.any(): continue
        if b.sum() > 50: k_ = np.flatnonzero(t & ~face); b[k_] |= share(wrong, t, p[k_], .002) > .4
        good = t & ~b
        c[b] = near(good, c, p[b], h) if good.sum() > .1 * t.sum() else col[i]; tot += int(b.sum())
    log(f'cleaned: {tot} texels ({tot / n * 100:.1f}%) got the colour of their own part back')
def hsv(v=None): v = c if v is None else v; mx, mn = v.max(1), v.min(1); d = np.maximum(mx - mn, 1e-6); r, g, b = v.T; h = np.where(mx == r, (g - b) / d % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) / 6; return h, d / np.maximum(mx, 1e-3), mx
def tone(mask, good, h, keep=.15, blur=2):
    """Even a plain surface out (compression noise, scratches): keep = how much of the original stays."""
    c[mask] = near(good, c, p[mask], h, blur) * (1 - keep) + c[mask] * keep
def settle(classes, where, h=.0025, rounds=1, sharp=.5):
    """Give every texel in `where` the class most of its neighbourhood has. classes = {name: mask}. Returns the same dict, cleaned: single specks and ragged borders go."""
    names = list(classes); i = np.flatnonzero(where)
    for _ in range(rounds):
        V = np.stack([classes[k] for k in names], 1).astype(np.float32); a = near(where, V, p[i], h, 1) + V[i] * sharp * .5; best = a.argmax(1)
        for j, k in enumerate(names): m = classes[k].copy(); m[i] = best == j; classes[k] = m
    return classes
def crisp(classes, where, good=None, h=.0014, colour=.008, soft=3.2):
    """Redraw flat materials with clean borders: each class gets its own local average colour (from good texels only), mixed by its share of the neighbourhood."""
    names = list(classes); i = np.flatnonzero(where); V = np.stack([classes[k] for k in names], 1).astype(np.float32); a = near(where, V, p[i], h, 1); a = np.clip((a - .5) * soft + .5, 0, 1); a /= np.maximum(a.sum(1), 1e-6)[:, None]; o = np.zeros((len(i), 3), np.float32)
    for j, k in enumerate(names):
        g = classes[k] & where & (good[k] if good and k in good else True); m = a[:, j] > 0
        if g.any() and m.any(): o[m] += near(g, c, p[i][m], colour, 2) * a[m, j][:, None]
    c[i] = np.clip(o, 0, 1); log('crisp', {k: int((classes[k] & where).sum()) for k in names}); return a
def despeckle(classes, where, h=.0025, refill=.004):
    """Colour classes ({name: mask}) with their stray specks removed: a texel that disagrees with its surroundings, or fits no class, gets the class and the colour of its neighbours. Returns the cleaned classes."""
    old = {k: m & where for k, m in classes.items()}; new = settle({k: m.copy() for k, m in old.items()}, where, h); i = 0
    for k in new:
        bad = new[k] & where & ~old[k]
        if bad.any() and old[k].any(): c[bad] = near(old[k] & new[k], c, p[bad], refill); i += int(bad.sum())
    log('despeckled', i, 'texels of', int(where.sum())); return new
def relief(mask, groove=.34, ridge=.10, wide=.10, tint=(1., 1.2, .9), quiet=.0):
    """Pick out the sculpted seams, folds and piping: darker grooves, lighter ridges."""
    i = np.flatnonzero(mask); f0 = near(mask, cv[:, :2], p[i], .012, 2); f = (cv[i, 0] - f0[:, 0]) * 2; b = (cv[i, 1] - f0[:, 1]) * 2; f = np.sign(f) * np.clip(abs(f) - quiet, 0, 1); q = c[i]; q = q * (1 - np.array(tint) * groove * np.clip(-f, 0, 1)[:, None]) * (1 - np.array(tint) * wide * np.clip(-b, 0, 1)[:, None]); c[i] = np.clip(q + (np.minimum(q * 1.25 + .05, 1) - q) * np.clip(f * ridge * 10, 0, 1)[:, None], 0, 1)
def even_hair(mask, good, h=.012, dark=.11, light=.10, chroma=.03):
    """Hair keeps its painted strokes (brightness) but takes its colour from the neighbourhood."""
    m = near(good, c, p[mask], h, 2); q = c[mask]; mm, qm = m.mean(1)[:, None], q.mean(1)[:, None]; k = np.clip(qm - mm, -dark, light); c[mask] = np.clip(mm + k + (m - mm) * np.clip((mm + k) / np.maximum(mm, .02), .3, 1.6) * .97 + (q - qm) * chroma, 0, 1); log('hair evened out', int(mask.sum()))

def _selected(v, i):
    """Accept one direction, one per covered texel or one per selected texel."""
    q = np.asarray(v,np.float32)
    return q[i] if q.ndim==2 and len(q)==n else q


def _surface_normals(i):
    """Local frame of the baked place map. Discard UV jumps at chart borders."""
    grid = _get('place.npy')
    row,col = divmod(idx[i],R)
    dirs = []
    for dr,dc in ((0,1),(1,0)):
        a = grid[np.minimum(row+dr,R-1),np.minimum(col+dc,R-1)]-p[i]
        b = p[i]-grid[np.maximum(0,row-dr),np.maximum(0,col-dc)]
        for q in (a,b):
            q[~np.isfinite(q).all(1)|(_brush.dot(q,q)>.012**2)] = 0.
        dirs.append(_brush.unit(a+b))
    return _brush.unit(np.cross(*dirs))


def strokes(i,along=(0,0,1),wide=.026,long=.18,seed=0,mode='flow',normal=None):
    """Broad marks in rest space, continuous across texture seams.

    along accepts one vector or a vector per texel. For curved cloth, pass
    an array of centreline tangents. Width and length are in metres.
    """
    if np.asarray(i).dtype==bool:
        i = np.flatnonzero(i)
    N = _surface_normals(i) if normal is None else _selected(normal,i)
    d = _brush.tangent(_selected(along,i),np.broadcast_to(N,(len(i),3)))
    return _brush.strokes(p[i],d,wide,long,seed,mode)


_painted = False


def painterly(mask,along=(0,0,1),wide=.026,long=.18,folds=.36,stroke=.11,
              shade=None,light=None,steps=6,keep=.35,seed=0,*,strength=None,
              material='cloth',mode=None,normal=None,blush=None,quiet=None,lock=None):
    """Painterly pass for a garment, lock or skin. See references/style.md.

    shade and light are display RGB. lock=(u,v) supplies root-to-tip and
    cross-lock coordinates. Quiet masks, faces and metal remain unchanged.
    """
    global _painted
    _painted = True
    opts = _brush.config(getattr(cfg,'PAINTERLY',{}))
    strength = opts['strength'] if strength is None else strength
    if strength==0 or material=='quiet':
        return
    mask = np.asarray(mask,bool)&~face&(shine<.95)
    if quiet is not None:
        mask &= ~np.asarray(quiet,bool)
    if LABELS and label is not None:
        ignore = [j for j,(a,b,k) in enumerate(zip(LABELS['names'],LABELS['groups'],LABELS['kinds']))
                  if any(_brush.kind(str(name),opts['quiet'])=='quiet' for name in (a,b,k))]
        mask &= ~np.isin(label,ignore)
    i = np.flatnonzero(mask)
    if not len(i):
        return
    direction = _selected(along,i)
    if direction.ndim==2:
        direction = .6*direction+.4*near(mask,along,p[i],.012) if len(along)==n else direction
    m = near(mask,c,p[i],.02,2)
    f0 = near(mask,cv[:,:2],p[i],.012,2)
    fine,broad = (cv[i,:2]-f0).T
    turn = np.tanh(.55*fine+2.6*broad)-.6*np.clip(.75-ao[i],0.,1.)
    seam = np.clip(-fine*3.,0.,1.)
    lip = np.clip(fine*3.,0.,1.)
    amount = np.zeros(len(i),np.float32) if blush is None else np.broadcast_to(blush,(n,))[i]
    sheen = 0. if lock is None else _brush.lock_tone(*[np.asarray(x)[i] for x in lock])
    if shade is not None:
        shade = _brush.linear(np.array(shade,np.float32))
    if light is not None:
        light = _brush.linear(np.array(light,np.float32))
    mode = mode or opts['mode']
    # Balance the whole piece at once. Per-chunk corrections would show as
    # lines between UV islands hundreds of thousands of texels apart.
    shift = np.zeros(3,np.float64)
    for h in range(0,len(i),200000):
        r = slice(h,h+200000)
        q = i[r]
        d = direction[r] if direction.ndim==2 else direction
        N = None if normal is None else np.broadcast_to(_selected(normal,i),(len(i),3))[r]
        marks = strokes(q,d,wide,long,seed,mode,N)
        source = _brush.linear(c[q])
        new = _brush.pigment(source,_brush.linear(m[r]),turn[r],marks,
            material=material,seam=seam[r],lip=lip[r],blush=amount[r],
            lock=0. if lock is None else sheen[r],strength=strength,steps=steps,stroke=stroke,
            folds=folds,shade=shade,light=light,keep=.8+.2*keep,balance=False)
        shift += (source-new).sum(0,dtype=np.float64)
        c[q] = new
    shift = (shift/len(i)).astype(np.float32)
    for h in range(0,len(i),200000):
        q = i[h:h+200000]
        c[q] = _brush.srgb(c[q]+shift)
    log('painterly',material,mode,len(i),'texels')


# ---------------------------------------------------------------- drawing, in the pixels of look.py's face picture
def curve(pts, k=14, closed=False):
    P = np.array(pts, float); N = len(P); o = []
    for j in range(N if closed else N - 1):
        a, b, d, e = (P[(j + s) % N] if closed else P[min(max(j + s, 0), N - 1)] for s in (-1, 0, 1, 2)); s = np.linspace(0, 1, k, endpoint=False)[:, None]; o.append(.5 * (2 * b + (d - a) * s + (2 * a - 5 * b + 4 * d - e) * s ** 2 + (3 * b - a - 3 * d + e) * s ** 3))
    o = np.concatenate(o); return o if closed else np.vstack([o, P[-1]])
def path(*parts): return np.vstack([curve(k) if len(k) > 2 else np.array(k, float) for k in parts])
def dist(Q, L, closed=False):
    best = np.full(len(Q), 1e9, np.float32); at = np.zeros(len(Q), np.float32); B = np.roll(L, -1, 0) if closed else L[1:]; N = len(B)
    for j in range(N): d = B[j] - L[j]; s = np.clip((Q - L[j]) @ d / max(d @ d, 1e-9), 0, 1); e = np.hypot(*(Q - L[j] - s[:, None] * d).T); m = e < best; best[m] = e[m]; at[m] = (j + s[m]) / N
    return best, at
def inside(Q, L):
    r = np.zeros(len(Q), bool); j = len(L) - 1
    for k in range(len(L)): (xi, yi), (xj, yj) = L[k], L[j]; r ^= ((yi > Q[:, 1]) != (yj > Q[:, 1])) & (Q[:, 0] < (xj - xi) * (Q[:, 1] - yi) / (yj - yi + 1e-12) + xi); j = k
    return r
def shape(q, L, soft=.8, grow=0.):
    """1 inside a closed outline, with a smooth edge."""
    lo, hi = L.min(0) - 6 - grow - soft, L.max(0) + 6 + grow + soft; s = ((q > lo) & (q < hi)).all(1); o = np.zeros(len(q), np.float32)
    if s.any(): d = dist(q[s], L, True)[0]; d = np.where(inside(q[s], L), -d, d) - grow; o[s] = np.clip(.5 - d / (2 * soft), 0, 1)
    return o[:, None]
def lay(f, col, a): return f + (np.asarray(col, np.float32) - f) * a

LOOK = dict(ink=(.135, .045, .100), crease=(.70, .49, .43), white=(.965, .945, .960), white_shade=(.27, .34, .22), iris_top=(.52, .02, .30), iris_mid=(.93, .20, .55), iris_low=(1., .66, .84), pupil=(.30, .01, .15), ring=(.50, .02, .28), glint=1., glints=((-.34, .40, .24, .28), (.36, -.42, .12, .13)), low_lid=(.66, .30, .36),
            brow=(.505, .430, .485), lip_up=(.800, .315, .375), lip_low=(.855, .385, .440), lip_glow=(1., .74, .76), lip_line=(.36, .085, .135), line_width=2.3, soften=1., nose=None, extra_bad=None)
def draw_face(area=None, **style):
    """Take the smudged features off, even the skin, draw lashes, eyes, brows and lips anew over the traced outlines (EYES, BROWS, LIPS of character.py).
    area = texels that may be painted (default: the front of the face without hair). style = colours, see LOOK. EYES may list 'cover' outlines (hair lying over the eye) that stay untouched."""
    k_ = dict(LOOK); k_.update(getattr(cfg, 'LOOK', {})); k_.update(style); y0 = sp.z0 + .075; back = (cfg.FACE or {}).get('back', -.017 * H) - .025; i = np.flatnonzero((~hair & (y < back) & (z > sp.z0 - .055) & (z < y0) & (ax < .09)) if area is None else area); u, v = sp.u(x[i]), sp.v(z[i]); q = np.stack([u, v], 1).astype(np.float32); f = c[i].copy(); mid = np.mean([e['iris'][0] for e in cfg.EYES]); L_ = cfg.LIPS; eyev = np.mean([e['iris'][1] for e in cfg.EYES])
    erase = np.zeros((len(i), 1), np.float32); E_ = []
    for e in cfg.EYES: a = path(e['top'], e['out'], [e['out'][-1], e['bed'][-1]], e['bed'][::-1]); E_.append(dict(e, all=a, open=path(e['lid'], e['bed'], e['low']))); erase = np.maximum(erase, shape(q, a, 1, 9))
    for b in cfg.BROWS: erase = np.maximum(erase, shape(q, curve(b, closed=True), 1, 9))
    lips = path(L_['top'], L_['bottom']); line = curve(L_['line']); erase = np.maximum(erase, shape(q, lips, 1, 7)); erase = np.maximum(erase, (dist(q, line)[0] < 11)[:, None].astype(np.float32)); r, g, b = f.T; plain = (r > .80) & (r - b > .12) & (g > .54) & (r - g < .36); lid = (r > .66) & (r - b > .12) & (r - g > .06) & (r - g < .30) & (v < eyev - 32); nv = np.interp(.5, [0, 1], [eyev, np.mean(line[:, 1])]); nose = (abs(u - mid) < 70) & (v > nv - 40) & (v < line[:, 1].min() - 60); bad = (erase[:, 0] > .5) | ~(plain | lid) & (v < line[:, 1].mean() - 45) & ~nose
    if k_['extra_bad'] is not None: bad |= k_['extra_bad'](u, v)
    gi = np.zeros(n, bool); gi[i[~bad]] = True; f[bad] = near(gi, c, p[i], .0016, 2)[bad]; c[i] = f; al = np.zeros(n, bool); al[i] = True; sm = near(al, c, p[i], .0024, 2); f = f + (sm - f) * np.where(nose, .35, k_['soften'])[:, None]; log('old drawing lifted, skin evened')
    ball = np.zeros((len(i), 1), np.float32); mix = lambda A, B, t: np.asarray(A) + (np.asarray(B) - np.asarray(A)) * np.clip(t, 0, 1)[:, None]
    for e in E_:
        s_ = np.sign(e['iris'][0] - mid); cr = curve([(a + s_ * 2, b_ - 17 + 5 * abs(j - 4) * .5) for j, (a, b_) in enumerate(e['top'][1:9])]); d, at = dist(q, cr); f = lay(f, k_['crease'], (np.clip(1.6 - abs(d) / 1.5, 0, 1) * np.clip(np.sin(np.pi * at), 0, 1) ** .7 * .55)[:, None]); f = lay(f, k_['ink'], shape(q, e['all'])); op = shape(q, e['open']); ball = np.maximum(ball, op); d, _ = dist(q, curve(e['lid'])); wh = np.array(k_['white']) - np.array(k_['white_shade']) * np.clip(1 - d / 15, 0, 1)[:, None] ** 1.3; f = f + (wh - f) * op
        cx, cy, a, b_ = e['iris']; pu, pv = (u - cx) / a, (cy - v) / b_; rr = np.hypot(pu, pv); an = np.arctan2(pu, pv); px = 1.2 / a; disc = lambda dx, dy, rx, ry: np.clip(.5 - (np.hypot((pu - dx) / rx, (pv - dy) / ry) - 1) * min(rx, ry) / (2 * px), 0, 1)[:, None]
        ir = mix(k_['iris_mid'], k_['iris_top'], (pv + .15) / 1.0); ir = ir + (np.array(k_['iris_low']) - ir) * (np.clip((-pv - .10 - .3 * pu ** 2) / .62, 0, 1) * .85)[:, None]; ray = np.clip(np.cos(an * 26) * .5 + .5, 0, 1) * np.clip((rr - .42) / .1, 0, 1) * np.clip((.86 - rr) / .12, 0, 1); ir = ir * (1 - .16 * ray[:, None]); ir = lay(ir, k_['pupil'], disc(0, .02, .36, .44)); ir = lay(ir, k_['ring'], np.clip((rr - .84) / .08, 0, 1)[:, None]); ir = ir * (1 - .55 * np.clip((pv - .35) / .45, 0, 1))[:, None]; ir = lay(ir, [1, 1, 1], np.max([disc(*g_) for g_ in k_['glints']], 0) * k_['glint']); f = f + (ir - f) * (op[:, 0] * np.clip(.5 - (rr - 1) / (2 * px), 0, 1))[:, None]
        d, at = dist(q, curve(e['bed'])); f = lay(f, k_['low_lid'], (np.clip(1.5 - d / 1.1, 0, 1) * .8)[:, None])
    for b in cfg.BROWS: g_ = np.clip((abs(u - mid) - 70) / 45, 0, 1)[:, None]; f = f + (np.array(k_['brow']) * (1 - .18 * g_) - f) * shape(q, curve(b, closed=True), 1.3)
    lt = shape(q, lips, 1.5); lx = np.interp(u, line[:, 0], line[:, 1]); below = np.clip((v - lx) / 2 + .5, 0, 1)[:, None]; hu = max(lx.min() - lips[:, 1].min(), 20); hl = lips[:, 1].max() - line[:, 1].mean(); lc = np.mean([lips[:, 0].min(), lips[:, 0].max()]); lw = np.ptp(lips[:, 0]); dep = np.clip((v - lx) / hl, 0, 1)[:, None]; up_ = np.clip((lx - v) / hu, 0, 1)[:, None]
    lip = (np.array(k_['lip_up']) + up_ * [.05, .07, .06]) * (1 - below) + (np.array(k_['lip_low']) + dep * [.05, .08, .07]) * below; glow = np.exp(-(((u - lc) / (lw * .19)) ** 2 + ((v - line[:, 1].mean() - hl * .55) / (hl * .155)) ** 2) * 1.2)[:, None]; lip = lip + (np.array(k_['lip_glow']) - lip) * glow * .55; f = f + (lip - f) * lt; d, at = dist(q, line); wd = k_['line_width'] * np.clip(np.sin(np.pi * at), 0, 1) ** .55 + .15; f = lay(f, k_['lip_line'], np.clip(.5 + (wd - d) / 1.5, 0, 1)[:, None] * np.clip(np.minimum(at, 1 - at) / .03, .25, 1)[:, None])
    c[i] = np.clip(f, 0, 1); shine[i] = np.where(ball[:, 0] > 0, ball[:, 0], 0); skin[i] = True; log('face drawn')
def apply_direction():
    # Authored painterly passes take priority. Keep the automatic pass opt-in
    # for existing projects and do not load a second copy of the character.
    import direction
    from pathlib import Path
    defaults, info = direction.resolve(CHAR)
    if not info or 'painterly' not in defaults:
        return
    path = Path(CHAR)
    def read(name):
        return direction.read(path/name) if (path/name).is_file() else {}
    config = getattr(cfg,'PAINTERLY',{})
    # Older generated drafts contain these placeholder settings even
    # when the project did not request a manual override.
    if config==dict(strength=1.,quiet=[]):
        config = {}
    settings = direction.merge(defaults['painterly'],read('dots.json').get('PAINTERLY',{}),
                               read('recognition.json').get('painterly',{}),config)
    opts = _brush.config(settings)
    explicit = _painted
    if not explicit and opts['strength']:
        cfg.PAINTERLY = opts
        for material,mask in [('skin',skin),('hair',hair),('cloth',~(skin|hair))]:
            if np.any(mask):
                painterly(mask,wide=.001*opts['width_mm'],long=.001*opts['length_mm'],
                          material=material,folds=opts['folds']*(.15 if material=='skin' else .24),
                          stroke=.095*opts['stroke'],steps=opts['steps'],seed=opts['seed'],keep=.85)
    direction.save(Path(w('paint_direction.json')),dict(settings=opts,manual=explicit,
                   style_sha256=info['style_sha256']))
    log('Direction:',info['source'],'manual paint' if explicit else 'profile paint')


def finish(round_normals=()):
    """Write paint.png, normal.png, mask.png (r skin, g hair, b shine, a contact shadow) and what rig.py reads. round_normals = [(centre, radius)] for pearls and other balls."""
    skin[hair] = False
    apply_direction()
    m = np.stack([skin, hair, shine, ao], 1).astype(np.float32); nm = _get('normal.npy').astype(np.float32).reshape(-1, 3)[idx]
    for ce, r in round_normals: nm[np.linalg.norm(p - np.array(ce), axis=1) < r] = [.5, .5, 1]
    for v, k, name, size in ((c, 3, 'paint', None), (m, 4, 'mask', R // 2), (nm, 3, 'normal', None)):
        a = np.zeros((R * R, k), np.float32); a[idx] = v; a = dilate(a.reshape(R, R, k), hit, 20); save(a, w(name + '.png'), size)
        if name != 'normal': np.save(w('final_' + name + '.npy'), a.astype(np.float16))
    log('maps written')
