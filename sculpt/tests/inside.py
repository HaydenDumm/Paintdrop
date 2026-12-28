"""The measuring half of run_tests.py; runs inside Blender:   blender -b --factory-startup --python inside.py -- shapes | figure <folder> | order <work> | separate <work> <folder> | truth <work> <truth.npz> [<work of the body set>] | rigged <model.glb> <truth.npz> [sample-count]
Every result goes out as one line 'RESULT {name, ok, text}'. Lengths in canvas units (1/1000 of the height) for shapes, in millimetres against the truth."""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'skills', 'game-ready-character', 'scripts')); sys.dont_write_bytecode = True
def result(name, ok, text=''): print('RESULT ' + json.dumps(dict(name=name, ok=bool(ok), text=text)), flush=True)
def near(name, got, want, tol, unit=''): d = 1 if tol >= .1 else 3; result(name, abs(got - want) <= tol, f'{got:.{d}f}{unit}, expected {want:.{d}f} +- {tol:.{d}f}')

# ---------------------------------------------------------------- (a) single shapes with known volume and distance
def geometry(work):
    import copy
    import dotkit as dk
    import mold
    import kit
    import refit
    # A leaf reparented before path compression used to split this component.
    f = np.array([[8, 0, 6], [2, 7, 4], [3, 5, 1], [8, 7, 6], [4, 3, 9], [10, 11, 12]])
    expected = np.repeat([0, 10, 13], [10, 3, 1])
    result('pieces: connected triangles stay together in either order',
           all(np.array_equal(kit.pieces(t, 14), expected) for t in (f, f[::-1])))
    edges = {tuple(sorted((int(a), int(b)))) for face in f for a,b in zip(face, np.roll(face,1))}
    result('edges: sorted unique pairs and empty meshes',
           np.array_equal(kit.edges(f), sorted(edges)) and kit.edges(f[:0]).shape == (0, 2))
    t = np.array([0., 11, 20, 26, 50, 62, 80, 97, 100])
    fixed = np.isin(t, [0, 50, 100])
    ideal = 20 - .08*t
    noisy = ideal + np.array([0, 4, -3, 5, 0, -5, 3, -2, 0])
    fit = mold.fair(t, noisy, fixed, 1.)
    result('mold: irregularly spaced taper is exact', np.allclose(mold.fair(t,ideal,fixed,1.),ideal))
    result('mold: jitter drops and pins stay put', np.array_equal(fit[fixed], noisy[fixed])
           and np.linalg.norm(fit-ideal) < .6*np.linalg.norm(noisy-ideal))
    src = dict(name='arm', group='body', kind='tube', mold_pins=[4],
               dots=[[0., y, r, None] for y, r in zip(t.tolist(), noisy.tolist())])
    p = copy.deepcopy(src)
    changes = mold.refine(p, {}, src)
    result('mold: preserve omitted depths and artist pins', bool(changes)
           and all(row[3] is None and row[2] > 0 for row in p['dots'])
           and all(p['dots'][i] == src['dots'][i] for i in (0,4,8)))
    result('mold: skip locked controls, props and off mode',
           all(not mold.refine(dict(src, **extra), {}, src) for extra in
               [dict(snap=False),dict(fit=False),dict(group='metal'),dict(mold=False)]))
    q = np.array([[0.,0],[1,1],[2,-1],[9,1],[21,-10],[26,0],[25,3]])
    v = np.array([.3, .6, -.4, 2., -2., 1., 1.5])
    err = abs(dk.bump(q,v,*q.T)-v)
    result('depth: mixed support radii interpolate their own anchors', err.max() < .1, f'peak residual {err.max():.4f}')
    result('depth: coincident anchors remain finite', np.isfinite(dk.bump(q*0,v,*q.T)).all())
    x = np.array([[0.,0.,0.],[1,0,0],[1,1,0],[0,1,0]])
    faces = np.array([[0,1,2],[2,3,0]])
    targets = x[faces].mean(1)
    after = refit.refine(x, faces, targets+[0,0,.0005], targets, np.arange(2))
    result('refit: reduce surface error without reversing faces', 0 < after[:,2].mean() < .001
           and np.all(refit.faces(after,faces)[:,2] > .5))


def shapes():
    import dotkit as dk
    base = lambda **k: dict(dict(group='a', name='p'), **k)
    def make(*parts, h=1.):
        R = [dk.reach(p, parts) for p in parts if not p.get('cut')]; b = dk.Box(np.min([r[0] for r in R], 0), np.max([r[1] for r in R], 0), h); return dk.solid(range(len(parts)), parts, b)[0], b
    volume = lambda F, b: float(np.clip(.5 - F / b.h, 0, 1).sum() * b.h ** 3)
    def at(F, b, x, y, d): i = [int(round(v / b.h)) - l for v, l in zip((x, d, y), b.lo)]; return float(F[tuple(i)])
    def vol(name, want, *parts, tol=.03): F, b = make(*parts); near(name, volume(F, b), want, want * tol); return F, b
    round_ = base(kind='rings', rings=[[0, -20, 20, -20, 20, 2], [100, -20, 20, -20, 20, 2]], round=0)
    F, b = vol('rings: volume of a cylinder', math.pi * 400 * 100, round_); near('rings: distance outside', at(F, b, 28, 50, 0), 8, .4); near('rings: distance inside', at(F, b, 0, 50, -14), -6, .4)
    vol('rings: volume of an oval one', math.pi * 30 * 12 * 60, base(kind='rings', rings=[[0, -30, 30, -12, 12, 2], [60, -30, 30, -12, 12, 2]], round=0))
    F, b = make(base(kind='rings', rings=[[0, -20, 20, -10, 14, 2], [40, -20, 20, None, None, 2], [80, -20, 20, -20, 24, 2]])); s = np.flatnonzero(F[-b.lo[0], :, 40 - b.lo[2]] < 0) + b.lo[1]; near('rings: a null depth comes from the rows around it, front', s.min(), -15, 1.5); near('rings: a null depth, back', s.max(), 19, 1.5)
    q = base(kind='rings', rings=[[0, -20, 20, -20, 20, 2], [50, -20, 20, -20, 20, 2], [100, -20, 20, -20, 20, 2]], points=[[0, 50, -27]]); F, b = make(q); s = np.flatnonzero(F[-b.lo[0], :, 50 - b.lo[2]] < 0) + b.lo[1]; near('rings: the surface runs through a dot with a depth', s.min(), -27, 1.6)
    F, b = vol('tube: volume with its two domes', math.pi * 100 * 100 + 4 / 3 * math.pi * 1000, base(kind='tube', dots=[[0, 0, 10, 0], [0, 50, 10, 0], [0, 100, 10, 0]]), tol=.04); near('tube: distance', at(F, b, 14, 50, 0), 4, .4)
    F, b = make(base(kind='tube', view='side', dots=[[-30, 50, 8, 40], [30, 50, 8, 40]])); i = np.argwhere(F < 0) + b.lo; near('tube: side view, its x', i[:, 0].mean(), 40, .6); near('tube: side view, its length', np.ptp(i[:, 1]), 76, 2.5)
    sys.argv = sys.argv[:1] + ['--', HERE, os.path.join(HERE, 'tmp')]; import features; from types import SimpleNamespace as NS # an eye painted in one flat colour, as in a cel-shaded picture
    flat = NS(img=None, mask=np.ones((2, 2)), at=lambda a, x, y: np.tile(np.array([.8, .2, .5], np.float32), (len(x), 1)) if a is None else np.ones(len(x), np.float32)); ring = [[20, 80], [40, 80], [40, 100], [20, 100]]
    look = features.look_of(flat, dict(eyes=[dict(iris=[30, 90, 8, 8], lid=ring[:2], bed=ring[2:3], low=ring[3:])])); result('face: an iris of one flat colour has a colour', 'iris_mid' in look and np.isfinite(np.array(look['iris_mid'], float)).all(), str(look.get('iris_mid')))
    sq = [[-20, 0], [20, 0], [20, 40], [-20, 40]]; vol('plate: volume of a board', 40 * 40 * 8, base(kind='plate', dots=sq, thick=4, puff=0, smooth=False), tol=.05)
    lay = base(kind='layer', rows=[40, 60], thick=5, _on=[0], group='b'); F, b = make(round_, lay); near('layer: stands out by its thickness', at(F, b, 25, 50, 0), 0, .5); near('layer: only in its rows', at(F, b, 25, 25, 0), 5, .5)
    F, b = vol('ball: volume', 4 / 3 * math.pi * 20 * 30 * 12, base(kind='ball', at=[0, 0, 0], size=[20, 30, 12]), tol=.03); F, b = make(base(kind='ball', at=[0, 0, 0], size=[20, 30, 12], drop=.4)); i = np.argwhere(F < 0)[:, 2] + b.lo[2]; result('ball: drop makes it fuller below', i.mean() > 3, f'middle {i.mean():.1f} units lower')
    vol('cut: half of a cylinder is left', math.pi * 400 * 50, round_, base(kind='plate', cut=True, smooth=False, dots=[[-40, 50], [40, 50], [40, 140], [-40, 140]], **{'from': -60, 'to': 60}))
    hand = dk.hand(base(name='hand', kind='hand', wrist=[100, 400, 0], tip=[104, 490, 0], thumb=[98, 450, -26], width=36, curl=0)); [dk.raw_line(p) for p in hand]; F, b = make(*hand, h=.75); tips = [p['_pts'][-1] for p in hand if '_pts' in p]; gaps = [np.linalg.norm(a - c) for i, a in enumerate(tips) for c in tips[:i]]; result('hand: a palm and five fingers apart', len(hand) == 6 and len(tips) == 5 and min(gaps) > 4, f'{len(tips)} fingers, tips at least {min(gaps):.1f} units apart'); near('hand: middle finger ends at its dot', np.linalg.norm(tips[1] - [104, 0, 490]), 0, 6)

# ---------------------------------------------------------------- (b) a small figure whose inner layers are deliberately too large
OVER = 4 # units (7 mm) by which the inner layers stand out of what is worn over them: without the engine's care nearly all of the body would show
SHOWS = .0125 # share of the visible surface that may still be body: a quick build reaches .010 on the skull (pinholes in the hair laid over it) and .004 in the armpits
SKIN, HAIR, SHIRT, PANTS = '#e8b898', '#6a4a2c', '#3f78b8', '#3c3f55'
def figure(folder):
    """Two plain pictures, everything covered, and dots that put a skull bigger than the hair and arms and legs thicker than their cloth under it."""
    import bpy
    os.makedirs(folder, exist_ok=True); rgb = lambda h: [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    def picture(name, shapes, w=1000):
        y, x = np.mgrid[0:2080, 0:w] / 2.; x -= w / 4; y -= 20; a = np.ones((2080, w, 4), np.float32)
        for c, cx, cy, rx, ry, e, lean in shapes: u = (x - cx - (y - cy) * lean) / rx; v = (y - cy) / ry; m = np.abs(u) ** e + np.abs(v) ** e < 1; a[m, :3] = np.array(rgb(c)) * (1 - .25 * u[m] ** 2)[:, None]
        im = bpy.data.images.new(name, w, 2080, alpha=True); im.pixels.foreach_set(a[::-1].ravel()); im.filepath_raw = os.path.join(folder, name); im.file_format = 'PNG'; im.save()
    both = lambda c, cx, cy, rx, ry, e, lean=0: [(c, k * cx, cy, rx, ry, e, k * lean) for k in (1, -1)]
    picture('front.png', both(PANTS, 38, 735, 30, 265, 8) + both(SHIRT, 142, 327, 21, 140, 6, .46) + [(SHIRT, 0, 325, 78, 160, 6, 0), (HAIR, 0, 95, 62, 95, 3, 0)])
    picture('side.png', [(PANTS, 0, 735, 34, 265, 8, 0), (SHIRT, 0, 325, 46, 160, 6, 0), (HAIR, 0, 95, 66, 95, 3, 0)])
    B = OVER; P = [dict(name='skull', group='body', kind='rings', color=SKIN, cap=[30, 20], rings=[[4 - B, -48, 48, -52, 52], [30, -56 - B, 56 + B, -59 - B, 59 + B], [95, -62 - B, 62 + B, -66 - B, 66 + B], [160, -56 - B, 56 + B, -59 - B, 59 + B]]),
         dict(name='trunk', group='body', kind='rings', color=SKIN, rings=[[176, -60, 60, -36, 36], [215, -76 - B, 76 + B, -45 - B, 45 + B], [440, -78 - B, 78 + B, -46 - B, 46 + B], [478, -68, 68, -38, 38]]),
         dict(name='arm', group='body', kind='tube', mirror=True, color=SKIN, dots=[[92, 215, 17 + B, 0], [142, 327, 19 + B, 0], [196, 443, 17 + B, 0]]), dict(name='leg', group='body', kind='tube', mirror=True, color=SKIN, dots=[[38, 500, 28 + B, 0], [38, 735, 30 + B, 0, 34 + B], [38, 955, 28 + B, 0]]),
         dict(name='trousers', group='trousers', kind='rings', color=PANTS, mirror=True, rings=[[470, 8, 68, -33, 33, 3], [735, 8, 68, -34, 34, 3], [1000, 9, 67, -33, 33, 3]]), dict(name='shirt', group='shirt', kind='rings', color=SHIRT, rings=[[165, -66, 66, -39, 39, 3], [190, -74, 74, -44, 44, 3], [325, -78, 78, -46, 46, 3], [485, -72, 72, -42, 42, 3]]),
         dict(name='sleeve', group='shirt', kind='tube', mirror=True, color=SHIRT, dots=[[88, 205, 18, 0], [142, 327, 19, 0], [199, 450, 18, 0]]), dict(name='hair', group='hair', kind='rings', color=HAIR, cap=[24, 6], rings=[[1, -44, 44, -47, 47, 2.4], [30, -56, 56, -59, 59, 2.4], [95, -62, 62, -66, 66, 2.4], [160, -56, 56, -59, 59, 2.4], [189, -46, 46, -48, 48, 2.4]])]
    json.dump(dict(height=1.70, head=[0, 185], pictures=dict(front='front.png', side='side.png'), order=['body', 'trousers', 'shirt', 'hair'], inventory=['hair', 'shirt', 'trousers'], parts=P), open(os.path.join(folder, 'dots.json'), 'w'), indent=1)

# ---------------------------------------------------------------- models and what can be seen of them
def directions(): a = np.linspace(0, 2 * math.pi, 16, endpoint=False); return np.concatenate([np.c_[np.sin(a) * math.cos(e), np.cos(a) * math.cos(e), np.full(16, math.sin(e))] for e in (-.5, 0, .5)])
def tree_of(X, T): from mathutils.bvhtree import BVHTree; u, t = np.unique(T, return_inverse=True); return BVHTree.FromPolygons(X[u].tolist(), t.reshape(-1, 3).tolist())
def sample(X, T, n, seed=1):
    """Points spread evenly over triangles: places, normals, number of the triangle."""
    r = np.random.default_rng(seed); a, b, c = X[T[:, 0]], X[T[:, 1]], X[T[:, 2]]; N = np.cross(b - a, c - a); A = np.linalg.norm(N, axis=1); i = r.choice(len(T), n, p=A / A.sum()); u, v = r.random((2, n)); f = u + v > 1; u, v = np.where(f, 1 - u, u), np.where(f, 1 - v, v); return a[i] + (b[i] - a[i]) * u[:, None] + (c[i] - a[i]) * v[:, None], N[i] / (A[i, None] + 1e-20), i
def visible(P, N, tree):
    """Which points can be seen from somewhere round the figure."""
    D = directions(); out = np.zeros(len(P), bool)
    for k, (p, n) in enumerate(zip(P, N)): q = (p + n * .0008).tolist(); out[k] = any(tree.ray_cast(q, d.tolist())[0] is None for d in D[D @ n > .15])
    return out
def model(work):
    z = np.load(os.path.join(work, 'base.npz'), allow_pickle=True); return z['X'].astype(float), z['T'], z['grp'], [str(v) for v in z['names']]
def outward(X, T): # the sign of the volume tells which way the triangles face
    return T if np.einsum('ij,ij->i', X[T[:, 0]], np.cross(X[T[:, 1]], X[T[:, 2]])).sum() > 0 else T[:, ::-1]
def order(work):
    X, T, grp, names = model(work); T = outward(X, T); P, N, i = sample(X, T, 24000); see = visible(P, N, tree_of(X, T)); g = grp[i]; mm = 1.7
    y, x = 1000 - P[:, 2] * 1000 / mm, np.abs(P[:, 0]) * 1000 / mm; arm = (x - 142 - (y - 327) * .46 > -32) & (y > 190) & (y < 480) & (x > 84)
    for part, where in (('skull under the hair', y < 180), ('arms under the sleeves', arm), ('trunk under the shirt', (y > 195) & (y < 465) & ~arm), ('legs under the trousers', y > 500)):
        m = see & where; n = int(m.sum()); bad = int((m & (g == names.index('body'))).sum()) if 'body' in names else 0; result(f'order: a too large inner layer stays inside, {part}', n > 200 and bad <= SHOWS * n, f'{bad} of {n} visible points are body (limit {SHOWS * 100:.2f}%)')
    lo, hi = X.min(0), X.max(0); near('mirror: both sides reach equally far', (lo[0] + hi[0]) * 1000, 0, 3, ' mm'); near('build: 1.70 m tall', hi[2] - lo[2], 1.7, .02, ' m')

# ---------------------------------------------------------------- (c, d) against the truth
class Truth:
    def __init__(s, path): z = np.load(path, allow_pickle=True); s.P, s.part, s.names, s.seen = z['points'].astype(float), z['part'], [str(v) for v in z['names']], z['seen']
    def of(s, *names): return np.isin(s.part, [i for i, n in enumerate(s.names) if n in names])
def to_surface(P, tree): return np.array([tree.find_nearest(p)[3] for p in P.tolist()]) * 1000
def shift_of(Q, tree, start=(0, 0, 0)):
    """The canvas middle is not exactly the middle of the truth: a pure shift, found by itself. No turning, no scaling."""
    t = np.array(start, float)
    for _ in range(12): c = np.array([tree.find_nearest(p)[0] for p in (Q + t).tolist()]) - Q - t; c = c[np.linalg.norm(c, axis=1) < .03]; t += np.median(c, 0) if _ < 6 else c.mean(0)
    return t
def to_points(P, Q, spacing):
    """Distance to a surface known only by points: to the plane through the six nearest ones, or to their edge."""
    from mathutils.kdtree import KDTree
    k = KDTree(len(Q)); [k.insert(q, i) for i, q in enumerate(Q.tolist())]; k.balance(); near_ = [k.find_n(p, 6) for p in P.tolist()]; I = np.array([[h[1] for h in q] for q in near_]); d = np.array([q[0][2] for q in near_]); C = Q[I]; c = C.mean(1); n = np.linalg.svd(C - c[:, None], full_matrices=False)[2][:, 2]; return np.maximum(np.abs(((P - c) * n).sum(1)), d - 1.5 * spacing) * 1000
def compare(X, T, truth, n=9000):
    """Everything that can be seen of the dressed figure, both ways, in millimetres."""
    tree = tree_of(X, T); Q = truth.P[truth.seen]; t = shift_of(Q[::7], tree, (X.min(0) + X.max(0) - Q.min(0) - Q.max(0)) / 2); there = to_surface(Q + t, tree); P, N, i = sample(X, T, n); m = visible(P, N, tree); back = to_points(P[m], Q + t, .007); return there, back, t, i[m]
LIMIT = dict(there=2.8, back=3.5) # millimetres: what the demo reached when this was written, plus a quarter
def truth(work, path, dressed=None, tag='demo'):
    X, T, grp, names = model(work); T = outward(X, T); tr = Truth(path); there, back, t, i = compare(X, T, tr); s = tr.seen
    result(f'{tag}: truth -> model', there.mean() < LIMIT['there'], f'{there.mean():.2f} mm on average (limit {LIMIT["there"]}), 95% under {np.percentile(there, 95):.1f} mm; shifted by {np.round(t * 1000, 1).tolist()} mm'); result(f'{tag}: model -> truth', back.mean() < LIMIT['back'], f'{back.mean():.2f} mm on average (limit {LIMIT["back"]}), 95% under {np.percentile(back, 95):.1f} mm')
    print('by part, mm: ' + ', '.join(f'{n} {there[tr.part[s] == k].mean():.1f}' for k, n in enumerate(tr.names) if (tr.part[s] == k).sum() > 20))
    if dressed and dressed != '-':
        a = {}
        for w, how in ((work, 'without'), (dressed, 'with')):
            X, T, grp, names = model(w); T = T[grp == names.index('body')]; tree = tree_of(X, T); t_ = shift_of(tr.P[tr.seen][::7], tree_of(*model(w)[:2])); y = 1000 - tr.P[:, 2] / .0017
            for place, m in (('thigh', tr.of('body.tights') & (y > 500) & (y < 690)), ('waist', tr.of('body.shirt') & (y > 325) & (y < 400))): a[place, how] = to_surface(tr.P[m] + t_, tree).mean()
        for place in ('thigh', 'waist'): result(f'body set: hidden {place} against the truth', True, f'{a[place, "without"]:.2f} mm without, {a[place, "with"]:.2f} mm with the body pictures')
        result('body set: the hidden body comes nearer to the truth', a['thigh', 'with'] + a['waist', 'with'] < a['thigh', 'without'] + a['waist', 'without'], ', '.join(f'{p} {a[p, "without"] - a[p, "with"]:+.2f} mm' for p in ('thigh', 'waist')))
def rigged(path, truth_, n=9000):
    """The finished .glb, as a game loads it: it looks along -z there, so it is turned round to face the truth's way."""
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=path); V, F, o = [], [], 0
    for ob in bpy.data.objects:
        if ob.type != 'MESH' or ob.name not in ('Body', 'Face', 'Hair'): continue
        me = ob.data; me.calc_loop_triangles(); q = me.shape_keys.key_blocks['Basis'].data if me.shape_keys else me.vertices; X = np.empty(len(q) * 3); q.foreach_get('co', X); T = np.empty(len(me.loop_triangles) * 3, int); me.loop_triangles.foreach_get('vertices', T); M = np.array(ob.matrix_world); V.append(X.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]); F.append(T.reshape(-1, 3) + o); o += len(V[-1])
    X, T = np.concatenate(V) * (-1, -1, 1), np.concatenate(F); bones = sum(len(a.bones) for a in bpy.data.armatures); there, back, t, i = compare(X, outward(X, T), Truth(truth_), n=int(n)); result('rigged model: body, face and hair with a skeleton', len(V) == 3 and bones > 40 and len(T) < 130000, f'{len(T)} triangles, {bones} bones')
    result('rigged model: truth -> model', there.mean() < LIMIT['there'], f'{there.mean():.2f} mm on average (limit {LIMIT["there"]}), 95% under {np.percentile(there, 95):.1f} mm'); result('rigged model: model -> truth', back.mean() < LIMIT['back'], f'{back.mean():.2f} mm on average (limit {LIMIT["back"]}), 95% under {np.percentile(back, 95):.1f} mm')
def holes(tree, work, inside=5, mm=1.7):
    """Rays straight through the figure, wherever the front and the side picture show it at least so many units inside the outline: each must hit something."""
    z = np.load(os.path.join(work, 'canvas.npz')); found = []
    for v in ('front', 'side'):
        m, Q, x0, y0 = z[v + '_mask'], float(z[v + '_Q']), float(z[v + '_x0']), float(z[v + '_y0']); n = int(inside * Q); c = np.pad(m, 1).cumsum(0).cumsum(1).astype(int); full = np.zeros(m.shape, bool); k = 2 * n + 1; full[n:-n, n:-n] = (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k])[:m.shape[0] - 2 * n, :m.shape[1] - 2 * n] == k * k; step = max(int(2 * Q), 1)
        for j, i in np.argwhere(full[::step, ::step]) * step:
            a, h = (i / Q + x0) * mm / 1000, mm - (j / Q + y0) * mm / 1000
            if tree.ray_cast(*(((a, -2, h), (0, 1, 0)) if v == 'front' else ((-2, a, h), (1, 0, 0))))[0] is None: found.append(f'{v} {i / Q + x0:.0f},{j / Q + y0:.0f}')
    result('demo: no hole where the pictures show figure', not found, f'{len(found)} rays go through: ' + ', '.join(found[:6]) if found else 'every ray from the front and from the side hits')
def separate(work, folder):
    """Every thing of the inventory: there, seen from outside, and in a group of its own that no other listed thing shares."""
    want = json.load(open(os.path.join(folder, 'dots.json'), encoding='utf-8'))['inventory']; L = json.load(open(os.path.join(folder, 'base.labels.json'), encoding='utf-8')); z = np.load(os.path.join(work, 'base.npz'), allow_pickle=True); X, T, lab = z['X'].astype(float), z['T'], z['lab']; T = outward(X, T); tree = tree_of(X, T); full = [n.rstrip("'") for n in L['names']]
    whose = [max([q for q in want if n == q or n.startswith(q + ' ')], key=len, default='') for n in full]; holds = {q: {g for w, g in zip(whose, L['groups']) if w == q} for q in want}; bad = []
    for q in want:
        T_ = T[np.isin(lab, [i for i, w in enumerate(whose) if w == q])]; n = 0
        if len(T_) > 20: P, N, _ = sample(X, T_, 300); n = int(visible(P, N, tree).sum())
        both = [k for k in want if k != q and holds[k] & holds[q]]
        if n < 15 or both: bad.append(f'{q}: {len(T_)} triangles, {n} of 300 points visible' + (f', in one group with {", ".join(both)}' if both else ''))
    full_ = lambda *n: T[np.isin(lab, [i for i, k in enumerate(full) if k in n])]; stud = np.unique(full_('snap')); cloth = tree_of(X, full_('pocket', 'pocket flap', 'jacket')); d = [min(cloth.find_nearest(p)[3] for p in X[[i for i in stud if X[i, 0] * s > 0]].tolist()) * 1000 for s in (1, -1)]; result('demo: the studs touch the pockets', max(d) < .5, f'{d[0]:.2f} and {d[1]:.2f} mm between them (limit 0.5)')
    holes(tree, work); result(f'demo: all {len(want)} things of the inventory are there and separate', not bad, '; '.join(bad) or ', '.join(want))

if __name__ == '__main__':
    a = sys.argv[sys.argv.index('--') + 1:]; {'geometry': geometry, 'shapes': shapes, 'figure': figure, 'order': order, 'truth': truth, 'separate': separate, 'rigged': rigged}[a[0]](*a[1:])
