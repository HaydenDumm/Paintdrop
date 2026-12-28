import mathutils
"""Stage: lips cut, joints, weights, jiggle, swinging strands, expressions, mouth, props, and the files the game loads.
Reads character.py; the sculpt's own shape is never changed. Output: <NAME>.glb/.json/_paint.png/_normal.png/_mask.png in OUT, <NAME>.blend beside the sources."""
import bmesh, heapq, json
import delivery
from mathutils import Matrix
from kit import *
c = settings(); sp = Space(c); OUT = os.environ.get('SCULPT_OUT') or os.path.normpath(os.path.join(c.art, getattr(c, 'OUT', '../assets/characters'))); BLEND = os.environ.get('SCULPT_BLEND') or c.art; NAME = c.NAME; fx, fz = sp.x, sp.z
game = lambda p: [round(float(-p[0]), 5), round(float(p[2]), 5), round(float(p[1]), 5)] # y up, facing -z
bpy.ops.wm.open_mainfile(filepath=w('low.blend')); sc = bpy.context.scene; o = bpy.data.objects['low']; me = o.data; o.vertex_groups.clear(); back = (c.FACE or {}).get('back', -.03)
if not (c.EYES and c.LIPS): raise SystemExit('The face has no outlines yet: EYES, BROWS and LIPS in character.py come before the rig (stage "face").')
# ------------------------------------------------------------------ cut the lips apart
LU, LV = np.array(c.LIPS['line'], float).T; lx, lz = fx(LU), fz(LV); CX = (lx[0] + lx[-1]) / 2; MX = (lx[-1] - lx[0]) / 2 * .885; zc = lambda q: np.interp(q, lx, lz); near_mouth = lambda v: abs(v.x - CX) < MX + .002 and v.y < back - .04 and abs(v.z - zc(v.x)) < .006
bm = bmesh.new(); bm.from_mesh(me); fs = [f for f in bm.faces if near_mouth(f.calc_center_median())]; vs = {v for f in fs for v in f.verts}; es = {e for f in fs for e in f.edges}
for v in vs: v.co.z -= zc(v.co.x)
g = bmesh.ops.bisect_plane(bm, geom=list(vs) + list(es) + fs, dist=.00012, plane_co=(0, 0, 0), plane_no=(0, 0, 1)); cut = [e for e in g['geom_cut'] if isinstance(e, bmesh.types.BMEdge)]; new = [v for v in g['geom_cut'] if isinstance(v, bmesh.types.BMVert)]; vs |= set(new)
for v in new: v.co.z = 0
seam = {e for v in vs if abs(v.co.z) < 2e-5 for e in v.link_edges if all(q in vs and abs(q.co.z) < 2e-5 for q in e.verts)}
for v in vs: v.co.z += zc(v.co.x)
bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3]); cut = [e for e in seam | set(cut) if e.is_valid and max(abs(v.co.x - CX) for v in e.verts) < MX]; old_open = {v for e in bm.edges if len(e.link_faces) < 2 for v in e.verts}; bmesh.ops.split_edges(bm, edges=cut); bm.normal_update(); bm.verts.index_update(); n = len(bm.verts); low_lip, on_cut = np.zeros((2, n), bool)
for v in bm.verts:
    if v.is_boundary and v not in old_open and abs(v.co.x - CX) < MX + .003 and abs(v.co.z - zc(v.co.x)) < .002: on_cut[v.index] = True; low_lip[v.index] = sum(q.co.z - zc(q.co.x) for f in v.link_faces for q in f.verts if not q.is_boundary) < 0
bm.to_mesh(me); bm.free(); me.update(); n = len(me.vertices); log('lips cut:', len(cut), 'edges,', int(on_cut.sum()), 'rim vertices')
P = np.empty(n * 3, np.float32); me.vertices.foreach_get('co', P); P = P.reshape(-1, 3).astype(float); T = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', T); F = T.reshape(-1, 3); U = np.empty(len(T) * 2, np.float32); me.uv_layers['UVMap'].data.foreach_get('uv', U); U = U.reshape(-1, 2); x, y, z = P.T; ax = abs(x); H_ = z.max(); prt = np.empty(len(F), np.int32); me.attributes['part'].data.foreach_get('value', prt); vpart = np.zeros(n, int); vpart[F.ravel()] = np.repeat(prt, 3)
N = normals(P, F); fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); N = np.stack([sum(np.bincount(F[:, k], fn[:, j], n) for k in range(3)) for j in range(3)], 1); _, same = np.unique(np.round(P * 1e6).astype(np.int64), axis=0, return_inverse=True); same = same.ravel(); N = np.stack([np.bincount(same, N[:, k]) for k in range(3)], 1)[same]; N /= np.linalg.norm(N, axis=1)[:, None] + 1e-20 # both lips keep one shared normal along the cut
for k in c.DANGLERS:
    if k.get('ball'): d = P - np.array(k['end']); r = np.linalg.norm(d, axis=1); on = r < k['ball']; N[on] = d[on] / r[on][:, None] # small balls shaded as true balls
MK, PT = np.load(w('final_mask.npy'), mmap_mode='r'), np.load(w('final_paint.npy'), mmap_mode='r'); R = MK.shape[0]; q = (U * R).astype(int).clip(0, R - 1); cnt = np.maximum(np.bincount(T, minlength=n), 1); per = lambda M: (lambda v: np.stack([np.bincount(T, v[:, k], n) for k in range(v.shape[1])], 1) / cnt[:, None])(np.asarray(M[q[:, 1], q[:, 0]]).astype(float)); vm, vc = per(MK), per(PT)
# ------------------------------------------------------------------ joints, inside the sculpt
J = {k: np.array(v, float) for k, v in c.JOINTS.items()}; M_ = np.array([-1, 1, 1]); J.update({k[:-1] + 'R': v * M_ for k, v in list(J.items()) if k.endswith('L') and k[:-1] + 'R' not in J}); FG = np.array(c.HAND, float) if c.HAND is not None else np.load(w('fingers.npy')); NZ, HZ = J['neck'][2], J['head'][2]
hair = (vm[:, 1] > .5) & (z > (c.HAIR_LOW if c.HAIR_LOW is not None else NZ + .014)); skin = vm[:, 0] > .5; E = edges(F); palm = {}
for s in 'LR':
    f = FG if s == 'L' else np.array(c.HAND_R, float) if c.HAND_R is not None else FG * M_
    for a in range(5):
        for b in range(4): J[f'f{s}{a}_{b}'] = f[a, b]
    d = f[1:, 0].mean(0) - J['hand' + s]; d /= np.linalg.norm(d); acr = f[4, 0] - f[1, 0]; acr -= d * (acr @ d); acr /= np.linalg.norm(acr); a_ = acr if s == 'L' else -acr; palm[s] = dict(dir=d, curl=a_, normal=np.cross(a_, d)) # normal: where the palm looks
print('palm', {k: v.round(2).tolist() for k, v in palm['L'].items()}); gd, gn = getattr(c, 'GRIP', (.080, .030)); J['weapon'], J['offhand'] = (J['hand' + s] + palm[s]['dir'] * gd + palm[s]['normal'] * gn for s in 'RL')
par = dict(hips='', spine='hips', chest='spine', neck='chest', head='neck', weapon='handR', offhand='handL')
for s in 'LR': par.update({'uarm' + s: 'chest', 'farm' + s: 'uarm' + s, 'hand' + s: 'farm' + s, 'thigh' + s: 'hips', 'shin' + s: 'thigh' + s, 'foot' + s: 'shin' + s})
table = [(k, par[k], J[k]) for k in ['hips', 'spine', 'chest', 'neck', 'head', 'uarmL', 'farmL', 'handL', 'uarmR', 'farmR', 'handR', 'thighL', 'shinL', 'footL', 'thighR', 'shinR', 'footR', 'weapon', 'offhand']]
for s in 'LR':
    for a in range(5):
        for b in range(3): table.append((f'f{s}{a}_{b}', f'f{s}{a}_{b - 1}' if b else 'hand' + s, J[f'f{s}{a}_{b}']))
for k, p_, off in c.EXTRA_BONES: J[k] = J[p_] + np.array(off, float); table.append((k, p_, J[k]))
halves = [] # a joint bends in two steps: the half bone carries the middle, so elbows and hips keep their volume
for s in 'LR':
    for a, b in (('chest', 'uarm' + s), ('uarm' + s, 'farm' + s), ('farm' + s, 'hand' + s), ('hips', 'thigh' + s), ('thigh' + s, 'shin' + s), ('shin' + s, 'foot' + s)): halves.append(dict(name='h_' + b, a=a, b=b, t=.5)); table.append(('h_' + b, a, J[b]))
jig = []
for s, k in (('L', 1), ('R', -1)):
    for j in c.JIGGLES: m_ = np.array([k, 1, 1]); pa = j['parent']; pa = pa + s if pa + s in {t[0] for t in table} else pa; jig.append(dict(j, side=k, kind=j['name'], name=j['name'] + s, parent=pa, root=np.array(j['root']) * m_, mass=np.array(j['mass']) * m_, at=np.array(j.get('at', j['mass'])) * m_)); table.append((j['name'] + s, pa, jig[-1]['root']))
# ------------------------------------------------------------------ weights: heat from the main bones, then rules
names = [t[0] for t in table]; ends = {'hips': J['spine'], 'spine': J['chest'], 'chest': J['neck'], 'neck': J['head'], 'head': np.array([0, .02, J['crown'][2] if 'crown' in J else H_ - .04])}
for s in 'LR':
    ends.update({'uarm' + s: J['farm' + s], 'farm' + s: J['hand' + s], 'hand' + s: J['hand' + s] * .15 + J[f'f{s}2_0'] * .85, 'thigh' + s: J['shin' + s], 'shin' + s: J['foot' + s], 'foot' + s: J.get('toe' + s, J['foot' + s] + [0, -.13, -.075])})
    for a in range(5):
        for b in range(3): ends[f'f{s}{a}_{b}'] = J[f'f{s}{a}_{b + 1}']
ad = bpy.data.armatures.new('heat'); arm = bpy.data.objects.new('heat', ad); sc.collection.objects.link(arm); bpy.ops.object.select_all(action='DESELECT'); bpy.context.view_layer.objects.active = arm; arm.select_set(True); bpy.ops.object.mode_set(mode='EDIT')
for k, e in ends.items(): b = ad.edit_bones.new(k); b.head = J[k]; b.tail = e
bpy.ops.object.mode_set(mode='OBJECT'); o.select_set(True); r = bpy.ops.object.parent_set(type='ARMATURE_AUTO'); W = np.zeros((n, len(names))); gi = {g.index: names.index(g.name) for g in o.vertex_groups}
for v in me.vertices:
    for g in v.groups: W[v.index, gi[g.group]] = g.weight
if W.sum(1).max() < 1e-4: # the heat solver gives up on layered or open meshes: solve it on a closed skin around everything and read the weights off that
    print('heat failed on the mesh itself: using a closed skin around it'); q = o.copy(); q.data = me.copy(); sc.collection.objects.link(q); q.vertex_groups.clear(); q.modifiers.clear(); q.parent = None; m_ = q.modifiers.new('skin', 'REMESH'); m_.mode = 'VOXEL'; m_.voxel_size = H_ / 260; dg = bpy.context.evaluated_depsgraph_get(); sm = bpy.data.meshes.new_from_object(q.evaluated_get(dg)); bpy.data.objects.remove(q); bm = bmesh.new(); bm.from_mesh(sm); bmesh.ops.triangulate(bm, faces=bm.faces[:]); seen_ = set(); big = [] # inner walls and crumbs disturb the solver: only the largest pieces stay
    for v in bm.verts:
        if v in seen_: continue
        st, pc = [v], []; seen_.add(v)
        while st:
            a = st.pop(); pc.append(a)
            for e_ in a.link_edges:
                b_ = e_.other_vert(a)
                if b_ not in seen_: seen_.add(b_); st.append(b_)
        big.append(pc)
    big.sort(key=len); [bmesh.ops.delete(bm, geom=pc, context='VERTS') for pc in big[:-1] if len(pc) < .02 * len(big[-1])]; bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=.0002); bm.to_mesh(sm); bm.free(); q = bpy.data.objects.new('skin', sm); sc.collection.objects.link(q); bpy.ops.object.select_all(action='DESELECT'); q.select_set(True); arm.select_set(True); bpy.context.view_layer.objects.active = arm; bpy.ops.object.parent_set(type='ARMATURE_AUTO'); WQ = np.zeros((len(sm.vertices), len(names))); gi = {g.index: names.index(g.name) for g in q.vertex_groups}; PQ = np.array([v.co for v in sm.vertices]); FQ = np.array([p.vertices[:] for p in sm.polygons])
    for v in sm.vertices:
        for g in v.groups: WQ[v.index, gi[g.group]] = g.weight
    from mathutils.bvhtree import BVHTree
    have_ = WQ.sum(1) > 1e-4; print('closed skin:', len(PQ), 'vertices,', int((~have_).sum()), 'without weight'); good_ = have_[FQ].all(1); FQ = FQ[good_]
    if not len(FQ): sys.exit('Blender found no automatic weights for this figure. Look at joints_body.png: every joint has to lie inside the body.')
    tr = BVHTree.FromPolygons(PQ.tolist(), FQ.tolist())
    for i in range(n): a, _, k, _ = tr.find_nearest(Vector(P[i])); t_ = FQ[k]; d_ = 1 / (np.linalg.norm(PQ[t_] - np.array(a), axis=1) + 1e-6); W[i] = (WQ[t_] * (d_ / d_.sum())[:, None]).sum(0)
    bpy.data.objects.remove(q); o.select_set(True); bpy.context.view_layer.objects.active = arm
I = {k: i for i, k in enumerate(names)}; none = W.sum(1) < 1e-4; log('heat', r, 'vertices without weight', int(none.sum())); deg = np.maximum(np.bincount(E.ravel(), minlength=n), 1)
def spread(X, src, it=300): # fill gaps from the neighbours; loose pieces take the nearest weighted vertex
    X = X.copy(); have = src.copy()
    for _ in range(it):
        if have.all(): break
        a = np.zeros_like(X); k_ = np.zeros(n)
        for i, j in ((0, 1), (1, 0)): k = have[E[:, j]]; np.add.at(a, E[k, i], X[E[k, j]]); np.add.at(k_, E[k, i], 1)
        nw = ~have & (k_ > 0)
        if not nw.any(): break
        X[nw] = a[nw] / k_[nw][:, None]; have |= nw
    if not have.all():
        from mathutils.kdtree import KDTree
        ids = np.flatnonzero(src); kd = KDTree(len(ids)); [kd.insert(P[i], int(i)) for i in ids]; kd.balance()
        for i in np.flatnonzero(~have): X[i] = X[kd.find(P[i])[1]]
        print('loose vertices weighted from the nearest surface', int((~have).sum()))
    return X
if none.any(): W = spread(W, ~none)
def smooth(X, it, mask=None, k=.5):
    for _ in range(it): a = np.stack([np.bincount(E[:, 0], X[E[:, 1], j], n) + np.bincount(E[:, 1], X[E[:, 0], j], n) for j in range(X.shape[1])], 1) / deg[:, None]; X = X + (a - X) * (k if mask is None else (k * mask)[:, None])
    return X
norm = lambda W: W / np.maximum(W.sum(1), 1e-9)[:, None]
def together(src, dst, amount, sig):
    """Layers that lie on each other must move together: weights averaged over space instead of along the surface."""
    a = np.flatnonzero(src); b = np.flatnonzero(dst & (amount > 0)); new = np.zeros((len(b), W.shape[1])); cell = sig * 5
    if not len(a) or not len(b): print('together: nothing there'); return
    ka, kb = (P[a] / cell).astype(int), (P[b] / cell).astype(int); G_ = {}
    for i, k in enumerate(map(tuple, ka)): G_.setdefault(k, []).append(i)
    B_ = {}
    for i, k in enumerate(map(tuple, kb)): B_.setdefault(k, []).append(i)
    for k, ids in B_.items():
        near_ = [i for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) for i in G_.get((k[0] + dx, k[1] + dy, k[2] + dz), ())]
        if not near_: new[ids] = W[b[ids]]; continue
        S_ = W[a[near_]]; Pa = P[a[near_]]
        for j in range(0, len(ids), 1000): sub = ids[j:j + 1000]; g = np.exp(-((P[b[sub]][:, None] - Pa[None]) ** 2).sum(2) / (2 * sig * sig)); t = g.sum(1); q_ = g @ S_ / np.maximum(t, 1e-12)[:, None]; new[sub] = np.where(t[:, None] > 1e-9, q_, W[b[sub]])
    f = amount[b][:, None]; W[b] = W[b] * (1 - f) + new * f; print('together', len(a), len(b))
CF = dict(until=.93, rad=.031, soft=1.09, above=None); CF.update(c.CUFF); arms = {}
for s, k in (('L', 1), ('R', -1)): # nothing crosses to the other side; sleeve and cuff stay with the forearm
    m = [I[b] for b in ends if b.endswith(s) or b.startswith('f' + s)]; W[:, m] *= ss(-.012, .012, x * k)[:, None]; W[np.ix_(x * k < -.002, [I[b + s] for b in ('thigh', 'shin', 'foot')])] = 0
    fa, ha = J['farm' + s], J['hand' + s]; L_ = np.linalg.norm(ha - fa); d = (ha - fa) / L_; t = (P - fa) @ d / L_; rad = np.linalg.norm(P - fa - ((P - fa) @ d)[:, None] * d, axis=1); arms[s] = t, rad; hd = [I['hand' + s]] + [I[f'f{s}{a}_{b}'] for a in range(5) for b in range(3)]; near_ = (x * k > .09 * H_) & (rad < .10 * H_); cu = near_ & ((t < CF['until']) | (rad > CF['rad']) & (t < CF['soft']) & (z > (CF['above'] if CF['above'] is not None else ha[2] - .010))); W[np.ix_(cu, [I['farm' + s]])] += W[np.ix_(cu, hd)].sum(1)[:, None]; W[np.ix_(cu, hd)] = 0
W = norm(W); body = z < NZ - .018; W = np.where(body[:, None], smooth(W, 6, (body & ((ax < .12 * H_) | (z > J['handL'][2] + .065))).astype(float)), W)
NK = dict(radius=.058, collar=.12, turn=.15); NK.update(c.NECK); tz = z - NK['turn'] * y; Hd = ss(HZ - .045, HZ - .017, tz); Nk = ss(NZ - .010, NZ + .030, tz) * (1 - Hd); up = (z > NZ - .058) & (ax < .13); ns = up & skin & ~hair & ((z < NZ - .023) | (z > NZ + .057) | (y < -.05) & (z > NZ + .022) | (np.hypot(x, (y - J['neck'][1] + .004) / 1.2) < NK['radius'])); cloak = up & skin & ~hair & ~ns; skin = skin & ~cloak; W[ns] = 0; W[ns, I['head']] = Hd[ns]; W[ns, I['neck']] = Nk[ns]; W[ns, I['chest']] = 1 - Hd[ns] - Nk[ns]
collar = (z > NZ - .058) & ~skin & ~hair & (z < NZ + .057); lift = W[:, I['neck']] + W[:, I['head']]; W[collar, I['chest']] += lift[collar] * (1 - NK['collar']); W[collar, I['neck']] = lift[collar] * NK['collar']; W[collar, I['head']] = 0
allhead = hair | (z > NZ + .087)
for k in c.DANGLERS: allhead |= k['select'](x, y, z, vm) if k.get('parent', 'head') == 'head' else False
W[allhead] = 0; W[allhead, I['head']] = 1
if c.STIFF_SHOES: # hard shoes: one bend at the ankle and none in the sole
    SH_ = dict(top=J['footL'][2] + .205, hi=J['footL'][2] + .060, lo=J['footL'][2] - .030); SH_.update(c.STIFF_SHOES if isinstance(c.STIFF_SHOES, dict) else {})
    def shoes():
        for s, k in (('L', 1), ('R', -1)): bt = (z < SH_['top']) & (x * k > 0); f_ = ss(SH_['hi'], SH_['lo'], z[bt]); W[bt] = 0; W[bt, I['foot' + s]] = f_; W[bt, I['shin' + s]] = 1 - f_
    shoes()
def fill(mask, zone, need=.5, rounds=12):
    """Close a colour-picked selection over the mesh: a vertex in `zone` joins once that share of its neighbours is in. Painted shadows leave holes, and a vertex left behind on another bone becomes a black spike when the part moves."""
    m = mask.copy(); deg = np.maximum(np.bincount(E.ravel(), minlength=len(m)), 1)
    for _ in range(rounds):
        k = (np.bincount(E[:, 0], m[E[:, 1]], len(m)) + np.bincount(E[:, 1], m[E[:, 0]], len(m))) / deg; new = zone & ~m & (k >= need)
        if not new.any(): break
        m |= new
    return m
def hold(mask, zone, close=.008, far=.035):
    """What lies beside a piece moves like the piece, fading out with the distance. AI sculpts weld a scarf or belt to the cloth below it; without this the weld stretches into dark drips."""
    from mathutils.kdtree import KDTree
    a, b = np.flatnonzero(mask), np.flatnonzero(zone & ~mask); kd = KDTree(len(a)); [kd.insert(P[i], int(i)) for i in a]; kd.balance(); r_ = [kd.find(P[i])[1:] for i in b]; f = (1 - ss(close, far, np.array([k[1] for k in r_])))[:, None]; W[b] = W[b] * (1 - f) + W[[k[0] for k in r_]] * f; print('held to the piece', len(b))
dead, gone, cuts = np.zeros(len(F), bool), np.zeros(len(F), bool), []
def cut(mask, zone, keep=False):
    """Cut a hanging piece loose where the sculpt welded it to the body. Faces with corners on both sides go: right where the two sides have very different colours. keep=True leaves them whole on the side that has two of the corners (the third is doubled when the meshes are built): no holes, right where the colours are alike."""
    k = mask[F].sum(1); m = (k > 0) & (k < 3) & zone[F].all(1) & ~dead; dead[m] = True; i = np.flatnonzero(m); gone[i] = not keep; i = i if keep else i[:0]; cuts.append((i, mask[F[i]] == (k[i] < 2)[:, None])); print('weld cut', int(m.sum()), 'faces')
if getattr(c,'ANATOMICAL_BENDS',True):
    from limbs import bend_weights
    bend_weights(P,J,W,I)
class Rig: pass
ctx = Rig(); ctx.__dict__.update(P=P, x=x, y=y, z=z, ax=ax, W=W, I=I, J=J, hair=hair, skin=skin, allhead=allhead, vm=vm, vc=vc, part=vpart, arms=arms, together=together, fill=fill, hold=hold, cut=cut, smooth=smooth, F=F, E=E)
if c.weights: c.weights(ctx); print('own weight rules applied')
W[:] = norm(W)
for h in halves: a, b, i = I[h['a']], I[h['b']], I[h['name']]; s_ = W[:, a] + W[:, b]; r_ = np.where(s_ > 1e-6, W[:, b] / np.maximum(s_, 1e-6), 0); W[:, i] += s_ * (1 - abs(2 * r_ - 1)); W[:, a] = s_ * np.clip(1 - 2 * r_, 0, 1); W[:, b] = s_ * np.clip(2 * r_ - 1, 0, 1)
armw = sum(W[:, I[b + s]] for s in 'LR' for b in ('uarm', 'farm', 'h_farm')) + .5 * (W[:, I['h_uarmL']] + W[:, I['h_uarmR']]); add_ = {}
for j in jig: # an egg-shaped area around the soft part, fading to nothing at its rim
    k = j['side']; e = np.linalg.norm((P - j['at']) / j['size'], axis=1); q = j.get('peak', .85) * (1 - ss(.30, 1., e)) * ss(*j['ramp'], y) * (1 - np.clip(armw * 1.5, 0, 1)) * (z < j.get('top', 9)) * (ss(-.004, .022, x * k) if j.get('apart') else 1) * ~hair
    if j.get('where'): q = q * j['where'](x, y, z)
    add_[j['name']] = q
for a in {j['kind'] for j in jig}: t = add_[a + 'L'] + add_[a + 'R']; f_ = np.where(t > .92, .92 / np.maximum(t, 1e-6), 1); add_[a + 'L'] = add_[a + 'L'] * f_; add_[a + 'R'] = add_[a + 'R'] * f_
if jig: W *= (1 - np.minimum(sum(add_.values()), 1))[:, None]
for k, q in add_.items(): W[:, I[k]] += q
log('jiggle vertices', {k: int((q > .02).sum()) for k, q in add_.items()}, 'peak', {k: round(float(q.max()), 2) for k, q in add_.items()})
# ------------------------------------------------------------------ strands (locks, scarf tails, ribbons) and danglers (earrings, charms)
chains = []; inkw = np.ones(n)
def grow(on):
    adj = [[] for _ in range(n)]; EH = E[on[E].all(1)]; Ln = np.linalg.norm(P[EH[:, 0]] - P[EH[:, 1]], axis=1)
    for (a, b), l in zip(EH.tolist(), Ln.tolist()): adj[a].append((b, l)); adj[b].append((a, l))
    return adj
def geo(adj, src, lim):
    d = np.full(n, np.inf); d[src] = 0; Q = [(0., src)]
    while Q:
        l0, i = heapq.heappop(Q)
        if l0 > d[i] or l0 > lim: continue
        for j, l in adj[i]:
            if l0 + l < d[j]: d[j] = l0 + l; heapq.heappush(Q, (l0 + l, j))
    return d
hair_adj = grow(hair)
def new_bones(rows):
    global W; W = np.hstack([W, np.zeros((n, len(rows)))]); table.extend(rows); names.extend(k[0] for k in rows); I.update({k: i for i, k in enumerate(names)})
for st in c.STRANDS: # dict(name, tip, length, segs, stiff, [gravity, drag, parent, where, body_r])
    on = st['where'](x, y, z, vm) if 'where' in st else hair; adj = grow(on) if 'where' in st else hair_adj; ids = np.flatnonzero(on); src = int(ids[np.argmin(np.linalg.norm(P[ids] - st['tip'], axis=1))]); L_ = st['length']; segs = st['segs']; d = geo(adj, src, L_ * 1.05); on = d < L_; s_ = 1 - d / L_; nm = st['name']; pa = st.get('parent', 'head')
    pts = [P[on & (abs(s_ - l) < .5 / segs * .5)].mean(0) if 0 < l < 1 else (P[on & (s_ > .985)].mean(0) if l == 1 else P[on & (s_ < .07)].mean(0)) for l in np.linspace(0, 1, segs + 1)]; base = len(names); new_bones([(f'{nm}_{i}', f'{nm}_{i - 1}' if i else pa, np.array(pts[i])) for i in range(segs)])
    u = s_[on] * segs - .5; q = np.zeros((on.sum(), segs + 1)); lo = np.floor(u).astype(int); f_ = u - lo; rows = np.arange(len(u)); q[rows, np.clip(lo + 1, 0, segs)] += 1 - f_; q[rows, np.clip(lo + 2, 0, segs)] += f_; W[on] *= q[:, :1]; W[np.ix_(on, range(base, base + segs))] = q[:, 1:]
    if st.get('taper', 'where' not in st): inkw[on] = np.clip(1.15 - ss(.45, 1, s_[on]) * .95, 0, 1)
    chains.append(dict(name=nm, parent=pa, pts=pts, stiff=st['stiff'], body_r=st.get('body_r', 0), gravity=st.get('gravity', 6.), drag=st.get('drag', 4.))); print('strand', nm, int(on.sum()), 'vertices', [q_.round(3).tolist() for q_ in pts])
for st in c.SHEETS: # capes, tabards, long hair: dict(name, where (mask or 0..1), cols=[[top .. bottom], ...] from low x to high x, same number of points, parent, stiff, gravity, drag, body_r, back). Each column is a chain; a vertex hangs between the two nearest
    much = np.asarray(st['where'](x, y, z, vm) if callable(st['where']) else st['where'], float); on = much > .01; much = much[on]; C_ = np.array(st['cols'], float); K, segs = C_.shape[0], C_.shape[1] - 1; pa = st.get('parent', 'chest'); base = len(names); extra = {k: st[k] for k in ('back',) if k in st}
    for j in range(K): new_bones([(f"{st['name']}{j}_{i}", f"{st['name']}{j}_{i - 1}" if i else pa, C_[j, i]) for i in range(segs)]); chains.append(dict(name=f"{st['name']}{j}", parent=pa, pts=list(C_[j]), stiff=st['stiff'], body_r=st.get('body_r', 0), gravity=st.get('gravity', 6.), drag=st.get('drag', 3.), **extra))
    pz, px = z[on], x[on]; s_ = np.stack([np.interp(-pz, -C_[j, :, 2], np.linspace(0, 1, segs + 1)) for j in range(K)], 1); cx_ = np.stack([np.interp(-pz, -C_[j, :, 2], C_[j, :, 0]) for j in range(K)], 1); f_ = np.zeros(len(px))
    for j in range(K - 1): f_ += np.clip((px - cx_[:, j]) / np.maximum(cx_[:, j + 1] - cx_[:, j], 1e-4), 0, 1)
    f_ = np.round(f_, 3) if K > 1 else f_; new = np.zeros((len(px), K * segs)); keep = np.zeros(len(px)); rows = np.arange(len(px))
    for j in range(K):
        a = np.clip(1 - abs(f_ - j), 0, 1); u = s_[:, j] * segs - .5; lo = np.floor(u).astype(int); g_ = u - lo; q = np.zeros((len(px), segs + 1)); q[rows, np.clip(lo + 1, 0, segs)] += 1 - g_; q[rows, np.clip(lo + 2, 0, segs)] += g_; keep += a * q[:, 0]; new[:, j * segs:(j + 1) * segs] = a[:, None] * q[:, 1:]
    W[on] *= (keep * much + 1 - much)[:, None]; W[np.ix_(on, range(base, base + K * segs))] = new * much[:, None]; print('sheet', st['name'], int(on.sum()), 'vertices', K, 'columns')
for st in c.CHAINS: # bones only, for props that swing: dict(name, parent, pts, stiff, ...)
    pts = [np.array(q_, float) for q_ in st['pts']]; new_bones([(f"{st['name']}_{i}", f"{st['name']}_{i - 1}" if i else st['parent'], pts[i]) for i in range(len(pts) - 1)]); chains.append(dict(name=st['name'], parent=st['parent'], pts=pts, stiff=st['stiff'], body_r=0, gravity=st.get('gravity', 0.), drag=st.get('drag', 4.)))
for k in c.DANGLERS: # dict(name, top, end, select, [fade, ball, stiff, gravity, drag, parent])
    top, end = np.array(k['top'], float), np.array(k['end'], float); on = k['select'](x, y, z, vm); nm = k['name']; pa = k.get('parent', 'head'); new_bones([(nm + '_0', pa, top)]); q = ss(top[2] - .001, top[2] - .001 - k.get('fade', .0075), z[on]); W[on] = 0; W[on, I[nm + '_0']] = q; W[on, I[pa]] = 1 - q; chains.append(dict(name=nm, parent=pa, pts=[top, end], stiff=k.get('stiff', .03), body_r=0, gravity=k.get('gravity', 9.), drag=k.get('drag', 2.4))); print('dangler', nm, int(on.sum()))
kth = np.sort(W, 1)[:, -4][:, None]; W = norm(np.where(W >= np.maximum(kth, .004), W, 0)); log('weights done', W.shape) # four bones at most
# ------------------------------------------------------------------ expressions, from the traced outlines
def middle(L): # centre line of a brow, outer end first
    A = np.array(L, float); A = np.vstack([A, A[:1]]); D_ = np.vstack([a + (b - a) * np.linspace(0, 1, 12)[:, None] for a, b in zip(A[:-1], A[1:])]); us = np.linspace(D_[:, 0].min() + 4, D_[:, 0].max() - 4, 6); m = [(u, (D_[abs(D_[:, 0] - u) < 6, 1].min() + D_[abs(D_[:, 0] - u) < 6, 1].max()) / 2) for u in us]; mid = np.mean([e['iris'][0] for e in c.EYES]); return m if abs(m[0][0] - mid) > abs(m[-1][0] - mid) else m[::-1]
BR = [middle(L) for L in c.BROWS]; Z0 = sp.z0; front = ~hair & (y < back - .015) & (z > Z0 - .07) & (z < Z0 + .075) & (ax < .085); eb = front & (vm[:, 2] > .9) & (z > Z0 - .012); EB = np.flatnonzero(eb); print('eyeball vertices', len(EB)); A_ = lambda a, b: np.stack([np.ones_like(a), a, b, a * a, a * b, b * b], 1); EC = []
for e in c.EYES: lu, lv = np.array(e['lid'], float).T; bu, bv = np.array(e['bed'] + e['low'], float).T; k = np.argsort(bu); cx, cz = fx(lu).mean(), fz(np.r_[lv, bv]).mean(); m = EB[abs(P[EB, 0] - cx) < np.ptp(fx(lu)) * .75]; EC.append((np.sort(fx(lu)), fz(lv)[np.argsort(lu)], fx(bu[k]), fz(bv[k]), cx, cz, np.linalg.lstsq(A_(P[m, 0] - cx, P[m, 2] - cz), P[m, 1], rcond=None)[0])) # a smooth surface through each eyeball
def shut(Q, frontal, amount=1.): # upper lids travel down over the eyeballs
    X = Q.copy(); qx, qy, qz = Q.T
    for lx_, lz_, bx_, bz_, cx, cz, k in EC: up_, lo_ = np.interp(qx, lx_, lz_), np.interp(qx, bx_, bz_); wide = (qx > lx_[0]) & (qx < lx_[-1]); gap = np.clip(up_ - lo_, 0, 1); ye = lambda a, b: A_(a - cx, np.clip(b - cz, -.020, .020)) @ k; on = frontal & wide & (abs(qy - ye(qx, qz)) < .010); tgt = lo_ + .10 * gap; h = qz - up_; f_ = np.where(h >= 0, 1 - ss(.0036, .0150, h), np.clip((qz - lo_) / np.maximum(gap, 1e-5), 0, 1)) * (qz > lo_); new = qz + f_ * (tgt - up_) * amount; dy = (ye(qx, new) - ye(qx, qz)) * np.clip(f_, 0, 1); inner = (h < 0) & (qz > lo_); X[on, 2] = new[on]; X[on, 1] = (qy + dy + np.where(inner, .0008 * np.sin(np.pi * np.clip((qz - lo_) / np.maximum(gap, 1e-5), 0, 1)), -.0004 * f_) * amount)[on]
    return X
def brow(Q, frontal, inner, outer, pull=0.):
    X = Q.copy()
    for L in BR:
        A = np.stack([fx([a for a, _ in L]), fz([b for _, b in L])], 1); best = np.full(len(Q), 9.); at = np.zeros(len(Q))
        for j in range(len(A) - 1): d = A[j + 1] - A[j]; t = np.clip(((Q[:, [0, 2]] - A[j]) @ d) / (d @ d), 0, 1); e = np.linalg.norm(Q[:, [0, 2]] - A[j] - t[:, None] * d, axis=1); m = e < best; best[m] = e[m]; at[m] = (j + t[m]) / (len(A) - 1)
        q = np.exp(-(best / .0068) ** 2) * frontal; X[:, 2] += q * (outer + (inner - outer) * at ** 1.3); X[:, 0] -= np.sign(A[0, 0]) * q * pull * at
    return X
MZ = float(zc(CX)); HG = np.array([0, .012, MZ + .012]); TH = c.MOUTH.get('open', .155); yl = P[on_cut, 1].min() if on_cut.any() else -.09
def jaw(Q, lowside, frontal):
    qx, qy, qz = Q.T; rel = (qx - CX) / MX; dz = zc(np.clip(qx, CX - MX, CX + MX)) - qz; e0 = np.sqrt(np.clip(1 - rel ** 2, 0, 1)); e1 = ss(.064, .026, abs(qx)); k = ss(0, .017, dz); m = (e0 * (1 - k) + e1 * k) * np.where(lowside | (dz > .0002), 1, 0) * ss(-.004, -.050, qy) * frontal; a, b = np.cos(TH), np.sin(TH); d = Q - HG; tgt = HG + np.stack([d[:, 0], d[:, 1] * a - d[:, 2] * b, d[:, 1] * b + d[:, 2] * a], 1); X = Q + (tgt - Q) * m[:, None]; X[:, 2] += .0019 * np.where(~lowside & (dz <= .0002), 1, 0) * e0 * (1 - ss(0, .009, -dz)) * frontal; return X
def grin(Q, frontal):
    X = Q.copy()
    for s_, xe, ze in ((-1, lx[0], lz[0]), (1, lx[-1], lz[-1])): r = np.linalg.norm((Q - [xe, yl + .012, ze]) / [1, 1.6, 1], axis=1); m = np.exp(-(r / .0105) ** 2) * frontal; X += m[:, None] * [s_ * .0020, .0007, .0032]; r = np.linalg.norm(Q - [xe + s_ * .0195, yl + .015, ze + .0145], axis=1); m = np.exp(-(r / .015) ** 2) * frontal; X += m[:, None] * [0, -.0007, .0013]
    return X
low_lip |= ~on_cut & (z < zc(x) - 1e-6) & (abs(x - CX) < MX + .0075) & (z > MZ - .018) & (y < back - .03); chin = c.MOUTH.get('chin', MZ - .042); jf = ~hair & (z < MZ + .027) & (z > chin) & (y < 0) & ~((z < chin + .012) & (y > -.045)); print('chin drops', round(float((P - jaw(P, low_lip, jf))[:, 2].max() * 1000), 1), 'mm')
SH = dict(blink=shut(P, front), angry=brow(shut(P, front, .16), front, -.0042, .0006, .0012), worried=brow(P, front, .0036, -.0014), open=jaw(P, low_lip, jf), smile=grin(P, front))
# ------------------------------------------------------------------ inside of the mouth: pocket (its back wall stays still), teeth, tongue
rim = np.flatnonzero(on_cut); order = np.argsort(P[rim, 0]); ryf = lambda a: np.interp(a, P[rim, 0][order], np.convolve(np.pad(P[rim, 1][order], 3, 'edge'), np.ones(7) / 7, 'valid')); xs = np.linspace(-MX, MX, 17); mv, mf, mcol, mlow = [], [], [], []; K_ = 17; shut = np.sqrt(np.clip(1 - (xs / MX) ** 2, 0, 1)); row = lambda k, dy, dz: np.stack([CX + xs * (1 + (k - 1) * shut if k > 1 else k), ryf(CX + xs * min(k, 1)) + dy, zc(CX + xs) + dz * shut], 1) # the inside narrows to nothing at the corners, or it shows there as red slivers
def sheet_(rows, col, low):
    b = len(mv)
    for r_, l_ in zip(rows, low): mv.extend(r_); mlow.extend([l_] * K_)
    for i in range(len(rows) - 1):
        for j in range(K_ - 1): q4 = [b + i * K_ + j, b + i * K_ + j + 1, b + (i + 1) * K_ + j + 1, b + (i + 1) * K_ + j]; mf.append(q4[::-1] if col == 1 else q4); mcol.append(col)
sheet_([row(1, .0008, 0), row(1.06, .006, .0045), row(1.12, .015, .0045), row(1.12, .024, 0)], 0, [0] * 4); sheet_([row(1.12, .024, 0), row(1.12, .015, -.0045), row(1.06, .006, -.0045), row(1, .0008, 0)], 0, [1] * 4); sheet_([row(.80, .0042, .0040), row(.80, .0036, .0001)], 1, [0, 0]); tg = row(.55, .010, 0); tg[:, 2] += -.0010 - .0006 * np.cos(xs / MX * np.pi); sheet_([row(.55, .016, -.0025), tg, row(.55, .0048, -.0022)], 2, [1] * 3); mv = np.array(mv); mlow = np.array(mlow, bool)
# ------------------------------------------------------------------ separate parts, ink widths, flat-lit areas
fh = hair[F].sum(1) >= 2; ear = np.zeros(n, bool)
for k in c.DANGLERS: ear |= k['select'](x, y, z, vm)
headtri = (z[F].min(1) > NZ + .022) & (W[:, I['head']][F].mean(1) > .5) & ~fh & ~ear[F].all(1); parts = {'Hair': fh, 'Face': headtri, 'Body': ~fh & ~headtri}; ff = ss(HZ - .055, HZ - .015, z - .15 * y) * (~hair & skin); ff[(z > NZ + .087) & ~hair & (y < -.02)] = 1; ff = smooth(ff[:, None], 2)[:, 0]
def off_line(L): # distance to a traced line
    A = np.stack([fx([a for a, _ in L]), fz([b for _, b in L])], 1); return np.min([np.linalg.norm(P[:, [0, 2]] - a - np.clip(((P[:, [0, 2]] - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)[:, None] * (b - a), axis=1) for a, b in zip(A[:-1], A[1:])], 0)
eye = np.min([np.hypot(x - fx(e['iris'][0]), z - fz(e['iris'][1])) for e in c.EYES], 0); md = np.hypot((x - CX) / 1.6, z - MZ); br = np.min([off_line(L) for L in BR], 0); nd = np.hypot(x - CX, z - (MZ + .0215)); less = lambda k, a, b, d: np.where(front, k + (1 - k) * ss(a, b, d), 1); inkw *= np.where(hair, 1, less(.12, .020, .034, eye) * less(.10, .012, .022, md) * less(0, .006, .013, br) * less(.25, .006, .016, nd)); calm = np.where(front, np.maximum(1 - ss(.005, .012, br), 1 - ss(.010, .017, md)), 0) # no ink dashes and no shadow line on brows, lips, nose
if getattr(c, 'ink', None): inkw = c.ink(ctx, inkw)
hitp = np.load(w('color.npy'), mmap_mode='r')[..., 0] >= 0; k_ = hitp.shape[0] // R; hitp = np.asarray(hitp[::k_, ::k_]); SQ = 96 * R // 4096 if R >= 4096 else 48; SW = None
for yy in range(0, R - SQ, SQ // 3): # a free corner of the texture for the mouth colours
    k = np.flatnonzero(np.convolve(hitp[yy:yy + SQ].any(0), np.ones(SQ), 'valid') == 0)
    if len(k): SW = (int(k[0]), yy); break
print('mouth colours at texel', SW)
def build(name, V, faces, uv, Nr, Wt, wn, col, sh=None, uv2=None, group_ids=None):
    m_ = bpy.data.meshes.new(name); m_.from_pydata(V.tolist(), [], [tuple(int(i) for i in f) for f in faces]); m_.update(); m_.uv_layers.new(name='UVMap').data.foreach_set('uv', np.asarray(uv, np.float32).ravel())
    if group_ids is not None:
        # Retain original layer identity on the rig, independent of its draw-call split.
        # Reserve 0 for new mouth, patch or hole-fill faces and props.
        ids = np.zeros(len(faces), np.int32)
        ids[:len(group_ids)] = group_ids + 1
        m_.attributes.new('dot_group', 'INT', 'FACE').data.foreach_set('value', ids)
    if cuts and c.TIDY_CUTS and name == 'Body': # small holes left by the cuts: closed, coloured like their rim
        import bmesh
        bm = bmesh.new(); bm.from_mesh(m_); ul = bm.loops.layers.uv.active; before = set(bm.faces); bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary], sides=16); fresh = [f for f in bm.faces if f not in before]; fresh = bmesh.ops.triangulate(bm, faces=fresh)['faces'] if fresh else []; fs_ = set(fresh)
        for f in fresh:
            f.smooth = True; us = [next((l[ul].uv.copy() for l in lp.vert.link_loops if l.face not in fs_), None) for lp in f.loops]; one_ = next((u for u in us if u is not None), None); us = [one_ if u is None else u for u in us]
            if one_ is not None and max((a - b).length for a in us for b in us) > .02: us = [one_ + mathutils.Vector((k * 1e-4, k * k * 1e-4)) for k in range(3)]
            for lp, u in zip(f.loops, us): lp[ul].uv = u
        bm.to_mesh(m_); bm.free(); print('small holes closed with', len(fresh), 'faces')
    if uv2 is not None: m_.uv_layers.new(name='UV2').data.foreach_set('uv', np.asarray(uv2, np.float32).ravel())
    m_.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT').data.foreach_set('color', np.asarray(col, np.float32).ravel()); m_.shade_smooth(); ob = add(name, m_)
    for j in np.flatnonzero(Wt.max(0) > 0):
        g = ob.vertex_groups.new(name=wn[j]); q = np.round(Wt[:, j], 3)
        for v in np.unique(q[q > 0]): g.add(np.flatnonzero(q == v).tolist(), float(v), 'REPLACE')
    if sh:
        ob.shape_key_add(name='Basis')
        for k, X in sh.items(): kb = ob.shape_key_add(name=k); kb.value = 0; kb.data.foreach_set('co', np.asarray(X, np.float32).ravel())
    m_.normals_split_custom_set_from_vertices(Nr.tolist()); return ob
Uc = U.reshape(-1, 3, 2); objs = []; G = F.copy(); geo = np.arange(len(P)); WX = W
for fi, odd in cuts: # doubled corners: same place, but the weights of the side their face goes with
    if not len(fi): continue
    r_, c_ = np.nonzero(odd); v_ = F[fi[r_], c_]; keepw = (~odd)[r_][:, :, None] * W[F[fi[r_]]]; give = keepw.sum(1) / 2; u, inv = np.unique(v_, return_inverse=True); more = np.zeros((len(u), W.shape[1])); np.add.at(more, inv, give); more /= np.bincount(inv)[:, None]
    G[fi[r_], c_] = len(geo) + inv; geo = np.concatenate([geo, u]); WX = np.vstack([WX, more])
if cuts and c.TIDY_CUTS: # crumbs that the cuts left hanging in the air
    lab = np.arange(len(geo)); lf = G[~gone]
    while True:
        lo = lab[lf].min(1); new = lab.copy(); [np.minimum.at(new, lf[:, j], lo) for j in range(3)]; new = new[new]
        if (new == lab).all(): break
        lab = new
    size = np.bincount(lab[G[:, 0]], minlength=len(geo)); m = (size[lab[G[:, 0]]] < 40) & ~gone; near_cut = np.zeros(len(P), bool); near_cut[F[dead]] = True; m &= near_cut[F].any(1); gone |= m; print('crumbs removed', int(m.sum()), 'faces')
def patch(d):
    """A plate where the sculpt has none, because hair or cloth was fused with it: a smooth sheet y(x, z) through the surface around the hole, a little inside it, painted like the spot `like`. `inside(x, z)` keeps it within the outline."""
    (x0, x1), (z0, z1), s_ = d['x'], d['z'], d.get('side', 1); k = d['fit'](x, y, z) & (x > x0 - .03) & (x < x1 + .03) & (z > z0 - .04) & (z < z1 + .02) & (N[:, 1] * s_ > .25); cx_, cz_ = (x0 + x1) / 2, (z0 + z1) / 2
    B_ = lambda a, b: np.stack([a ** i * b ** j for i in range(5) for j in range(4) if i + j < 5], 1); q = lambda a: (a - cx_) / .15; r_ = lambda a: (a - cz_) / .15; A_ = B_(q(x[k]), r_(z[k])); co = np.linalg.solve(A_.T @ A_ + np.eye(A_.shape[1]) * d.get('calm', .5), A_.T @ y[k])
    st_ = d.get("step", .016); nx, nz = int((x1 - x0) / st_) + 1, int((z1 - z0) / st_) + 1; gx, gz = [a.ravel() for a in np.meshgrid(np.linspace(x0, x1, nx), np.linspace(z0, z1, nz))]; h_ = lambda a, b: B_(q(a), r_(b)) @ co; gy = h_(gx, gz); e_ = 1e-3; gn = np.stack([-(h_(gx + e_, gz) - gy) / e_, np.ones(len(gx)), -(h_(gx, gz + e_) - gy) / e_], 1) * s_; gn /= np.linalg.norm(gn, axis=1)[:, None]
    fs = [(j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i) for j in range(nz - 1) for i in range(nx - 1)]; fs = [f[::-1] if s_ > 0 else f for f in fs]; in_ = d['inside'](gx, gz) if d.get('inside') else np.ones(len(gx), bool); fs = [f for f in fs if in_[list(f)].all()]; f0 = np.argmin(np.linalg.norm(P[F].mean(1) - np.array(d['like']), axis=1)); mid = Uc[f0].mean(0); uv = mid + np.stack([gx - cx_, gz - cz_], 1) * .02
    print('patch', len(fs), 'faces, fitted to', int(k.sum()), 'vertices, off by', round(float(abs(A_ @ co - y[k]).mean() * 1000), 1), 'mm'); return np.stack([gx, gy, gz], 1) - gn * d.get('inset', .003), fs, uv, gn, d['weights'](gx, gy, gz)
for name, sel in parts.items():
    sel = np.asarray(sel); sel = sel & ~gone if sel.dtype == bool else sel[~gone[sel]]; f_ = G[sel]
    if not len(f_): continue
    u_, inv = np.unique(f_, return_inverse=True); Wt = WX[u_]; u_ = geo[u_]; V, Nr = P[u_], N[u_]; col = np.stack([ff[u_], inkw[u_], calm[u_], np.ones(len(u_))], 1); sh = None; faces = inv.reshape(-1, 3).tolist(); uvl = Uc[sel].reshape(-1, 2)
    if name == 'Face':
        b = len(V); V = np.vstack([V, mv]); faces += [[b + i for i in q4] for q4 in mf]; cc = np.array([[(SW[0] + SQ / 6 + SQ / 3 * k) / R, (SW[1] + SQ / 2) / R] for k in mcol for _ in range(4)]); uvl = np.vstack([uvl, cc]); hw = np.zeros((len(mv), W.shape[1])); hw[:, I['head']] = 1; Wt = np.vstack([Wt, hw]); Nr = np.vstack([Nr, np.tile([0, -1., 0], (len(mv), 1))]); col = np.vstack([col, np.tile([1., 0, 0, 1], (len(mv), 1))]); on = np.ones(len(mv), bool)
        e_ = np.sqrt(np.clip(1 - ((mv[:, 0] - CX) / MX) ** 2, 0, 1)); op = jaw(mv, mlow, on); op[~mlow] = mv[~mlow]; op[:K_ * 2, 2] += .0019 * e_[:K_ * 2]; op[K_ * 4:K_ * 5] = mv[K_ * 4:K_ * 5]; op[K_ * 9:K_ * 10, 2] -= .0024 * e_[K_ * 9:K_ * 10]; sh = {k: np.vstack([SH[k][u_], op if k == 'open' else (grin(mv, on) if k == 'smile' else mv)]) for k in SH} # the back wall stays, the lip clears the teeth
    for d in c.PATCHES:
        if d.get('part', 'Body') != name: continue
        pv, pf, pu, pn, pw = patch(d); b = len(V); V = np.vstack([V, pv]); faces += [[b + i for i in f] for f in pf]; uvl = np.vstack([uvl, pu[np.array(pf).ravel()]]); Nr = np.vstack([Nr, pn]); w_ = np.zeros((len(pv), W.shape[1]))
        for k, a_ in pw.items(): w_[:, I[k]] = a_
        Wt = np.vstack([Wt, w_]); col = np.vstack([col, np.tile([0., 0, 0, 1], (len(pv), 1))])
    objs.append(build(name, V, faces, uvl, Nr, Wt, names, col, sh, group_ids=prt[sel])); print(name, 'triangles', sum(len(f) - 2 for f in faces), 'vertices', len(V))
bpy.data.objects.remove(o); bpy.data.objects.remove(arm); log('parts built')
# ------------------------------------------------------------------ props: PROPS = [dict(file, part=function(object name) -> mesh name or None, bone={mesh name: bone}, scale, offset, turn, shine={material: 0..1}, pattern={material: n}, colours={material: rgb})]
pile = {}
for pr in c.PROPS:
    seen_ = set(bpy.data.objects); path = os.path.join(c.art, pr['file']); (bpy.ops.import_scene.gltf(filepath=path) if path.endswith(('.glb', '.gltf')) else bpy.ops.wm.obj_import(filepath=path)); Mx = pr.get('turn'); Mx = Matrix(Mx) if Mx is not None else Matrix.Identity(3)
    for ob in [b for b in bpy.data.objects if b not in seen_]:
        t = pr['part'](ob.name) if ob.type == 'MESH' else None
        if not t: continue
        if callable(pr.get('limit')): ob.modifiers.new('d', 'DECIMATE').ratio = min(1, pr['limit'](ob.name) / len(ob.data.polygons)) # triangles wanted for each object
        elif len(ob.data.polygons) > pr.get('limit', 15000): ob.modifiers.new('d', 'DECIMATE').ratio = pr.get('limit', 15000) * .42 / 15000 * 15000 / len(ob.data.polygons) if 'limit' in pr else .42
        ev = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get())); ev.transform(Mx.to_4x4() @ ob.matrix_world); ev.calc_loop_triangles(); bone = pr['bone'][t]; V = np.array([v.co[:] for v in ev.vertices]); V = (V + pr.get('offset', (0, 0, 0))) * pr.get('scale', 1.) + (0 if pr.get('absolute') else J.get(bone, J['weapon'])); wb = pr['joint'](ob.name, V) if pr.get('joint') else [(bone, np.ones(len(V)))]; tri = np.array([t_.vertices[:] for t_ in ev.loop_triangles]); mi = np.array([t_.material_index for t_ in ev.loop_triangles]); cs = []
        for mt in ev.materials: nm = mt.name.split('.')[0]; b = next((q_ for q_ in mt.node_tree.nodes if q_.type == 'BSDF_PRINCIPLED'), None); cs.append((np.array(pr.get('colours', {}).get(nm, b.inputs['Base Color'].default_value[:3] if b else (.5, .5, .5))), pr.get('shine', {}).get(nm, float(np.clip(b.inputs['Metallic'].default_value, 0, 1)) if b else 0), pr.get('pattern', {}).get(nm, 0)))
        if not cs: cs = [(np.array([.5, .5, .5]), 0, 0)]
        nr = np.array([l_.vector[:] for l_ in ev.corner_normals]); lt = np.array([t_.loops[:] for t_ in ev.loop_triangles]); pile.setdefault(t, dict(bone=bone, L=[]))['L'].append((V, tri, np.minimum(mi, len(cs) - 1), cs, nr[lt], wb))
    for ob in [b for b in bpy.data.objects if b not in seen_]: bpy.data.objects.remove(ob)
for name, d in pile.items(): # one mesh per piece, colours from its materials
    V, Fc, C_, N_, U2, WB = [], [], [], [], [], []; wn = sorted({k for q_ in d['L'] for k, _ in q_[5]})
    for v, tri, mi, cs, nr, wb in d['L']:
        wm = np.zeros((len(v), len(wn)))
        for k, a_ in wb: wm[:, wn.index(k)] += a_
        for q_ in range(len(tri)): c_, s_, p_ = cs[mi[q_]]; b = len(V); V.extend(v[tri[q_]]); Fc.append([b, b + 1, b + 2]); N_.extend(nr[q_]); C_.extend([[*np.sqrt(np.clip(c_, 0, 1)), s_]] * 3); U2.extend([[p_, 1.0]] * 3); WB.extend(wm[tri[q_]])
    V = np.array(V); key = np.round(np.c_[V * 1e5, np.array(N_) * 50, np.array(C_) * 200, np.array(U2) * 10]).astype(np.int64); _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); fc = inv.ravel()[np.array(Fc)]; fc = fc[(fc[:, 0] != fc[:, 1]) & (fc[:, 1] != fc[:, 2]) & (fc[:, 0] != fc[:, 2])]; V = V[first]; objs.append(build(name, V, fc.tolist(), np.zeros((fc.size, 2)), np.array(N_)[first], np.array(WB)[first], wn, np.array(C_)[first], None, np.array(U2)[first][fc.ravel()])); rel = V - J.get(d['bone'], J['weapon']); print('prop', name, 'triangles', len(fc), 'from its joint: x', np.ptp(rel[:, 0]).round(3), 'y', rel[:, 1].min().round(3), rel[:, 1].max().round(3), 'z', rel[:, 2].min().round(3), rel[:, 2].max().round(3))
log('props built')
mesh_tris = {ob.name:delivery.triangles(ob) for ob in objs}
limit = min(delivery.LIMIT,int(getattr(c,'BUDGET',delivery.LIMIT)))
target = min(limit,int(getattr(c,'TRIS',delivery.TARGET)))
preferred = min(target,int(getattr(c,'PREFERRED',delivery.PREFERRED)))
total = sum(mesh_tris.values())
status = delivery.status(total,preferred,target,limit)
budget = dict(meshes=mesh_tris, triangles=total, preferred=preferred, target=target,
              limit=limit, over=total>limit, status=status)
with open(w('budget.json'),'w',encoding='utf-8') as fp:
    json.dump(budget,fp,indent=2)
log('rig triangles including props:',total,'/',limit,status,mesh_tris)
if budget['over']:
    raise ValueError(f'Rig including props has {total:,} triangles, {total-limit:,} over '
                     f'the {limit:,} limit. See work/budget.json. Lower TRIS and rerun '
                     'prep and the following stages, or simplify the props before rigging.')
# ------------------------------------------------------------------ textures with the mouth colours in the free corner
os.makedirs(OUT, exist_ok=True); mc = dict(inside=(.40, .07, .13), teeth=(.98, .96, .96), tongue=(.86, .38, .44)); mc.update({k: v for k, v in c.MOUTH.items() if k in mc})
def tex(src, dst, sw):
    a = read(src); k = a.shape[0] / R
    for i, c_ in enumerate(sw): a[int(SW[1] * k):int((SW[1] + SQ) * k), int((SW[0] + SQ // 3 * i) * k):int((SW[0] + SQ // 3 * (i + 1)) * k), :len(c_)] = c_
    save(a if len(sw[0]) == 4 else a[..., :3], dst)
at = lambda k: os.path.join(OUT, f'{NAME}_{k}.png'); tex(w('paint.png'), at('paint'), list(mc.values())); tex(w('normal.png'), at('normal'), [(.5, .5, 1.)] * 3); tex(w('mask.png'), at('mask'), [(0, 0, 0, 1)] * 3); log('textures')
# ------------------------------------------------------------------ armature, .blend, .glb, .json
ad = bpy.data.armatures.new(NAME + '_rig'); arm = add(NAME + '_rig', ad); bpy.ops.object.select_all(action='DESELECT'); bpy.context.view_layer.objects.active = arm; arm.select_set(True); ad.display_type = 'STICK'; arm.show_in_front = True; bpy.ops.object.mode_set(mode='EDIT'); lastpt = {f"{k['name']}_{len(k['pts']) - 2}": k['pts'][-1] for k in chains}; massp = {j['name']: j['mass'] for j in jig}
for k, p_, q_ in table:
    b = ad.edit_bones.new(k); b.head = q_; e = ends.get(k, lastpt.get(k, massp.get(k))); nxt = next((t[2] for t in table if t[1] == k and t[0].startswith(k.rsplit('_', 1)[0] + '_')), None) if '_' in k and k[:2] != 'h_' else None; e = e if e is not None else (nxt if nxt is not None else q_ + np.array([0, 0, .04])); b.tail = e if np.linalg.norm(np.asarray(e) - q_) > .003 else q_ + np.array([0, 0, .03])
    if p_: b.parent = ad.edit_bones[p_]
bpy.ops.object.mode_set(mode='OBJECT'); mt = bpy.data.materials.new(NAME); mt.use_nodes = True; nt = mt.node_tree; bs = nt.nodes['Principled BSDF']; bs.inputs['Roughness'].default_value = .6
def node(k, cs): t = nt.nodes.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(at(k)); t.image.colorspace_settings.name = cs; return t
nt.links.new(node('paint', 'sRGB').outputs[0], bs.inputs['Base Color']); nn = nt.nodes.new('ShaderNodeNormalMap'); nt.links.new(node('normal', 'Non-Color').outputs[0], nn.inputs['Color']); nt.links.new(nn.outputs[0], bs.inputs['Normal']); mu = bpy.data.materials.new('props'); mu.use_nodes = True; nt = mu.node_tree; a = nt.nodes.new('ShaderNodeVertexColor'); a.layer_name = 'Col'; g_ = nt.nodes.new('ShaderNodeVectorMath'); g_.operation = 'MULTIPLY'; nt.links.new(a.outputs[0], g_.inputs[0]); nt.links.new(a.outputs[0], g_.inputs[1]); nt.links.new(g_.outputs[0], nt.nodes['Principled BSDF'].inputs['Base Color'])
for ob in objs: ob.data.materials.append(mt if ob.name in parts else mu); m_ = ob.modifiers.new('rig', 'ARMATURE'); m_.object = arm; ob.parent = arm
for k in getattr(c, 'HIDDEN', ()): bpy.data.objects[k].hide_set(True); bpy.data.objects[k].hide_render = True
# Keep the lookup with the saved rig even after a later load replaces the work files.
with open(w('materials.json'), encoding='utf-8') as labels_file:
    arm['dot_layers'] = json.dumps(json.load(labels_file)['parts'])
bpy.context.preferences.filepaths.save_version = 0; blend = os.path.join(BLEND, NAME + '.blend'); bpy.ops.wm.save_as_mainfile(filepath=blend, compress=True); bpy.ops.file.make_paths_relative(); bpy.ops.wm.save_as_mainfile(filepath=blend, compress=True); log('blend saved', blend)
for k in bpy.data.objects: k.hide_set(False)
turn = Matrix.Rotation(math.pi, 4, 'Z'); ad.transform(turn)
for ob in objs: ob.data.transform(turn, shape_keys=True); ob.data.name = ob.name
bpy.context.view_layer.update(); bpy.ops.object.select_all(action='SELECT'); have = bpy.ops.export_scene.gltf.get_rna_type().properties.keys()
kw = dict(filepath=os.path.join(OUT, NAME + '.glb'), export_format='GLB', use_selection=True, export_yup=True, export_apply=False, export_animations=False, export_skins=True, export_def_bones=False, export_rest_position_armature=True, export_morph=True, export_morph_normal=False, export_materials='NONE', export_vertex_color='NAME', export_vertex_color_name='Col', export_tangents=True, export_normals=True, export_texcoords=True, export_influence_nb=4, export_all_influences=False); bpy.ops.export_scene.gltf(**{k: v for k, v in kw.items() if k in have})
if getattr(c, 'VIEW_GLB', True): kw.update(filepath=os.path.join(OUT, NAME + '_view.glb'), export_materials='EXPORT', export_image_format='JPEG', export_vertex_color='NONE', export_tangents=False); bpy.ops.export_scene.gltf(**{k: v for k, v in kw.items() if k in have}); print('for any viewer, with its pictures inside:', NAME + '_view.glb')
info = dict(bones=[dict(name=k, parent=p_, pos=game(q_)) for k, p_, q_ in table], chains=[dict(k, pts=[game(p_) for p_ in k['pts']]) for k in chains], halves=halves, jiggles=[dict(name=j['name'], mass=game(j['mass']), freq=j['freq'], damp=j['damp'], limit=j['limit'], swing=j['swing']) for j in jig], finger_axes={s: game(palm[s]['curl']) for s in 'LR'}, paint=NAME, eyes=[game((fx(e['iris'][0]), 0, fz(e['iris'][1])))[:2] + [round(e['iris'][2] * sp.px, 5), round(e['iris'][3] * sp.px, 5)] for e in c.EYES]); info.update({k: game(v) if k == 'muzzle' else v for k, v in c.INFO.items()}); json.dump(info, open(os.path.join(OUT, NAME + '.json'), 'w'), separators=(',', ':')); log('exported', os.path.getsize(os.path.join(OUT, NAME + '.glb')) // 1024, 'KB, bones', len(table))
