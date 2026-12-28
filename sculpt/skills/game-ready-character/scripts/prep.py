"""Stage: calm jagged spots, reduce to TRIS, unwrap. Needs JOINTS (and EYES/LIPS for a good face).
Writes tidy.npy (the full sculpt, calmed; everything else is baked from it) and low.blend."""
from kit import *; import bmesh
c = settings()
if not c.JOINTS: sys.exit('JOINTS is empty: run the stage joints and paste the block it prints into character.py.')
P, G, d = sculpt(c, tidy=False); n = len(P); E = edges(G); nb = around(E, n); H = P[:, 2].max(); J = {k: np.array(v, float) for k, v in c.JOINTS.items()}; J.update({k[:-1] + 'R': v * [-1, 1, 1] for k, v in list(J.items()) if k.endswith('L') and k[:-1] + 'R' not in J}); sp = Space(c)
# --- jagged bits: places where the surface turns sharply from one short edge to the next (not simply where it is curved)
el = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1); ml = (np.bincount(E[:, 0], el, n) + np.bincount(E[:, 1], el, n)) / np.maximum(np.bincount(E.ravel(), minlength=n), 1); VN = normals(P, G); h = ((nb(P) - P) * VN).sum(1); rough = np.abs(h - nb(h[:, None])[:, 0]) / np.maximum(ml, 1e-9); wt = np.clip((rough - .12) / .12, 0, 1)
for _ in range(2): wt = np.maximum(wt, nb(wt[:, None])[:, 0] * 1.05).clip(0, 1)
pit = np.zeros(n)
for x_, y_, z_, r_ in c.PITS: pit = np.maximum(pit, np.clip(1.6 - np.linalg.norm((P - [x_, y_, z_]) / [1, 3, 1], axis=1) / r_, 0, 1)) # holes the sculptor AI left, e.g. at the ends of the mouth
P0 = P.copy()
for i in range(5): P += (nb(P) - P) * (wt * .5)[:, None]
for i in range(30 if len(c.PITS) else 0): P += (nb(P) - P) * (pit * .5)[:, None]
mv = np.linalg.norm(P - P0, axis=1) * 1000; log(f'jagged vertices {int((wt > .3).sum())} of {n}; moved mm: mean {mv.mean():.4f}  99.9% {np.percentile(mv, 99.9):.2f}  max {mv.max():.2f}'); np.save(w('tidy.npy'), P.astype(np.float32))
# --- how much detail each place keeps: small number = keep the triangles
x, y, z = P.T; ax = abs(x); F_ = dict(half=.045 * H, low=J['neck'][2] + .02 * H, high=J['head'][2] + .10 * H, back=-.017 * H, turn=-.18); F_.update(c.FACE or {}); wt = np.full(n, .72); wt[z > J['neck'][2]] = .8; wt[(y < F_['back'] - .008 * H) & (z > F_['low']) & (z < F_['high']) & (ax < F_['half'] * 1.08)] = .55; wt[z < J['footL'][2] + (J['shinL'][2] - J['footL'][2]) * .7] = .95
def beyond(Q, s): a, b = J['farm' + s], J['hand' + s]; v = b - a; L_ = np.linalg.norm(v); t = (Q - a) @ v / L_ ** 2; return (t > .95) & (np.linalg.norm(Q - b, axis=1) < .14 * H)
for s in 'LR': wt[beyond(P, s)] = .45
for e in c.EYES: pts = np.array(e['lid'] + e['top'] + e['bed'] + e['low']); m = .007; wt[(y < F_['back']) & (x > sp.x(pts[:, 0].min()) - m) & (x < sp.x(pts[:, 0].max()) + m) & (z < sp.z(pts[:, 1].min()) + m) & (z > sp.z(pts[:, 1].max()) - m)] = .05
if c.LIPS: pts = np.array(c.LIPS['top'] + c.LIPS['bottom'] + c.LIPS['line']); m = .010; wt[(y < F_['back']) & (x > sp.x(pts[:, 0].min()) - m) & (x < sp.x(pts[:, 0].max()) + m) & (z < sp.z(pts[:, 1].min()) + m) & (z > sp.z(pts[:, 1].max()) - m)] = .05
if getattr(c,'ANATOMICAL_BENDS',True):
    from limbs import bend_density
    bend_density(P,J,wt)
for k, where in c.DETAIL: wt[where(x, y, z)] = k
if c.density: wt = c.density(P, wt)
empty(); me0 = mesh('low', P, G)
for i in range(int(d['part'].max()) + 1): me0.materials.append(None)
me0.polygons.foreach_set('material_index', d['part'].astype(np.int32)); o = add('low', me0); bpy.context.view_layer.objects.active = o; g = o.vertex_groups.new(name='w')
for q in np.unique(np.round(wt, 3)): g.add(np.flatnonzero(np.round(wt, 3) == q).tolist(), float(q), 'REPLACE')
m = o.modifiers.new('d', 'DECIMATE'); m.ratio = min(1, c.TRIS / len(G)); m.vertex_group = 'w'; m.vertex_group_factor = .012; m.use_collapse_triangulate = True
me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get())); o.modifiers.clear(); o.vertex_groups.clear(); o.data = me # leftover groups would become bones later
bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.dissolve_degenerate(bm, dist=1e-5, edges=bm.edges); bmesh.ops.triangulate(bm, faces=bm.faces); print('open or shared edges', sum(len(e.link_faces) != 2 for e in bm.edges)); bm.to_mesh(me); bm.free(); me.shade_smooth(); nf = len(me.polygons); log('reduced to', nf)
if getattr(c, 'REFIT', True):
    from refit import fit_mesh
    matched, avg, high = fit_mesh(me, P, G, d['part'], normals)
    log(f'surface refit: {matched} aligned samples, vertex motion mean {avg:.4f} mm, max {high:.3f} mm')
# --- unwrap. regions: 0 face front as one flat piece, 1 head, 2 hands, 3 feet, 4 body, 5 rest of the front of the head
C = np.empty(nf * 3, np.float32); me.polygons.foreach_get('center', C); C = C.reshape(-1, 3); N = np.empty(nf * 3, np.float32); me.polygons.foreach_get('normal', N); N = N.reshape(-1, 3); T = np.empty(nf * 3, np.int32); me.loops.foreach_get('vertex_index', T); T = T.reshape(-1, 3)
f = (C[:, 2] > F_['low']) & (C[:, 2] < F_['high']) & (abs(C[:, 0]) < F_['half']) & (C[:, 1] < F_['back']) & (N[:, 1] < F_['turn'])
lab = pieces(T[f], len(me.vertices)); root = np.where(f, lab[T[:, 0]], -1); seeds = [] # lids and lips cut parts off from the cheeks: find each one by a point on it
for e in c.EYES: u, v = e['iris'][:2]; seeds += [(sp.x(u + k), sp.z(v)) for k in (-45, -20, 0, 20, 45)]
if c.LIPS: L_ = np.array(c.LIPS['line']); u = L_[:, 0].mean(); v = np.interp(u, L_[:, 0], L_[:, 1]); seeds += [(sp.x(u), sp.z(v + k)) for k in (-110, -20, 17, 110)]
seeds += list(F_.get('seeds', [])); keep = []
for px, pz in seeds:
    i = np.flatnonzero(f & (np.hypot(C[:, 0] - px, C[:, 2] - pz) < .004))
    if len(i): keep.append(int(root[i[np.argmin(C[i, 1])]]))
keep = sorted(set(keep)); f &= np.isin(root, keep); part = np.searchsorted(keep, np.where(f, root, keep[0])) if keep else np.zeros(nf, int); log('face pieces', [int(((part == k) & f).sum()) for k in range(len(keep))], '(one big one plus eyes and lips is right)')
hand = beyond(C, 'L') | beyond(C, 'R'); foot = C[:, 2] < J['footL'][2] + (J['shinL'][2] - J['footL'][2]) * .66; head = C[:, 2] > J['neck'][2] - .01 * H; reg = np.where(f, 0, np.where(head, 1, np.where(hand, 2, np.where(foot, 3, 4)))); reg[(reg == 1) & (C[:, 1] < F_['back'] + .006 * H) & (abs(C[:, 0]) < F_['half'] * 1.15) & (C[:, 2] < F_['high'])] = 5
if c.regions: reg = c.regions(C, N, reg)
me.uv_layers.new(name='UVMap'); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_mode(type='FACE'); bpy.ops.object.mode_set(mode='OBJECT')
for r in np.unique(reg[reg > 0]): me.polygons.foreach_set('select', reg == r); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.uv.smart_project(angle_limit=np.radians(72), island_margin=.0008, area_weight=.4, correct_aspect=True, scale_to_bounds=False); bpy.ops.object.mode_set(mode='OBJECT')
log('unwrapped'); Q = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', Q); Q = Q.reshape(-1, 3); U = np.empty(nf * 6, np.float32); me.uv_layers['UVMap'].data.foreach_get('uv', U); U = U.reshape(-1, 3, 2) # always fetch the layer again after a mode switch
U[f] = Q[T[f]][:, :, [0, 2]] + part[f][:, None, None] * np.array([.3, 0])
area = lambda a, b, k: abs((b[:, 0] - a[:, 0]) * (k[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (k[:, 0] - a[:, 0])) / 2; A3 = np.linalg.norm(np.cross(Q[T[:, 1]] - Q[T[:, 0]], Q[T[:, 2]] - Q[T[:, 0]]), axis=1) / 2; dens = {0: 2.3, 1: 1.05, 2: 1.25, 3: .85, 4: 1., 5: 1.6}; dens.update(getattr(c, 'TEXELS', {}))
for r in np.unique(reg): i = reg == r; U[i] = (U[i] * dens.get(int(r), 1.) * np.sqrt(A3[i].sum() / area(*U[i].transpose(1, 0, 2)).sum())) * .3 + [r * 9, 0]
me.uv_layers['UVMap'].data.foreach_set('uv', U.astype(np.float32).ravel()); me.polygons.foreach_set('select', np.ones(nf, bool)); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.uv.select_all(action='SELECT'); bpy.ops.uv.pack_islands(rotate=True, scale=True, margin_method='FRACTION', margin=.0012, shape_method='CONCAVE'); bpy.ops.object.mode_set(mode='OBJECT'); U = np.empty(nf * 6, np.float32); me.uv_layers['UVMap'].data.foreach_get('uv', U); U = U.reshape(-1, 3, 2)
print(f'texture used {area(*U.transpose(1, 0, 2)).sum() * 100:.0f}%', {int(r): f'{int((reg == r).sum())} tris, {np.sqrt(area(*U[reg == r].transpose(1, 0, 2)).sum() / A3[reg == r].sum()) * c.SIZE / 1000:.2f} px/mm' for r in np.unique(reg)})
pt = np.empty(nf, np.int32); me.polygons.foreach_get('material_index', pt); me.attributes.new('part', 'INT', 'FACE').data.foreach_set('value', pt); me.attributes.new('region', 'INT', 'FACE').data.foreach_set('value', reg.astype(np.int32)); bpy.ops.wm.save_as_mainfile(filepath=w('low.blend')); log('saved')
