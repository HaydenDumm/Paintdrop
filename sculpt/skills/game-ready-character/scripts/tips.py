"""Stage (after paint): find the free ends of the hair, so STRANDS can be chosen from a list instead of read off pictures.
Prints every tip with how far it sticks out from its lock's root, longest first, and draws them numbered on tips.png."""
import heapq
from kit import *
c = settings(); bpy.ops.wm.open_mainfile(filepath=w('low.blend')); me = bpy.data.objects['low'].data; n = len(me.vertices); P = np.empty(n * 3, np.float32); me.vertices.foreach_get('co', P); P = P.reshape(-1, 3).astype(float); T = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', T); U = np.empty(len(T) * 2, np.float32); me.uv_layers['UVMap'].data.foreach_get('uv', U); U = U.reshape(-1, 2); M = np.load(w('final_mask.npy'), mmap_mode='r'); R = M.shape[0]; q = (U * R).astype(int).clip(0, R - 1); hv = np.bincount(T, np.asarray(M[q[:, 1], q[:, 0], 1]).astype(float), n) / np.maximum(np.bincount(T, minlength=n), 1) > .5
E = edges(T.reshape(-1, 3)); E = E[hv[E].all(1)]; L = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1); adj = [[] for _ in range(n)]
for (a, b), l in zip(E.tolist(), L.tolist()): adj[a].append((b, l)); adj[b].append((a, l))
def walk(src, lim=9.):
    d = {int(s): 0. for s in src}; Q = [(0., int(s)) for s in src]; heapq.heapify(Q)
    while Q:
        l0, i = heapq.heappop(Q)
        if l0 > d[i]: continue
        for j, l in adj[i]:
            if l0 + l < min(lim, d.get(j, 9e9)): d[j] = l0 + l; heapq.heappush(Q, (l0 + l, j))
    return d
ids = np.flatnonzero(hv); mid = np.array([0, np.median(P[ids, 1]), np.percentile(P[ids, 2], 55)]); out = np.linalg.norm((P - mid) / [1, 1, 1.15], axis=1); found = []; left = np.where(hv, out, -1)
for _ in range(400): # a tip is farther out than everything within 2 cm along the surface
    i = int(np.argmax(left))
    if left[i] <= 0 or len(found) >= 40: break
    near_ = walk([i], .020); ks = np.array(list(near_)); left[ks] = -1
    if out[ks].max() > out[i] + 1e-6: continue
    ring = np.array([k for k, v in near_.items() if .012 < v < .020]) # thin at the end: the ring around it is small
    if len(ring) > 5 and np.linalg.norm(P[ring] - P[ring].mean(0), axis=1).mean() < .0125:
        d = walk([i], .16); k = np.array(list(d)); v = np.array(list(d.values())); lone = .02 # how long the lock stays a lock: until the ring gets wide
        for r in np.arange(.02, .15, .005):
            g = P[k[abs(v - r) < .0025]]
            if len(g) < 4 or np.linalg.norm(g - g.mean(0), axis=1).mean() > .019: break
            lone = r
        found.append((lone, i))
found.sort(reverse=True); print(f'{len(found)} tips: name, tip, free length')
for k, (l, i) in enumerate(found): print(f"  {k:2d}  tip=({P[i, 0]:.4f}, {P[i, 1]:.4f}, {P[i, 2]:.4f}), length={l:.3f}")
bm = add('dots', bpy.data.meshes.new('dots')); dress(bpy.data.objects['low'], w('paint.png')); studio('flat'); H = P[:, 2].max(); ims = []
for a in (0, 90, 180, -90):
    v = (0, mid[1], mid[2], a, 0, .42, 700, 700); im = shot(v); r = math.radians(a)
    for k, (l, i) in enumerate(found):
        d = P[i] - mid; u = int((d[0] * math.cos(r) + d[1] * math.sin(r)) / .42 * 700 + 350); t = int(350 - d[2] / .42 * 700); front = d[0] * math.sin(r) - d[1] * math.cos(r)
        if front > -.02 and 4 < u < 690 and 4 < t < 690: im[t - 2:t + 3, u - 2:u + 3, :3] = (1, .1, .1); write(im, k, min(u + 4, 680), t - 4)
    ims.append(im)
sheet([ims[:2], ims[2:]], w('tips.png'))
