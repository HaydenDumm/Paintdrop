"""Find the joints inside the sculpt, so nobody has to read them off pictures.
  joints.py -- <char> <work> propose    measures, prints a JOINTS block to paste into character.py, saves fingers.npy, draws joints_*.png
  joints.py -- <char> <work> check      draws what character.py lists now
Everything is a proposal: look at the pictures. A long skirt, a cloak or hair over the shoulders fools the slices."""
import heapq
from kit import *
from mathutils.bvhtree import BVHTree
c = settings(); mode = REST[0] if REST else 'propose'; P, G, d = sculpt(c); H = P[:, 2].max(); x, y, z = P.T; log('sculpt', len(P))

def centre(q, u, v):
    """Middle of a slice's outline (box middle: point density differs from side to side)."""
    a, b = q @ u, q @ v; return (a.min() + a.max()) / 2, (b.min() + b.max()) / 2
def clusters(v, gap):
    s = np.sort(v); k = np.flatnonzero(np.diff(s) > gap); return np.split(s, k + 1)

def legs():
    o = {}; step = .004 * H; cz = None
    for z0 in np.arange(.60, .40, -.0025) * H: # crotch: going down, where the groove between the legs opens at the front (thighs often touch, so a gap is no sign)
        s_ = abs(z - z0) < step / 2; m_, l_, r_ = y[s_ & (abs(x) < .005 * H)], y[s_ & (abs(x - .040 * H) < .008 * H)], y[s_ & (abs(x + .040 * H) < .008 * H)]
        if len(l_) and len(r_) and (not len(m_) or m_.min() - max(l_.min(), r_.min()) > .016 * H): cz = z0; break
    guess = cz is None or cz > .58 * H; print(f'crotch at {cz if cz else 0:.3f} = {(cz or 0) / H:.3f} of the height' + ('  (hidden by clothes: using .505 of the height)' if guess else '')); cz = .505 * H if guess else cz
    for s, k in (('L', 1), ('R', -1)):
        def at(z0, lo=.0):
            i = (abs(z - z0) < step) & (x * k > lo) & (x * k < .16 * H) & (abs(y - np.median(y[(abs(z - z0) < step) & (abs(x) < .16 * H)])) < .10 * H); a = clusters(x[i] * k, .012 * H); a = max(a, key=lambda c_: c_[-1] - c_[0]); i &= (x * k >= a[0]) & (x * k <= a[-1]); q = P[i]; return np.array([(q[:, 0].min() + q[:, 0].max()) / 2, (q[:, 1].min() + q[:, 1].max()) / 2, z0])
        ankle = at(.070 * H); knee = at(cz * .645); top = at(cz - .012 * H, .001); hip = np.array([top[0] * .97, knee[1] * .4 + .003, cz + .034 * H]); foot = P[(z < .035 * H) & (x * k > 0)]; toe = foot[np.argmin(foot[:, 1])]
        o.update({'thigh' + s: hip, 'shin' + s: knee, 'foot' + s: ankle, 'toe' + s: np.array([ankle[0] + (toe[0] - ankle[0]) * .7, toe[1] * .8 + ankle[1] * .2, .018 * H])})
    return o, cz

def arm(k):
    """Walk from the finger tips to the shoulder, keeping to the middle of each slice."""
    reach = P[(x * k > .11 * H) & (z > .30 * H) & (z < .92 * H)]; tip = reach[np.argmax(reach[:, 0] * k - .35 * reach[:, 2])]; aim = np.array([.075 * H * k, 0, .795 * H]); pos = tip.copy(); path = [tip]; wide = [0]; dr = aim - tip; full = np.linalg.norm(dr); dr = dr / full; st = .008 * H
    for i in range(140):
        nxt = pos + dr * st; q = P[np.linalg.norm(P - nxt, axis=1) < .062 * H]; q = q[abs((q - nxt) @ dr) < st * .7]
        if len(q) < 8: pos = nxt; path.append(pos); wide.append(0); continue
        u = np.cross(dr, [0, 1, 0]); u /= np.linalg.norm(u); v = np.cross(dr, u); g = clusters((q - nxt) @ u, .005 * H); g = min(g, key=lambda s_: 0 if s_[0] <= 0 <= s_[-1] else min(abs(s_[0]), abs(s_[-1]))); q = q[((q - nxt) @ u >= g[0]) & ((q - nxt) @ u <= g[-1])]
        if np.ptp(g) > .085 * H or len(q) < 8: pos = nxt; path.append(pos); wide.append(0); continue # grown together with the body: go straight on
        a, b = centre(q - nxt, u, v); lim = .012 * H; new = nxt + u * np.clip(a, -lim, lim) * .6 + v * np.clip(b, -lim, lim) * .6; r = min(np.ptp(q @ u), np.ptp(q @ v)); step_ = new - pos; dr = dr * .75 + step_ / np.linalg.norm(step_) * .25; want = aim - new; want = want / np.linalg.norm(want); dr = dr * .85 + want * .15; dr /= np.linalg.norm(dr); dr = dr if dr @ want > .88 else want; pos = new; path.append(pos); wide.append(r)
        if np.linalg.norm(aim - pos) < .035 * H: break
    path = np.array(path); wide = np.array(wide); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]; crooked = L[-1] / np.linalg.norm(path[-1] - path[0]) + np.linalg.norm(aim - path[-1]) / H; at = lambda l: np.array([np.interp(l, L, path[:, j]) for j in range(3)])
    lo, hi = .075 * H, .125 * H; i = np.flatnonzero((L > lo) & (L < hi) & (wide > .012 * H)); wr = L[i[np.argmin(wide[i])]] if len(i) else .1 * H # the wrist is the thinnest place there
    wr = np.clip(wr, .085 * H, .112 * H); sl = min(wr + .255 * H, L[-1]); a_ = at(wr); X_ = np.array([.073 * H * k, .004 * H]); up_ = (.255 * H) ** 2 - ((X_ - a_[:2]) ** 2).sum(); sh = np.array([*X_, a_[2] + up_ ** .5 if up_ > 0 else at(sl)[2]]); el = wr + (sl - wr) * .49; # jackets and capes hide the real shoulder: usual width, and the arm's own length for the height
    print(f'arm {"L" if k > 0 else "R"}: tip {tip.round(3)}  wrist {wr / H:.3f} H from the tip, thickness there {np.interp(wr, L, wide):.3f}  shoulder {sh.round(3)}  crookedness {crooked:.3f}'); return sh, at(el), at(wr), tip, crooked

def hand_mesh(wrist, elbow, k):
    ax = wrist - elbow; ax /= np.linalg.norm(ax); q = P - wrist; t = q @ ax; keep = (t > -.004 * H) & (np.linalg.norm(q, axis=1) < .135 * H) & (np.linalg.norm(q - t[:, None] * ax, axis=1) < .07 * H); f = G[keep[G].all(1)]; u, inv = np.unique(f, return_inverse=True); return u, inv.reshape(-1, 3), ax
def dijkstra(n, adj, src):
    dd = np.full(n, np.inf); Q = [(0., int(s)) for s in src]; dd[src] = 0; heapq.heapify(Q)
    while Q:
        l0, i = heapq.heappop(Q)
        if l0 > dd[i]: continue
        for j, l in adj[i]:
            if l0 + l < dd[j]: dd[j] = l0 + l; heapq.heappush(Q, (l0 + l, j))
    return dd
def fingers(wrist, elbow, k):
    """Finger tips are the far ends of the hand's surface; the joints lie on the line through the middle of each finger."""
    u, F, ax = hand_mesh(wrist, elbow, k); Q = P[u]; h = .0011 * H; key = np.unique(((Q - Q.min(0)) / h).astype(int), axis=0, return_inverse=True)[1].ravel(); cnt = np.bincount(key); V = np.stack([np.bincount(key, Q[:, j]) for j in range(3)], 1) / cnt[:, None]; E = edges(key[F]); E = E[E[:, 0] != E[:, 1]]; l = pieces(np.c_[E, E[:, :1]], len(V)); main = np.argmax(np.bincount(l)); on = l == main; adj = [[] for _ in V]
    for (a, b), e in zip(E.tolist(), np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1).tolist()): adj[a].append((b, e)); adj[b].append((a, e))
    t = (V - wrist) @ ax; src = np.flatnonzero(on & (t < .004 * H)); src = src if len(src) else [int(np.argmin(np.where(on, t, 9)))]; dd = dijkstra(len(V), adj, src); dd[~np.isfinite(dd)] = -1; tips = []; left = dd.copy()
    for _ in range(40): # far ends, one after another
        i = int(np.argmax(left))
        if left[i] < .045 * H or len(tips) == 5: break
        near_ = np.array(dijkstra_lim(adj, i, .024 * H)); left[near_] = -1; ring = [j for j in near_ if dd[j] > dd[i] + 1e-9]
        if not ring and all(np.linalg.norm(V[i] - V[j]) > .008 * H for j in tips): tips.append(i)
    if len(tips) < 5: print(f'only {len(tips)} finger tips found: fingers are fused or curled. List HAND yourself (5x4 points, thumb first; a base made from dots prints them)'); return None
    # thumb: its tip is nearest to the wrist along the arm; the others in order across the hand, starting next to the thumb
    T = V[tips]; along = (T - wrist) @ ax; th = int(np.argmin(along)); rest = [i for i in range(5) if i != th]; ce = T[rest].mean(0); far = max(((a, b) for a in rest for b in rest), key=lambda ab: np.linalg.norm(T[ab[0]] - T[ab[1]])); a, b = far if np.linalg.norm(T[far[0]] - T[th]) < np.linalg.norm(T[far[1]] - T[th]) else far[::-1]; dv = T[b] - T[a]; rest.sort(key=lambda i: (T[i] - T[a]) @ dv); out = np.zeros((5, 4, 3))
    tr = BVHTree.FromPolygons(Q.tolist(), F.tolist())
    for n_, i in enumerate([th] + rest):
        s = tips[i]; near_ = dijkstra_dict(adj, s, .075 * H); ids = np.array(list(near_)); q = np.array(list(near_.values())); L = [] # rings around the finger at growing distance from the tip
        for r in np.arange(.006, .074, .002) * H:
            m = ids[abs(q - r) < .0011 * H]; g = V[m]
            if len(g) < 5: break
            ce_ = g.mean(0); rad = np.linalg.norm(g - ce_, axis=1).mean()
            if len(L) > 8 and rad > 1.45 * np.median([l_[4] for l_ in L[3:]]): break # the ring has reached the palm
            L.append((r, *ce_, rad))
        L = np.array(L); base = L[-1, 0]; pt = lambda r: np.array([np.interp(r, L[:, 0], L[:, j]) for j in (1, 2, 3)]); q0 = base * .80; n0 = pt(q0) - pt(base * .35); n0 /= np.linalg.norm(n0) # the last rings lean towards the palm: go straight on to the knuckle instead
        far_ = lambda r: pt(r) if r <= q0 else pt(q0) + n0 * (r - q0); tip = V[s] * .8 + pt(L[0, 0]) * .2; full = base + (.012 if n_ else .008) * H; b0 = far_(full); out[n_] = [b0, far_(full * (.60 if n_ else .62)), far_(full * (.29 if n_ else .33)), tip]; print(f'  finger {n_}: free length {base:.3f}  thickness {2 * np.median(L[:, 4]):.4f}  root {b0.round(3)} tip {tip.round(3)}')
    row = min((out[i, 0] - wrist) @ ax for i in (1, 2, 3, 4)) # the knuckles stand in a row: lengthen the short ones up to it
    for i in (1, 2, 3, 4):
        v = out[i, 0] - out[i, 1]; L_ = np.linalg.norm(v); v /= L_; need = ((out[i, 0] - wrist) @ ax - row - .003 * H) / max(-(v @ ax), .5)
        if need > 0: a, b, e = out[i, 0] + v * need, out[i, 1], out[i, 2]; whole = np.linalg.norm(out[i, 3] - a); d_ = (out[i, 3] - a) / whole; out[i, 0] = a; out[i, 1] = b + v * need * .6; out[i, 2] = e + v * need * .3
    return out
def dijkstra_dict(adj, s, lim):
    dd = {s: 0.}; Q = [(0., s)]
    while Q:
        l0, i = heapq.heappop(Q)
        if l0 > dd[i]: continue
        for j, l in adj[i]:
            if l0 + l < min(lim, dd.get(j, 9e9)): dd[j] = l0 + l; heapq.heappush(Q, (l0 + l, j))
    return dd
def dijkstra_lim(adj, s, lim): return list(dijkstra_dict(adj, s, lim))

BONES = [('hips', 'spine'), ('spine', 'chest'), ('chest', 'neck'), ('neck', 'head'), ('head', 'crown')] + [(a + s, b + s) for s in 'LR' for a, b in (('uarm', 'farm'), ('farm', 'hand'), ('thigh', 'shin'), ('shin', 'foot'), ('foot', 'toe'))]
def full(J):
    """character.py lists centre and left joints; the right side is the mirror unless it is listed too."""
    J = {k: np.array(v, float) for k, v in J.items()}
    for k in list(J):
        if k.endswith('L') and k[:-1] + 'R' not in J: J[k[:-1] + 'R'] = J[k] * [-1, 1, 1]
    return J
def draw(J, FG):
    empty(); o = add('s', mesh('s', P, G)); studio('clay', (.02, .02, .03)); hh = 1100; k = H * 1.04 / hh; rows = []
    def over(im, view, ang):
        cx, cy, cz_, _, _, size, wd, h = view[:8]; s = size / max(wd, h); a = math.radians(ang); im[..., :3] *= .55
        pj = lambda p: np.array([((p[0] - cx) * math.cos(a) + (p[1] - cy) * math.sin(a)) / s + wd / 2, h / 2 - (p[2] - cz_) / s])
        def line(p, q, col):
            p, q = pj(p), pj(q); r = (p + (q - p) * np.linspace(0, 1, int(np.hypot(*(q - p))) + 2)[:, None]).astype(int)
            for dx in (0, 1): ok = (r[:, 0] + dx > 0) & (r[:, 0] + dx < wd) & (r[:, 1] > 0) & (r[:, 1] < h); im[r[ok, 1], r[ok, 0] + dx, :3] = col
        def dot(p, col):
            u, v = pj(p).astype(int)
            if 3 < u < wd - 4 and 3 < v < h - 4: im[v - 3:v + 4, u - 3:u + 4, :3] = col
        for a_, b_ in BONES:
            if a_ in J and b_ in J: line(J[a_], J[b_], (1, .8, .1)); dot(J[a_], (1, .2, .2)); dot(J[b_], (1, .2, .2))
        if FG is not None:
            for s_ in (1, -1):
                for f in FG:
                    for i in range(3): line(f[i] * [s_, 1, 1], f[i + 1] * [s_, 1, 1], (.2, 1, .4)); dot(f[i] * [s_, 1, 1], (0, .8, 1))
        return im
    wd = int(max(np.ptp(x) * 1.06 / k, 420)); v1 = (0, 0, H / 2, 0, 0, max(k * hh, k * wd), wd, hh); v2 = (0, float(np.median(y)), H / 2, 90, 0, k * hh, 560, hh); ims = [over(shot(v1), v1, 0), over(shot(v2), v2, 90)]
    m = J['handL'] * .45 + (FG[2, 3] if FG is not None else J['handL'] + (J['handL'] - J['farmL']) * .6) * .55; vs = [(*m, a_, 0, .13 * H, 548, 548, .5) for a_ in (90, 0)]; hs = [over(shot(v), v, v[3]) for v in vs]; sheet([ims], w('joints_body.png')); sheet([hs], w('joints_hand.png'))

if mode == 'propose':
    J, cz = legs(); sides = {}
    for s, k in (('L', 1), ('R', -1)): sides[s] = arm(k)
    good = min('LR', key=lambda s: sides[s][4]); bad = 'R' if good == 'L' else 'L'; M = np.array([-1, 1, 1])
    if max(np.linalg.norm(sides[good][i] * M - sides[bad][i]) for i in range(3)) > .035 * H: print(f'arm {bad} went astray (a bag, a cloak, hair?): using the mirror of the other one'); sides[bad] = tuple(v * M for v in sides[good][:4])
    for s in 'LR': J['uarm' + s], J['farm' + s], J['hand' + s] = sides[s][:3]
    a = J['uarmL']; b = J['uarmR']; shz = (a[2] + b[2]) / 2; asym = max(abs(J[k + 'L'] - J[k + 'R'] * [-1, 1, 1]).max() for k in ('uarm', 'farm', 'hand', 'thigh', 'shin', 'foot')); print(f'biggest left/right difference of a joint: {asym * 1000:.0f} mm' + ('  -> list the R joints too' if asym > .012 * H else '  -> the left side mirrored is fine'))
    # trunk: heights between crotch and shoulders, depth from the middle of the slices
    up = lambda t: cz + (shz - cz) * t; mid = lambda z0, r=.05: (lambda q: (q.min() + q.max()) / 2)(y[(abs(z - z0) < .004 * H) & (abs(x) < r * H)]); hips, spine, chest, neck = up(.19), up(.40), up(.645), shz + .038 * H
    head = neck + .048 * H; J.update(hips=[0, mid(hips) * .5, hips], spine=[0, mid(spine) * .5, spine], chest=[0, mid(chest) * .5, chest], neck=[0, mid(neck, .03) * .6 + .008 * H, neck], head=[0, mid(neck, .03) * .5 + .008 * H, head], crown=[0, .01 * H, H])
    keep = asym > .012 * H; J = {k: np.array(v, float) for k, v in J.items() if keep or not k.endswith('R')}
    print('JOINTS = dict('); names = list(J)
    for i in range(0, len(names), 3): print('    ' + ', '.join(f'{k}=({J[k][0]:.3f}, {J[k][1]:.3f}, {J[k][2]:.3f})' for k in names[i:i + 3]) + (',' if i + 3 < len(names) else ')'))
    if c.HAND is not None: FG = np.array(c.HAND, float); print('fingers: as listed in HAND')
    else:
        try: FG = fingers(sides['L'][2], sides['L'][1], 1)
        except (ValueError, IndexError, KeyError) as e: FG = None; print(f'the fingers could not be told apart ({e}): list HAND yourself (5x4 points, thumb first)')
    if FG is not None: np.save(w('fingers.npy'), FG)
    log('measured'); draw(full(J), FG)
else:
    J = full(c.JOINTS); FG = np.load(w('fingers.npy')) if os.path.exists(w('fingers.npy')) else None
    if c.HAND is not None: FG = np.array(c.HAND, float)
    draw(J, FG)
log('done')
