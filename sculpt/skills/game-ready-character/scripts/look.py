"""Pictures to decide from.
  look.py -- <char> <work> survey                       first look: all sides, shape only, face, hands, feet + facts
  look.py -- <char> <work> face                         face in drawing space with a pixel grid, plus zooms of eyes, brows and mouth.
                                                        Outlines already listed in character.py are drawn on top, so tracing checks itself.
  look.py -- <char> <work> view <what> <mode> <name> <grid 0|1> x,y,z,angle,elevation,metres,width,height ...
        what = sculpt | light (reduced mesh with the painted texture, or a .png/.npy path) | <file.blend>;  mode = flat | studio | clay"""
from kit import *
c = settings(); what = REST[0] if REST else 'survey'

def put_sculpt(mode='flat'):
    empty(); P, G, d = sculpt(c); o = add('sculpt', mesh('sculpt', P, G, corner_uv(d), d['mat'])); dress(o, colors=__import__('json').load(open(w('materials.json')))['materials']); studio(mode); return P, G, d, o
def label(img, view, step):
    x, y, z, ang, el, size, wd, h = view[:8]; k = size / max(wd, h); a = math.radians(ang); mid = x * math.cos(a) + y * math.sin(a); s = 1
    if abs(math.cos(a)) > .7: s = math.copysign(1, math.cos(a)); lo, hi = mid - k * wd / 2, mid + k * wd / 2; grid(img, lo * s, hi * s, z + k * h / 2, z - k * h / 2, step) # x across
    else: s = math.copysign(1, math.sin(a)); lo, hi = mid - k * wd / 2, mid + k * wd / 2; grid(img, lo * s, hi * s, z + k * h / 2, z - k * h / 2, step) # y across
    return img
def outline(img, pts, u0, v0, k, col, closed=True, dots=True):
    pts = np.array(pts, float); q = np.vstack([pts, pts[:1]]) if closed else pts; h, wd = img.shape[:2]
    for a, b in zip(q[:-1], q[1:]):
        n = int(np.hypot(*(b - a)) * k) + 2; t = np.linspace(0, 1, n)[:, None]; r = ((a + (b - a) * t - [u0, v0]) * k).astype(int); ok = (r[:, 0] >= 0) & (r[:, 0] < wd) & (r[:, 1] >= 0) & (r[:, 1] < h); img[r[ok, 1], r[ok, 0], :3] = col
    if dots:
        for a in pts:
            r = ((a - [u0, v0]) * k).astype(int)
            if 1 < r[0] < wd - 2 and 1 < r[1] < h - 2: img[r[1] - 1:r[1] + 2, r[0] - 1:r[0] + 2, :3] = col

if what == 'survey':
    P, G, d, o = put_sculpt(); H = P[:, 2].max(); wide = max(np.ptp(P[:, 0]), .42 * H) * 1.05; cx, cy = P[:, 0].min() + np.ptp(P[:, 0]) / 2, np.median(P[:, 1]); hh = 1000; k = H * 1.04 / hh; wd = lambda a: int(min(a / k, 1100))
    four = lambda: [label(shot((cx, cy, H / 2, a, 0, H * 1.04 if wd(wide) <= hh else k * wd(wide), wd(wide) if a in (0, 180) else 560, hh)), (cx, cy, H / 2, a, 0, max(k * hh, k * (wd(wide) if a in (0, 180) else 560)), wd(wide) if a in (0, 180) else 560, hh), .1) for a in (0, 90, 180)]
    a = four(); studio('clay'); b = [shot((cx, cy, H / 2, x_, 0, max(k * hh, k * wd(wide)), wd(wide), hh)) for x_ in (0, 180)]; sheet([a], w('survey_body.png')); sheet([b], w('survey_clay.png'))
    # head: the top seventh; hands: the ends of the arms
    hz = H * .90; studio('flat'); s_ = H * .20; hv = [(0, 0, hz, a_, 0, s_, 640, 640) for a_ in (0, 40, 90, -90)]; fl = [label(shot(v), v, .02) for v in hv[:1]] + [shot(v) for v in hv[1:]]; studio('clay'); sheet([fl[:2], fl[2:], [shot(v) for v in hv[:2]]], w('survey_head.png'))
    studio('studio'); hands = []
    for s in (1, -1):
        i = np.argmax(P[:, 0] * s * (P[:, 2] < .92 * H)); q = P[np.linalg.norm(P - P[i], axis=1) < .11 * H]; m = q.mean(0); hands.append([shot((*m, a_, 0, .13 * H, 420, 420, .5)) for a_ in ((90, 0, 180) if s > 0 else (-90, 0, 180))])
    sheet(hands, w('survey_hands.png'))
    # facts
    from mathutils.kdtree import KDTree
    r = np.random.default_rng(1).choice(len(P), min(len(P), 40000), replace=False); kd = KDTree(len(r))
    for i, q in enumerate(P[r]): kd.insert(q, i)
    kd.balance(); q = P[r[:6000]] * [-1, 1, 1]; e = np.array([kd.find(v)[2] for v in q]) * 1000; print(f'height {H:.3f} m  (set HEIGHT or SCALE)  x {P[:, 0].min():.3f}..{P[:, 0].max():.3f}  y {P[:, 1].min():.3f}..{P[:, 1].max():.3f}'); print(f'left/right difference mm: median {np.median(e):.1f}  90% {np.percentile(e, 90):.1f}  max {e.max():.1f}  highest 5% around z {np.sort(q[e > np.percentile(e, 95), 2])[::60].round(2)}')
    l = pieces(G, len(P)); u, n_ = np.unique(l[G[:, 0]], return_counts=True); big = np.argsort(-n_)[:14]; lab = l
    for j in big: v = P[lab == u[j]]; print(f'  piece {n_[j]:8d} tris  x {v[:, 0].min():.3f}..{v[:, 0].max():.3f}  y {v[:, 1].min():.3f}..{v[:, 1].max():.3f}  z {v[:, 2].min():.3f}..{v[:, 2].max():.3f}')
    print(f'  and {max(len(u) - 14, 0)} smaller ones'); log('survey done')

elif what == 'face':
    P, G, d, o = put_sculpt('flat'); sp = Space(c); eyes, brows, lips = c.EYES, c.BROWS, c.LIPS
    def crop(u0, v0, u1, v1, k, step, name, mode='flat'):
        studio(mode); wd, h = int((u1 - u0) * k), int((v1 - v0) * k); y = P[(abs(P[:, 0]) < .03) & (abs(P[:, 2] - sp.z0) < .05), 1].min(); im = shot((sp.x((u0 + u1) / 2), y, sp.z((v0 + v1) / 2), 0, 0, max(u1 - u0, v1 - v0) * sp.px, wd, h, .5)); raw = im.copy(); grid(im, u0, u1, v0, v1, step, 0, (0, .75, 1))
        for e in eyes:
            for key, col in (('top', (1, 0, 0)), ('out', (1, .5, 0)), ('lid', (0, 1, 0)), ('low', (0, .6, 0)), ('bed', (1, 1, 0))):
                if key in e: outline(im, e[key], u0, v0, k, col, False)
            a, b, ra, rb = e['iris']; outline(im, [(a + ra * np.cos(t), b + rb * np.sin(t)) for t in np.linspace(0, 6.283, 40)], u0, v0, k, (1, 0, 1), True, False)
        for L in brows: outline(im, L, u0, v0, k, (1, 0, 0))
        if lips: outline(im, lips['top'], u0, v0, k, (1, 0, 0), False); outline(im, lips['bottom'], u0, v0, k, (1, .5, 0), False); outline(im, lips['line'], u0, v0, k, (0, 1, 0), False)
        return raw, im
    n = int(2 * sp.u0); raw, im = crop(0, 0, n, n, 1, 100, 'face'); clay = crop(0, 0, n, n, 1, 100, 'clay', 'clay')[0]; sheet([[im, clay]], w('face_all.png')); m = sp.u0
    # zooms: from the outlines when there are some, else where eyes usually are; FACE={'zoom': [(u0,v0,u1,v1), ...]} overrides
    z = (c.FACE or {}).get('zoom') or [(m - 420, 180, m - 60, 460), (m + 60, 180, m + 420, 460), (m - 200, 620, m + 200, 820)]
    for i, (a, b, a1, b1) in enumerate(z): k = min(1000 / (a1 - a), 3); r_, g_ = crop(a, b, a1, b1, k, 20, f'z{i}'); sheet([[r_, g_]], w(f'face_zoom{i}.png'))
    log('face done')

elif what == 'view':
    src, mode, name, g_ = REST[1:5]; vs = [tuple(float(k) for k in v.split(',')) for v in REST[5:]]
    if src == 'sculpt': put_sculpt(mode)
    elif src.endswith('.blend'): bpy.ops.wm.open_mainfile(filepath=src, use_scripts=False); studio(mode)
    else:
        tex = w('paint.png') if src == 'light' else src; bpy.ops.wm.open_mainfile(filepath=w('low.blend'))
        if tex.endswith('.npy'): a = np.load(tex).astype(np.float32); hit = a[..., 0] >= 0; save(dilate(a, hit, 12), tex[:-4] + '_seen.png'); tex = tex[:-4] + '_seen.png'
        dress(bpy.data.objects['low'], tex); studio(mode)
    ims = [shot(v) for v in vs]
    if g_ == '1': ims = [label(im, v, max(round(v[5] / 10, 2), .01)) for im, v in zip(ims, vs)]
    sheet([ims[i:i + 3] for i in range(0, len(ims), 3)], w(name + '.png'))
