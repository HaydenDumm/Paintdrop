"""What the parts of a dot-built base ARE: labels, eyes and lips as shape, the check of the body's features, and the clean-up settings that follow from them. Used by dots.py."""
import json, re
from kit import *
import dotkit as dk

# ---------------------------------------------------------------- what is what
KINDS = [('hair', r'hair|lock|fringe|bang|ponytail|braid|strand|ahoge'), ('eye', r'^eyeball|^iris'), ('gem', r'gem|jewel|crystal|pearl|inset'), ('metal', r'metal|buckle|button|ring(?!let)|clasp|earring|brooch|chain|star|stud|rivet|pin\b|pins\b|zip|crown|armou?r|blade'), ('leather', r'leather|boot|shoe|sole|heel|belt|strap|satchel|bag|holster|harness|corset'), ('cloth', r'shirt|jacket|scarf|skirt|dress|trouser|pants|stocking|sock|sleeve|cuff|collar|lapel|glove|ribbon|cape|cloak|hem|trim|waistband|ruffle|tie|top|panty|leotard|suit|sash|wing')]
def skinlike(col):
    r, g, b = col; return r > .22 and r > g > b * .82 and .06 < (r - b) / max(r, 1e-3) < .72 and (r - g) / max(r, 1e-3) < .48
def kind_of(p, col):
    """Material of a part: its "is" if given, else read from its name, else from its colour."""
    if p.get('is'): return p['is']
    if p['group'] in ('body', 'hands') and col is not None: return 'skin' if skinlike(col) else 'cloth'
    for nm in (p['group'].lower(), p['name'].lower()): # the group speaks first: a hair clip in the group metal is metal
        for k, r in KINDS:
            if re.search(r, nm): return k
    return 'skin' if col is not None and skinlike(col) else 'cloth'

# ---------------------------------------------------------------- drawing-space helpers
def smooth_line(pts, k=10, closed=False):
    P = np.array(pts, float); N = len(P); o = []
    for j in range(N if closed else N - 1): a, b, d, e = (P[(j + s) % N] if closed else P[min(max(j + s, 0), N - 1)] for s in (-1, 0, 1, 2)); s = np.linspace(0, 1, k, endpoint=False)[:, None]; o.append(.5 * (2 * b + (d - a) * s + (2 * a - 5 * b + 4 * d - e) * s ** 2 + (3 * b - a - 3 * d + e) * s ** 3))
    o = np.concatenate(o); return o if closed else np.vstack([o, P[-1]])
def path(*parts): return np.vstack([smooth_line(k) if len(k) > 2 else np.array(k, float) for k in parts])
def line_dist(Q, L, closed=False):
    best = np.full(len(Q), 1e9); at = np.zeros(len(Q)); B = np.roll(L, -1, 0) if closed else L[1:]; N = len(B)
    for j in range(N): d = B[j] - L[j]; s = np.clip((Q - L[j]) @ d / max(d @ d, 1e-9), 0, 1); e = np.hypot(*(Q - L[j] - s[:, None] * d).T); m = e < best; best[m] = e[m]; at[m] = (j + s[m]) / N
    return best, at
def signed(Q, L):
    """Distance to a closed outline, negative inside."""
    r = np.zeros(len(Q), bool); j = len(L) - 1
    for k in range(len(L)): (xi, yi), (xj, yj) = L[k], L[j]; r ^= ((yi > Q[:, 1]) != (yj > Q[:, 1])) & (Q[:, 0] < (xj - xi) * (Q[:, 1] - yi) / (yj - yi + 1e-12) + xi); j = k
    d = line_dist(Q, L, True)[0]; return np.where(r, -d, d)

# ---------------------------------------------------------------- finer triangles where it counts
def refine(P, T, on, *per_point):
    """Splits every triangle side whose two ends are in the mask, without cracks. Returns points, triangles, the mask and further per-point arrays."""
    E = np.sort(np.stack([T, np.roll(T, -1, 1)], 2).reshape(-1, 2), 1); key = E[:, 0].astype(np.int64) * len(P) + E[:, 1]; cut = on[E].all(1); u, inv = np.unique(key[cut], return_inverse=True); mid = np.full(len(key), -1); mid[cut] = inv + len(P); M = mid.reshape(-1, 3); a, b = u // len(P), u % len(P); out = [T[(M < 0).all(1)]]; src = [np.flatnonzero((M < 0).all(1))]
    for turn in range(3): # one side cut
        t, m = np.roll(T, -turn, 1), np.roll(M, -turn, 1); k = (m[:, 0] >= 0) & (m[:, 1] < 0) & (m[:, 2] < 0); t, m, i = t[k], m[k], np.flatnonzero(k); out += [np.c_[t[:, 0], m[:, 0], t[:, 2]], np.c_[m[:, 0], t[:, 1], t[:, 2]]]; src += [i, i]
        t, m = np.roll(T, -turn, 1), np.roll(M, -turn, 1); k = (m[:, 0] >= 0) & (m[:, 1] >= 0) & (m[:, 2] < 0); t, m, i = t[k], m[k], np.flatnonzero(k); out += [np.c_[m[:, 0], t[:, 1], m[:, 1]], np.c_[t[:, 0], m[:, 0], m[:, 1]], np.c_[t[:, 0], m[:, 1], t[:, 2]]]; src += [i, i, i]
    k = (M >= 0).all(1); t, m, i = T[k], M[k], np.flatnonzero(k); out += [np.c_[t[:, 0], m[:, 0], m[:, 2]], np.c_[m[:, 0], t[:, 1], m[:, 1]], np.c_[m[:, 2], m[:, 1], t[:, 2]], m]; src += [i] * 4
    return np.concatenate([P, (P[a] + P[b]) / 2]), np.concatenate(out), np.concatenate([on, np.ones(len(u), bool)]), np.concatenate(src), [np.concatenate([q, q[a]]) for q in per_point]
def carve_face(P, head, f):
    """Eyes, brows and lips as shape, exactly under their outlines (canvas units): the opening lies back and the ball bulges in it, the lash line and the brow stand out, the lips are two rolls with a crease between."""
    x, d, y = P.T; n = np.flatnonzero(head & (d < np.median(d[head]))); Q = np.c_[x[n], y[n]]; o = np.zeros(len(n)); k = f.get('relief', 1.); done = []
    for e in f.get('eyes', ()):
        op = signed(Q, path(e['lid'], e['bed'], e['low'])); al = signed(Q, path(e['top'], e['out'], [e['out'][-1], e['bed'][-1]], e['bed'][::-1])); cx, cy = np.mean(e['lid'] + e['bed'], 0); rx, ry = np.ptp(np.array(e['lid'] + e['bed']), axis=0) / 2 + .5; ins = ss(.5, -1., op); o += k * ins * (1.7 - 1.9 * np.clip(1 - ((Q[:, 0] - cx) / rx) ** 2 - ((Q[:, 1] - cy) / ry) ** 2 * .5, 0, 1)); o -= k * .8 * ss(.5, -.6, al) * (1 - ins); crease = line_dist(Q, smooth_line(np.array(e['top'], float) - [0, 2.2]))[0]; o += k * .5 * np.exp(-(crease / .8) ** 2); done.append('eye')
    for b in f.get('brows', ()): o -= k * .6 * ss(1., -1., signed(Q, smooth_line(b, closed=True))); done.append('brow')
    L = f.get('lips')
    if L: ln = np.array(L['line'], float); s = signed(Q, path(L['top'], L['bottom'])); below = Q[:, 1] > np.interp(Q[:, 0], ln[:, 0], ln[:, 1]); dl = line_dist(Q, smooth_line(L['line']))[0]; h = np.minimum(-s, dl * .9); o -= k * np.where(s < 0, np.sqrt(np.clip(h / 2.2, 0, 1)) * np.where(below, 1.15, .95), 0); o += k * .8 * np.exp(-(dl / .55) ** 2); done.append('lips'); m = ln[:, 0].mean(); b_ = np.array(L['bottom'])[:, 1].max(); o += k * .7 * np.exp(-((Q[:, 0] - m) / 7) ** 2 - ((Q[:, 1] - b_ - 2.4) / 1.6) ** 2)
    P[n, 1] += o; print('  face: ' + ', '.join(f'{done.count(q)} {q}' for q in dict.fromkeys(done)) + ' given their shape'); return P

# ---------------------------------------------------------------- is everything there, and round where it should be?
def check(D, parts, X, T, lab, names, W, grp_names, who):
    """Measures the finished base (canvas units) against what a body has. Prints one line per feature: good, WEAK or MISSING. Returns the number of problems."""
    S = D['height'] / 1000; P = np.c_[X[:, 0] / S, X[:, 1] / S, 1000 - X[:, 2] / S]; f = D.get('face') or {}; B = D.get('body') or {}; bad = []; ok = lambda n, t: print(f'  good     {n}: {t}'); no = lambda n, t, w_='WEAK': (bad.append(n), print(f'  {w_:8s} {n}: {t}')); vl = np.zeros(len(P), int); vl[T.ravel()] = np.repeat(lab, 3); base = lambda i: names[i].rstrip("'").split('.')[0]; is_ = np.array([W[i] for i in range(len(names))]); tight = {p['group'] for p in parts if p['group'] in D.get('tight', ['body']) or ('tight' not in D and re.search('trouser|pants|legging|stocking|tights|shirt|leotard|suit|glove|top|skin', p['group']))}; solid = np.isin(vl, [i for i, p in enumerate(parts) if p['group'] in tight and is_[i] not in ('hair', 'metal', 'gem')]); onhead = np.isin(vl, [i for i in range(len(names)) if base(i) == f.get('on', 'head')])
    # --- the face
    if not f: no('face', 'no "face" entry', 'MISSING')
    else:
        front = lambda x, y, r=1.3: (lambda m: P[m, 1].min() if m.any() else np.nan)(onhead & (np.abs(P[:, 0] - x) < r) & (np.abs(P[:, 2] - y) < r)); ex, ey = f['eye'][:2]; nx, ny = f['nose'][:2]; mx, my = (f['mouth'] if len(f['mouth']) > 1 else [0, f['mouth'][0]])[:2]; cx, cy = (f['chin'] if len(f['chin']) > 1 else [0, f['chin'][0]])[:2]; nose, cheek, eye, bridge, lip = front(nx, ny), (front(nx + 11, ny) + front(nx - 11, ny)) / 2, front(ex, ey), front(nx, ey), front(mx, my - 1.5, 2); under = front(mx, (my + cy) / 2 - 1, 1.5)
        v = cheek - nose; (ok if v > 5 else no)('nose', f'tip {v:.1f} units in front of the cheeks' + ('' if v > 5 else ' (a nose needs 6-14)')); v = eye - bridge; (ok if v > 2.5 else no)('eye sockets', f'eye {v:.1f} units behind the bridge of the nose' + ('' if v > 2.5 else ' (4-10 is usual)')); v = under - lip; (ok if v > .7 else no)('lips', f'{v:.1f} units in front of the dent below them' + ('' if v > .7 else ' (1-3 is usual)'))
        for k, n in (('eyes', 2), ('brows', 2)): (ok if len(f.get(k, ())) >= n else no)(k, f'{len(f.get(k, ()))} outlines' + ('' if len(f.get(k, ())) >= n else ': trace them, they give shape, clean paint and expressions'), *(() if len(f.get(k, ())) >= n else ('MISSING',)))
        ok('mouth', 'outline and lip line') if f.get('lips') else no('mouth', 'no "lips" outline: trace top, bottom and line', 'MISSING')
    # --- hands: five free fingers each
    fing = {}
    for i, p in enumerate(parts):
        if '_pts' in p: fing.setdefault(np.sign(np.mean(p['_pts'], 0)[0]), []).append(np.array(p['_pts']))
    if not fing: no('hands', 'no part of the kind hand', 'MISSING')
    for s, q in sorted(fing.items(), reverse=True):
        n = 'left hand' if s > 0 else 'right hand'; mids = [(a[-1] + a[-2]) / 2 for a in q]; gap = min(np.linalg.norm(a - b) for i, a in enumerate(mids) for b in mids[:i]); (ok if len(q) == 5 and gap > 4 else no)(n, f'{len(q)} fingers, the closest two {gap:.1f} units apart at the tips')
    # --- limbs: the width along each bone, from the tight surface
    def width(a, b, t, r):
        a, b = np.array(a, float)[[0, 2, 1]], np.array(b, float)[[0, 2, 1]]; v = b - a; L = np.linalg.norm(v); v /= L; q = P - a; h = q @ v; e = q - h[:, None] * v; rr = np.linalg.norm(e, axis=1); m = solid & (np.abs(h - t * L) < max(.025 * L, 2.)) & (rr < r); g = np.degrees(np.arctan2(*(e[m] @ np.linalg.svd(v[None])[2][1:].T).T)) // 20
        return np.mean([np.median(rr[m][g == k]) for k in np.unique(g)]) if len(np.unique(g)) > 11 else np.nan
    def limb(n, a, b, r, t0, t1, want, words):
        if a not in B or b not in B: return no(n, f'"body" lacks {a} or {b}', 'MISSING')
        w_ = np.array([width(B[a], B[b], t, r) for t in np.linspace(.05, .95, 19)]); t = np.linspace(.05, .95, 19); k = (t >= t0) & (t <= t1)
        if np.isnan(w_[k]).all() or np.isnan(w_).mean() > .6: return ok(n, 'hidden under loose clothes, not measurable')
        i = np.flatnonzero(k)[np.nanargmax(w_[k])]; lo = np.nanmin(w_[i:]); v = w_[i] / lo; (ok if v > want else no)(n, f'fullest at {t[i] * 100:.0f}% with half width {w_[i]:.1f}, thinnest below it {lo:.1f}: {v:.2f} times' + ('' if v > want else f' (at least {want} is usual; {words})'))
    limb('upper arm', 'shoulder', 'elbow', 40, .1, .7, 1.12, 'add a ball for biceps and shoulder'); limb('forearm', 'elbow', 'wrist', 34, .05, .5, 1.25, 'fuller below the elbow, thin at the wrist'); limb('thigh', 'hip', 'knee', 75, .1, .5, 1.3, 'fuller at the top, thin above the knee'); limb('calf', 'knee', 'ankle', 50, .1, .55, 1.25, 'a ball for the calf in the upper third, at the back')
    # --- trunk
    def depth(x, y, side, r=3): m = solid & (np.abs(np.abs(P[:, 0]) - x) < r) & (np.abs(P[:, 2] - y) < r); return (P[m, 1].max() if side > 0 else P[m, 1].min()) if m.any() else np.nan
    if 'breast' in B:
        x, y = B['breast'][:2]; r = B['breast'][3] if len(B['breast']) > 3 else 20; v = depth(x, y + r * 1.35, -1) - depth(x, y, -1); u = depth(x, y - r * 1.5, -1) - depth(x, y, -1); (ok if not v < .22 * r else no)('chest', f'stands {v:.1f} units in front of the ribs below' + ('' if np.isnan(u) else f' and {u:.1f} in front of the collarbone') + ('' if not v < .22 * r else ': flat; use a ball for each side'))
    else: no('chest', '"body" lacks breast [x, y, d, radius] (a male chest too: the middle of the pectoral)', 'MISSING')
    if 'seat' in B:
        x, y = B['seat'][:2]; r = B['seat'][3] if len(B['seat']) > 3 else 32; v = depth(x, y, 1) - depth(x, y + r * 1.5, 1); u = depth(x, y, 1) - depth(min(x, 20), y - r * 2.2, 1); g = depth(x, y, 1) - depth(0, y + r * .3, 1, 2.); fine_ = v > .12 * r and (np.isnan(u) or u > .2 * r); (ok if fine_ else no)('seat', f'{v:.1f} units behind the thighs, ' + ('' if np.isnan(u) else f'{u:.1f} behind the small of the back, ') + f'cleft {g:.1f}' + ('' if fine_ else ': flat; use a ball for each side'))
    else: no('seat', '"body" lacks seat [x, y, d, radius]', 'MISSING')
    if 'waist' in B and 'hip' in B:
        def wide(y): m = solid & (np.abs(P[:, 2] - y) < 3) & (np.abs(P[:, 0]) < 130); q = np.sort(P[m, 0]); k = np.flatnonzero(np.diff(q) > 6); s = np.split(q, k + 1); c = min(s, key=lambda a: abs(a.mean())); return np.ptp(c)
        a, b = wide(B['waist'][0]), wide(B['hip'][1]); print(f'  measured waist {a:.0f}, hips {b:.0f} units wide: {b / a:.2f}')
    # --- separate things
    small = [i for i in range(len(names)) if not parts[i].get('cut') and is_[i] in ('metal', 'gem') or re.search('earring|scarf|glove|belt', names[i])]
    for i in small:
        m = lab == i; n = int(m.sum())
        if n < 20: no(names[i], 'swallowed by what lies around it: move it outwards or make it thicker' if n else 'nothing of it is left: too thin for the grid (coarse groups of a quick or only= build?), or completely inside other parts', 'MISSING' if not n else 'WEAK')
    for g in dict.fromkeys(p['group'] for p in parts if not p.get('cut')):
        ks = {W[i] for i, p in enumerate(parts) if p['group'] == g and not p.get('cut')}
        if 'hair' in ks and len(ks) > 1: no(f'group {g}', f'mixes hair with {", ".join(sorted(ks - {"hair"}))}: different things need groups of their own')
    if D.get('inventory'):
        have = ' '.join(names).lower() + ' ' + ' '.join(k for k in f) + ' ' + ' '.join(B); miss = [q for q in D['inventory'] if q.lower() not in have]; (ok if not miss else no)('inventory', 'everything listed has a part' if not miss else 'no part for: ' + ', '.join(miss))
    print(f'  {len(bad)} to look at' + (': ' + ', '.join(bad) if bad else '')); return bad

def look_of(c, f):
    """The colours of irises, brows and lips as the front picture has them, for the face that is drawn anew in the clean-up."""
    out = {}; X, Y = np.meshgrid(np.arange(-60, 60, .25), np.arange(40, 180, .25)); I = c.at(c.img, X.ravel(), Y.ravel()).reshape(*X.shape, 3); ok = c.at(c.mask.astype(np.float32), X.ravel(), Y.ravel()).reshape(X.shape) > .5; lum = I @ np.array([.3, .59, .11]); sat = I.max(2) - I.min(2); t3 = lambda v: [round(float(np.clip(q, 0, 1)), 3) for q in v]
    def inside(P): P = np.asarray(P, float); return (dk.polydist(P, X[0], Y[:, 0]).T < -.2) & ok
    m = np.zeros(X.shape, bool)
    for e in f.get('eyes', []): u, v, a, b = e['iris']; r = np.hypot((X - u) / a, (Y - v) / b); m |= (r < .92) & (r > .38) & inside(e['lid'] + e['bed'] + e['low'])
    if m.sum() > 60: # neither lash and pupil nor gleam: the coloured middle
        q, l = I[m], lum[m]; k = (l >= np.percentile(l, 25)) & (l <= np.percentile(l, 92)); mid = np.median(q[k][sat[m][k] >= np.median(sat[m][k])], 0); hi = mid + (1 - mid) * .12; hi = hi / hi.max() * min(1., hi.max() * 1.35); out.update(iris_mid=t3(mid * 1.12), iris_top=t3(mid * .5), iris_low=t3(hi + (1 - hi) * .25), pupil=t3(mid * .22), ring=t3(mid * .4))
    b = [inside(q) for q in f.get('brows', [])]
    if b and np.any(b): out['brow'] = t3(np.median(I[np.any(b, 0)], 0))
    L = f.get('lips')
    if L:
        up, lo = inside(L['top'] + L['line'][::-1]), inside(L['line'] + L['bottom'])
        if up.sum() > 20 and lo.sum() > 20: u, l = np.median(I[up], 0), np.median(I[lo], 0); out.update(lip_up=t3(u), lip_low=t3(l), lip_glow=t3(l + (1 - l) * .45), lip_line=t3(np.minimum(u, l) * .45))
    return out
# ---------------------------------------------------------------- settings for the clean-up
def draft(path_, D, parts, X, names, W, zmin, HAND):
    """character.py and paint.py for the following stages, as far as the dots already say it."""
    S = D['height'] / 1000; f = D.get('face') or {}; B = D.get('body') or {}; px, u0, v0 = .0001727, 550, 500; Z = lambda y: (1000 - y) * S - zmin; ny = (f.get('nose') or [0, 115])[1]; z0 = round(Z(ny) + .014, 4); uv = lambda q: '[' + ', '.join('(%.0f, %.0f)' % (a[0] * S / px + u0, v0 - (Z(a[1]) - z0) / px) for a in q) + ']'; v3 = lambda q: '(%.4f, %.4f, %.4f)' % (q[0] * S, (q[2] if len(q) > 2 else 0) * S, Z(q[1])); o = ['"""Settings of one character, first draft written by dots.py from the dots. Lengths in metres: z up, facing -y, feet on z = 0, her left hand at +x.', 'JOINTS: run the stage first and paste what it prints."""', 'import numpy as np', 'from kit import ss', f"NAME, ART, SOURCE = {os.path.basename(CHAR)!r}, '.', 'base.glb'", f"SCALE, TRIS = 1., {int(D.get('target',120000))}", f"PREFERRED = {int(D.get('preferred',100000))}" , f"BUDGET = {int(D.get('budget',150000))}", f"PAINTERLY = {D.get('PAINTERLY',dict(strength=1.,quiet=[]))!r}", f'SPACE = dict(px={px}, u0={u0}, v0={v0}, z0={z0})']
    ch = (f.get('chin') or [0, 141])[1]; ex, ey, ew, eh = f.get('eye', [18, 95, 9, 5]); o.append(f'FACE = dict(half={(ex + ew * 1.9) * S:.3f}, low={Z(ch) - .012:.3f}, high={Z(ey - 9 * eh):.3f}, back=-.03)')
    if f.get('eyes'): o.append('EYES = [' + ',\n        '.join('dict(' + ', '.join(f'{k}={uv(e[k])}' for k in ('top', 'lid', 'out', 'low', 'bed')) + ', iris=(%.0f, %.0f, %.0f, %.0f))' % (e['iris'][0] * S / px + u0, v0 - (Z(e['iris'][1]) - z0) / px, e['iris'][2] * S / px, e['iris'][3] * S / px) for e in sorted(f['eyes'], key=lambda e: e['iris'][0])) + ']')
    if f.get('brows'): o.append('BROWS = [' + ', '.join(uv(b) for b in sorted(f['brows'], key=lambda b: np.mean(b, 0)[0])) + ']')
    if f.get('lips'): o.append('LIPS = dict(' + ', '.join(f'{k}={uv(f["lips"][k])}' for k in ('top', 'bottom', 'line')) + ')')
    if f.get('look'): o.append(f'LOOK = dict({", ".join(f"{k}={tuple(v) if isinstance(v, list) else v}" for k, v in f["look"].items())})')
    j = {'hip': 'thighL', 'knee': 'shinL', 'ankle': 'footL', 'toe': 'toeL', 'shoulder': 'uarmL', 'elbow': 'farmL', 'wrist': 'handL'}; o.append('# joints as the dots have them, to compare with what the stage first measures: ' + ', '.join(f'{j[k]}={v3(B[k])}' for k in j if k in B)); shoulder = v3(B['shoulder']) if 'shoulder' in B else None
    jig = []
    if 'breast' in B and D.get('jiggle', True): x, y, d = B['breast'][:3]; r = (B['breast'][3] if len(B['breast']) > 3 else 20) * S; jig.append(f"dict(name='breast', parent='chest', root=({x * S * .88:.3f}, {d * S + r * 1.6:.3f}, {Z(y) + .02:.3f}), mass={v3([x, y, d])}, at={v3([x, y, d])}, size=({r * 1.6:.3f}, {r * 1.9:.3f}, {r * 1.8:.3f}), ramp=({d * S + r * 1.4:.3f}, {d * S + r * .5:.3f}), top={Z(y) + r * 2.2:.3f}, peak=.75, freq=3.3, damp=.28, limit=.015, swing=.50)")
    if 'seat' in B and D.get('jiggle', True): x, y, d = B['seat'][:3]; r = (B['seat'][3] if len(B['seat']) > 3 else 32) * S; jig.append(f"dict(name='butt', parent='h_thigh', root=({x * S:.3f}, {d * S - r:.3f}, {Z(y) + .01:.3f}), mass={v3([x, y, d])}, at={v3([x, y, d])}, size=({r * 1.5:.3f}, {r * 1.6:.3f}, {r * 1.6:.3f}), ramp=({d * S - r * 1.1:.3f}, {d * S - r * .3:.3f}), apart=True, peak=.70, freq=3.8, damp=.32, limit=.013, swing=.40)")
    o.append('JIGGLES = [' + ',\n           '.join(jig) + ']'); ear = []
    for i, p in enumerate(parts): # things that hang from the ears swing
        if re.search('earring', names[i]) and not p.get('cut') and not re.search('hook|stud', names[i]):
            lo, hi = dk.reach(p, parts); lo, hi = lo + dk.MARGIN, hi - dk.MARGIN; ear.append((np.sign((lo[0] + hi[0]) / 2), lo, hi))
    for s in sorted({e[0] for e in ear}): q = [e for e in ear if e[0] == s]; lo, hi = np.min([e[1] for e in q], 0), np.max([e[2] for e in q], 0); m = (lo + hi) / 2; b = [v * S for v in (lo[0] - 1.5, hi[0] + 1.5, lo[1] - 1.5, hi[1] + 1.5)]; z = sorted((Z(lo[2] - 1), Z(hi[2] + 1))); n = 'L' if s > 0 else 'R'; o.append(f"_ear{n} = lambda x, y, z, vm: (x > {b[0]:.4f}) & (x < {b[1]:.4f}) & (y > {b[2]:.4f}) & (y < {b[3]:.4f}) & (z > {z[0]:.4f}) & (z < {z[1]:.4f}) & (vm[:, 1] < .4) & (vm[:, 0] < .5)"); ear.append((s, m, z)) if False else None; o.append(f"_top{n}, _end{n} = {v3([m[0], lo[2], m[1]])}, {v3([m[0], hi[2], m[1]])}")
    sd = sorted({e[0] for e in ear}, reverse=True); o.append('DANGLERS = [' + ', '.join(f"dict(name='ear{n}', top=_top{n}, end=_end{n}, select=_ear{n}, fade=.004)" for n in ('L' if s > 0 else 'R' for s in sd)) + ']'); o.append('STRANDS, PROPS, EXTRA_BONES, INFO, PITS, DETAIL = [], [], [], dict(), [], []     # STRANDS: the stage tips lists the free locks'); o.append(HAND) if HAND else None; o.append('# JOINTS = dict(...)')
    if shoulder: o += ['if "JOINTS" in globals(): # sleeves hide the shoulders from the measuring: the dots know them better. A raised or turned arm keeps what was measured', f'    for _s, _m in (("uarmL", 1), ("uarmR", -1)):', f'        _p = np.array({shoulder}) * (_m, 1, 1)', '        if _s not in JOINTS or np.linalg.norm(np.array(JOINTS[_s]) - _p) < .08: JOINTS[_s] = tuple(float(v) for v in _p)']
    open(path_, 'w', encoding='utf-8').write('\n'.join(o) + '\n')
PAINT = '''"""Paint repair for a base made from dots: every texel knows which part it belongs to, so nothing has to be guessed from colours.
of('hair'), of('skin'), of('scarf', 'belt'): texels by material (skin hair cloth leather metal gem), group or part name of dots.json."""
from texkit import *
hair[:] = of('hair'); skin[:] = of('skin')
clean()                                     # colours of a neighbour that spilled over an edge are replaced by the part's own
even_hair(hair, hair, .010)
tone(skin & ~face, skin & ~face, .006, .45)
shine[of('cloth', 'leather')] = .3; shine[of('metal')] = 1.; shine[of('gem')] = .85
draw_face(); finish()
'''
