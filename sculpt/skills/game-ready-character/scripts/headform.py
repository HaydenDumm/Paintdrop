"""The form of a face out of a few measured places: brow, sockets, nose with bridge and wings, the round of the teeth under the mouth, lips, the dent above the chin, chin and cheeks.
Everything in canvas units: x across (0 the middle), y down, d depth (negative = towards the viewer). Only the depth changes: the face keeps its place in the front picture, so paint and outlines still fit.
What it wants to know ("face" in dots.json):
  eye [x, y, half width, half height], nose [0, y of the tip], mouth [0, y], mouth_width (half), chin [0, y]      from the front picture
  profile [[d, y], ...] forehead to chin, 12 or more dots: brow, root, bridge, tip, under the nose, upper lip, line, lower lip, dent, chin      from the side picture
  optional, all visible in the side picture: mouth_corner d, eye_corner d (the outer one), nose_wing d (where the wing ends), nose_width (half, front), cheek 0..2, relief 0..1.5"""
import numpy as np
ss = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(v, float) - a) / (b - a), 0, 1)); bell = lambda v: np.exp(-np.asarray(v, float) ** 2)
def curve(y, v, at): # through all points, no overshoot (monotone cubic)
    y, v = np.asarray(y, float), np.asarray(v, float); o = np.argsort(y, kind='stable'); y, v = y[o], v[o]; k = np.r_[True, np.diff(y) > 1e-6]; y, v = y[k], v[k]; h = np.diff(y); s = np.diff(v) / h; m = np.zeros(len(y)); m[0], m[-1] = s[0], s[-1]
    a, b = s[:-1], s[1:]; w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]; q = a * b > 0; m[1:-1][q] = ((w1 + w2)[q]) / (w1[q] / a[q] + w2[q] / b[q]); at = np.clip(at, y[0], y[-1]); i = np.clip(np.searchsorted(y, at) - 1, 0, len(h) - 1); t = (at - y[i]) / h[i]
    return v[i] * (1 + 2 * t) * (1 - t) ** 2 + m[i] * h[i] * t * (1 - t) ** 2 + v[i + 1] * t * t * (3 - 2 * t) + m[i + 1] * h[i] * t * t * (t - 1)
def calm(v, n):
    for _ in range(n): v = np.convolve(np.pad(v, 1, 'edge'), [.25, .5, .25], 'valid')
    return v
def marks(f):
    """The rows that matter, found in the traced profile itself."""
    ex, ey, ew, eh = f['eye']; my = f['mouth'][-1]; cy = f['chin'][-1]; ny = f['nose'][-1]; q = np.array(f['profile'], float); r = np.arange(q[:, 1].min(), cy + 2, .2); p = calm(-curve(q[:, 1], q[:, 0], r), 4)
    def far(a, b, sign): k = np.flatnonzero((r >= a) & (r <= b)); return k[np.argmax(sign * p[k])] if len(k) else int(np.argmin(np.abs(r - (a + b) / 2)))
    tip = far(ny - .12 * (cy - ny), ny + .15 * (my - ny), 1); root = far(ey - 2.2 * eh, ey + .35 * (r[tip] - ey), -1); under = far(r[tip] + .15 * (my - r[tip]), my - .2 * (my - r[tip]), -1); dent = far(my + .18 * (cy - my), my + .62 * (cy - my), -1); return r, p, dict(root=root, tip=tip, under=under, dent=dent)
def form(x, y, d0, f, wide):
    """New depths for the points x, y whose depth is d0 now. wide: half width of the head at their row."""
    ex, ey, ew, eh = f['eye']; my, cy, mw = f['mouth'][-1], f['chin'][-1], f.get('mouth_width', f['eye'][2] * 1.1); nw = f.get('nose_width', .36 * ex + 1.); k_ = f.get('relief', 1.); r, p, R = marks(f); ax = np.abs(x); at = lambda v: np.interp(y, r, v)
    rt, tp, un, dn = (r[R[k]] for k in ('root', 'tip', 'under', 'dent')); seg = lambda a, b: np.interp(r, [r[a], r[b]], [p[a], p[b]]); i = np.arange(len(r))
    # the middle line without nose and lips: straight from the root of the nose to its foot, and from there to the dent above the chin
    b = p.copy(); k = (i > R['root']) & (i < R['under']); b[k] = np.minimum(seg(R['root'], R['under'])[k] - .2 * nw * np.sin(np.pi * (r[k] - rt) / (un - rt)), p[k]); k = (i >= R['under']) & (i < R['dent']); lip = np.zeros(len(r)); line = seg(R['under'], R['dent']); lip[k] = np.maximum(p - line, 0)[k]; b[k] = line[k]; b = calm(b, 12) + .45 * calm(lip, 160); nose = np.maximum(p - b, 0) * (i <= R['under'] + 3); lips = np.maximum(p - b, 0) * (i > R['under'] + 3)
    # from the middle to the side: how far the face has gone back at the outer eye corner and at the corner of the mouth
    g = lambda v: at(v); h0 = -np.asarray(d0, float); De = g(b) * 0 + (np.interp(ey, r, b) + f['eye_corner'] if 'eye_corner' in f else .45 * (ex + ew)); Dm = np.interp(my, r, b) + f['mouth_corner'] if 'mouth_corner' in f else .40 * mw; xe = ex + ew; q = 1.5
    ke, km = De / xe ** q, max(Dm, .1) / mw ** q; mid = .5 * (ke + km); K = np.interp(y, r, calm(curve([ey - 6 * ew / 2, ey - 1.1 * ew, ey, .5 * (ey + un), un, my, dn, cy], [.66 * ke[0], .70 * ke[0], .92 * ke[0], .72 * mid[0], .74 * mid[0], km, 1.2 * km, 1.5 * km], r), 220)) # changes slowly from row to row, or a groove runs across the face
    soft = .45 * ew; base = at(b) - K * ((ax ** 2 + soft ** 2) ** (q / 2) - soft ** q) # round in the middle, no keel
    out = base + f.get('cheek', 1.) * .02 * wide * bell((ax - .52 * wide) / (.30 * wide)) * bell((y - (.45 * ey + .55 * un)) / (.42 * (my - ey))) # the apple of the cheek
    # nose: a narrow ridge that widens to the wings; the wings are two small balls with a crease behind them
    t = np.clip((y - rt) / max(tp - rt, 1e-3), -.5, 1.3); w = nw * np.interp(t, [-.5, 0, .3, .65, .9, 1.05, 1.3], [1.2, 1.15, 1.1, .95, 1., 1.06, .92]); u = ax / np.maximum(w, .1); ridge = 1 - ss(.18, 1.12, u); out += at(nose) * ridge
    wy = tp + .28 * (un - tp); wh = max(.62 * (un - tp), .28 * nw); back = f['nose_wing'] if 'nose_wing' in f else None; full = np.interp(tp, r, nose); out += k_ * .13 * full * bell((ax - .70 * nw) / (.30 * nw)) * bell((y - wy) / wh) - k_ * .05 * full * bell((ax - 1.16 * nw) / (.17 * nw)) * bell((y - wy) / (1.1 * wh))
    out -= k_ * .22 * full * bell((ax - .48 * nw) / (.19 * nw)) * bell((y - (un - .27 * (un - tp))) / (.24 * (un - tp) + .3)) # nostrils
    # lips: full in the middle, thin at the corners, which sit in a small hollow; the groove under the nose
    v = np.clip(ax / mw, 0, 1.6); thin = np.sqrt(np.clip(1 - v ** 2, .02, 1)); line_ = f['mouth'][-1] - f.get('smile', .06) * mw * v ** 2; out += np.interp(line_ + (y - line_) / thin - (line_ - my), r, lips) * np.clip(1 - v ** 2.6, 0, 1) ** .7 - k_ * .05 * mw * bell((ax - 1.03 * mw) / (.16 * mw)) * bell((y - my) / (.22 * mw)) - k_ * .022 * mw * bell(ax / (.10 * mw)) * ss(un - .3, un + .35 * (my - un), y) * ss(my - .1 * (my - un), my - .45 * (my - un), y)
    out -= k_ * .035 * wide * bell((ax - (1.05 * nw + .55 * (mw - nw) * ss(un, my, y))) / (.09 * wide)) * ss(un - .5 * (un - tp), un + .2 * (my - un), y) * ss(my + .2 * (dn - my), my - .3 * (my - un), y) * .5 # from the wing of the nose to the corner of the mouth
    # sockets: deepest beside the root of the nose, the ball of the eye under the lids
    out -= k_ * .42 * ew * bell((ax - (ex - ew * 1.12)) / (.46 * ew)) * bell((y - (ey + .8 * eh)) / np.where(y < ey + .8 * eh, 1.6 * eh, .42 * (tp - ey))); out += k_ * (.13 * ew * bell((ax - ex) / (.80 * ew)) * bell((y - ey) / (1.25 * eh)) - .045 * ew * bell((ax - ex) / (1.0 * ew)) * bell((y - (ey - 2.0 * eh)) / (.7 * eh))) + k_ * .07 * ew * bell((ax - ex) / (1.0 * ew)) * bell((y - (ey - 3.3 * eh)) / (1.3 * eh))
    # towards ears, scalp and throat the head stays as it was
    m = (1 - ss(.50, .98, ax / np.maximum(wide, 1))) * ss(r[0], r[0] + 2.5 * eh, y) * (1 - ss(cy - 1., cy + 1.5, y)); return -(h0 + (out - h0) * m)
if __name__ == '__main__': # tries itself on a plain ball: the profile is met, both sides are alike, nothing jumps, the sides of the head stay
    import sys
    x, y = np.meshgrid(np.arange(-44, 44.1, 1.), np.arange(30, 119, 1.)); wide = np.interp(y, [30, 70, 119], [44, 46, 24]); d0 = -46 * np.sqrt(np.clip(1 - (x / wide) ** 2, 0, 1)) + 4
    f = dict(eye=[19, 66, 9, 4], nose=[0, 86], mouth=[0, 101], mouth_width=12, chin=[0, 117], profile=[[-44, 34], [-46, 46], [-47, 55], [-44.5, 65], [-46, 72], [-50, 80], [-54, 85], [-52.5, 89], [-47, 92], [-46.6, 95], [-48.5, 98], [-45, 101], [-47, 104], [-43.8, 108], [-44.2, 112], [-41, 117]])
    d = form(x.ravel(), y.ravel(), d0.ravel(), f, wide.ravel()).reshape(x.shape); m = d[:, 44]; q = np.array(f['profile']); k = (q[:, 1] > 60) & (q[:, 1] < 114); off = np.abs(np.interp(q[k, 1], y[:, 0], m) - q[k, 0]).max(); step = np.abs(np.diff(d, 2, axis=0))[:, 20:69].max(); side = np.abs(d - d0)[np.abs(x) > .985 * wide].max(initial=0)
    good = [(off < 1.6, f'the traced profile is met within {off:.2f} units'), (np.abs(d - d[:, ::-1]).max() < 1e-6, 'left and right alike'), (step < 3.5, f'no jump from row to row: {step:.2f}'), (side < .05, f'the sides of the head stay: {side:.3f}'), (d[36, 63] > m[36] + 2, 'the eyes lie behind the root of the nose')]
    [print(('ok   ' if a else 'FAIL ') + b) for a, b in good]; print('headform: all fine' if all(a for a, _ in good) else 'BAD'); sys.exit(0 if all(a for a, _ in good) else 1)
