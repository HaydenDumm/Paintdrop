"""Shape out of light and shadow, used by dots.py. The dots give the rough shape; the pictures show folds, strands and muscles as shading. For every group and view the light is
learned from the rough shape itself (how bright is what faces where), and what the light does not explain is taken as missing relief: a height field is solved whose slopes explain it.
The idea is that of shading-based refinement for depth cameras (Wu 2014, Or-El 2015); the dots take the place of the camera, the part's own colour that of the paint."""
import numpy as np
F32 = np.float32

def harmonics(n):
    """How light of any softness from any side falls on a direction (nine numbers), and how that changes with the direction across (x) and down (y)."""
    x, y, z = n[..., 0], n[..., 1], n[..., 2]; o, i = np.zeros_like(x), np.ones_like(x)
    B = np.stack([i, x, y, z, x * y, x * z, y * z, x * x - y * y, 3 * z * z - 1], -1); X = np.stack([o, i, o, o, y, z, o, 2 * x, o], -1); Y = np.stack([o, o, i, o, x, o, z, -2 * y, o], -1); Z = np.stack([o, o, o, i, o, x, y, o, 6 * z], -1); return B, X, Y, Z
def learn(s, n, w, soft=.02):
    """Brightness s as a function of the direction n; strays (seams, prints, drop shadows) lose their say."""
    B = harmonics(n)[0]; k = np.ones(len(s)); a = np.zeros(9); pull = np.diag([0, .3, .3, .3, 1, 1, 1, 1, 1]) * soft * w.sum()
    for _ in range(8): q = B * (w * k)[:, None]; a = np.linalg.solve(B.T @ q + pull + np.eye(9) * 1e-6, q.T @ s); r = s - B @ a; d = 1.48 * np.median(np.abs(r)) + 1e-3; k = 1 / (1 + (r / (1.5 * d)) ** 2)
    return a
def solve(r, gx, gy, w, prior, lam, mu, m, turns=90):
    """Height h (towards the viewer) with  -(gx dh/dx + gy dh/dy) = r  where w says so, near 'prior' (lam), smooth (mu), only inside m."""
    m = m.astype(F32); ex, ey = m[:, 1:] * m[:, :-1], m[1:] * m[:-1]
    dx = lambda h: (h[:, 1:] - h[:, :-1]) * ex; dy = lambda h: (h[1:] - h[:-1]) * ey
    def tx(v): o = np.zeros_like(m); o[:, 1:] += v * ex; o[:, :-1] -= v * ex; return o
    def ty(v): o = np.zeros_like(m); o[1:] += v * ey; o[:-1] -= v * ey; return o
    cx = lambda a: .5 * (np.pad(a, ((0, 0), (1, 0))) + np.pad(a, ((0, 0), (0, 1)))); cy = lambda a: .5 * (np.pad(a, ((1, 0), (0, 0))) + np.pad(a, ((0, 1), (0, 0)))) # from edges to pixels
    tcx = lambda a: .5 * (a[:, 1:] + a[:, :-1]); tcy = lambda a: .5 * (a[1:] + a[:-1])
    A = lambda h: gx * cx(dx(h)) + gy * cy(dy(h)); At = lambda v: tx(tcx(gx * v)) + ty(tcy(gy * v)); full = lambda h: At(w * A(h)) + lam * h * m + mu * (tx(dx(h)) + ty(dy(h)))
    b = (At(-w * r) + lam * prior) * m; h = np.zeros_like(m); q = b.copy(); p = q.copy(); e = (q * q).sum(); e0 = e + 1e-12
    for _ in range(turns):
        c = full(p); a = e / ((p * c).sum() + 1e-12); h += a * p; q -= a * c; e2 = (q * q).sum(); p = q + p * (e2 / e); e = e2
        if e < 1e-5 * e0: break
    return h
