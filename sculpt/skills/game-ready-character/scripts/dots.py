"""Optional first part: a base model of one's own out of one to three pictures, by dots.   dots.py -- <char> <work> <what>
  canvas                      cuts the figure out of every picture listed in <char>/dots.json and lays it on one numbered grid (canvas_all.png, canvas_head.png)
  zoom [plain] [body] front x0,y0,x1,y1 ... side x0,y0,x1,y1 ... [name.png]   any pieces of the canvas, enlarged, with their own grid and the dots so far (plain: without; body: from the body set) -> zoom.png
  reconstruct [full] [fast] [publish] [mode=auto|humanoid|quadruped|parts]   propose, classify, clean and export
  adopt                       import the last proposal into its untouched empty project
  trace [apply]               draft editable volumes from the picture masks, apply only to an empty file
  clay [full]                 untextured preview in work/clay.blend and clay.png, keeps the base intact
  mold [mold=strong|off]      review snapped and smoothed controls in work/mold.json and the annotated views
  show                        the dots on the pictures, after snapping them to the edges found in the pixels (dots_front.png ...)
  build [quick | fine | only=hair,metal]   shapes, joining, outline fitting, colours -> <char>/base.glb and base.blend, then compare. only: these groups at full detail, the rest coarse
  look x,y,size[,d] [0,35,90] a region close up: pictures, model in colour, model in clay, from these angles (0 front, 90 side, 180 back)
  compare                     the model beside the pictures, with numbers
  check                       every feature of face and body: there, separate, round? Also labels.png: which piece of the model is what
How to write dots.json: references/dots.md"""
import json, struct, pickle
from kit import *
import dotkit as dk, features as ft, mold, headform, sheets
from dotkit import curve
PATH = os.path.join(CHAR, 'dots.json')
if not os.path.exists(PATH): sys.exit(f'No dots yet: {PATH}. Copy templates/dots.json there and name the pictures.')
def load_json(path):
    try: return json.load(open(path, encoding='utf-8-sig'))
    except json.JSONDecodeError as e: sys.exit(f'{os.path.basename(path)} has a typing error in line {e.lineno}, column {e.colno}: {e.msg}.')
D = load_json(PATH)
def regions():
    """<char>/parts/*.json, one file per region, so that several can work at once: {"replaces": ["hair", "hair_clip"], "parts": [...], "face": {...}}. Names in
    replaces are groups or parts of dots.json that the file stands in for."""
    import glob
    order = list(dict.fromkeys(p.get('group', 'body') for p in D['parts']))
    for f in sorted(glob.glob(os.path.join(CHAR, 'parts', '*.json'))):
        e = load_json(f); new = [{**{k: e[k] for k in ('fit', 'snap', 'relief') if k in e}, **p} for p in e.get('parts', [])]; # a setting of the region is one of its parts, not of the whole character
        gone = set(e.get('replaces', [])) | {p['name'] for p in new}; old = [p for p in D['parts'] if p['name'] in gone or p.get('group', 'body') in gone]; at = D['parts'].index(old[0]) if old else len(D['parts']); ref = old[0].get('group', 'body') if old else None; D['parts'] = [p for p in D['parts'][:at] if p not in old] + new + [p for p in D['parts'][at:] if p not in old]; last = None
        for g in dict.fromkeys(p.get('group', 'body') for p in new):
            if g not in order: order.insert(order.index(last or ref) + 1 if (last or ref) in order else len(order), g)
            last = g
        for k, v in e.items():
            if k not in ('replaces', 'parts', 'note', 'fit', 'snap', 'relief', 'order'): D[k] = {**D[k], **v} if isinstance(v, dict) and isinstance(D.get(k), dict) else v
        print(f'  region {os.path.basename(f)}: {len(new)} parts instead of {len(old)}')
    say = [g for g in D.get('order', []) if g in order]; D['order'] = say + [g for g in order if g not in say]; done = []; wait = list(D['parts']) # a part must come after what it lies on
    while wait:
        rest = {p['name'].split('.')[0] for p in wait}; k = next((i for i, p in enumerate(wait) if not (({p['on']} if isinstance(p.get('on'), str) else set(p.get('on') or ())) & (rest - {p['name']}))), 0); done.append(wait.pop(k))
    D['parts'] = done
if D.get('parts') or os.path.isdir(os.path.join(CHAR,'parts')):
    D.setdefault('parts', [])
    regions()
SHEETS = [p for p in D.get('parts') or [] if p.get('kind') in sheets.KINDS] # real surfaces: laid along their dots at the end, never cut out of blocks
if SHEETS:
    wrong = [m for m in map(sheets.mistakes, SHEETS) if m]
    for p in SHEETS:
        if p['kind']=='fitted':
            p.setdefault('group',p['name'])
            p.setdefault('fit',False)
    if wrong: sys.exit('dots.json: ' + '; '.join(wrong))
    [p.setdefault('group', 'body') for p in SHEETS]; D['parts'] = [p for p in D['parts'] if p.get('kind') not in sheets.KINDS]
for arg in REST:
    if arg.startswith('mold='):
        D['mold'] = mold.mode(arg.split('=', 1)[1])
S = D['height'] / 1000; COLORS = [(1, .2, .2), (0, .75, .1), (.1, .4, 1), (1, .55, 0), (.8, 0, .9), (0, .7, .75), (.6, .45, 0), (1, .1, .6)]

# ---------------------------------------------------------------- canvas
def flood(ok, seed):
    s = seed & ok; n = -1
    while s.sum() != n:
        n = s.sum()
        for turn in (0, 1):
            o, q = (ok.T, s.T) if turn else (ok, s); st = ~o; st[:, 0] = True; st[:, 1:] |= ~o[:, :-1]; i = np.cumsum(st.ravel()) - 1; q = (np.bincount(i, q.ravel()) > 0)[i].reshape(o.shape) & o; s = q.T if turn else q
    return s
def grow(m, n=1):
    for _ in range(n): q = m.copy(); q[1:] |= m[:-1]; q[:-1] |= m[1:]; q[:, 1:] |= m[:, :-1]; q[:, :-1] |= m[:, 1:]; m = q
    return m
def shrink(m, n=1): return ~grow(~m, n)
def fft_size(n):
    # We only keep the valid part of the convolution. Wrapped samples land
    # before 2*r, so a second image worth of zero padding is unnecessary.
    while True:
        k = n
        for p in (2, 3, 5, 7):
            while k % p == 0: k //= p
        if k == 1: return n
        n += 1

def blur(a, s):
    """Gaussian over a picture's first two axes."""
    r = max(int(4.5 * s), 1); k = np.exp(-.5 * (np.arange(-r, r + 1) / s) ** 2); k /= k.sum()
    for ax in (0, 1):
        n = a.shape[ax] + 2 * r
        size = fft_size(n)
        pad = [(r, r) if i == ax else (0, 0) for i in range(a.ndim)]
        f = np.fft.rfft(np.pad(a, pad, mode='edge'), size, axis=ax)
        f *= np.fft.rfft(k, size).reshape([-1 if i == ax else 1 for i in range(a.ndim)])
        window = (slice(None),) * ax + (slice(2 * r, n),)
        a = np.fft.irfft(f, size, axis=ax)[window].copy()
    return a.astype(np.float32)
def sample(a, u, v):
    """Bilinear reading at columns u, rows v."""
    h, wd = a.shape[:2]; u, v = np.clip(u, 0, wd - 1.001), np.clip(v, 0, h - 1.001); i, j = u.astype(int), v.astype(int); f, g = u - i, v - j
    if a.ndim == 3: f, g = f[..., None], g[..., None]
    return a[j, i] * (1 - f) * (1 - g) + a[j, i + 1] * f * (1 - g) + a[j + 1, i] * (1 - f) * g + a[j + 1, i + 1] * f * g
class Canvas:
    """One view: img and mask with Q pixels per unit; column 0 is x0, row 0 is y0."""
    def __init__(s, img, mask, Q, x0, y0): s.img, s.mask, s.Q, s.x0, s.y0 = img, mask, float(Q), float(x0), float(y0)
    def uv(s, x, y): return (np.asarray(x) - s.x0) * s.Q, (np.asarray(y) - s.y0) * s.Q
    def at(s, a, x, y): return sample(a, *s.uv(x, y))
    @property
    def x1(s): return s.x0 + s.img.shape[1] / s.Q
def lower(c, Q=1.35):
    """The same view with fewer pixels, for steps that need no more."""
    k = int(round(c.Q / Q))
    if k < 2: return c
    h, wd = (n // k * k for n in c.mask.shape); m = lambda a: a[:h, :wd].reshape(h // k, k, wd // k, k, *a.shape[2:]).mean((1, 3)); return Canvas(m(c.img).astype(np.float32), m(c.mask.astype(np.float32)) > .5, c.Q / k, c.x0 + (k - 1) / 2 / c.Q, c.y0 + (k - 1) / 2 / c.Q)
# Several orthographic views normally share a file. Decode once and copy
# only the crop. Keep a single modest image, never a queue of full sheets.
_last_picture = None

def _sheet_pixels(path):
    global _last_picture
    stat = os.stat(path)
    key = (path, stat.st_size, stat.st_mtime_ns)
    if _last_picture and _last_picture[0] == key:
        return _last_picture[1]
    _last_picture = None
    data = read(path)[::-1]
    if data.nbytes <= 64*1024**2 and what=='reconstruct':
        data.flags.writeable = False
        _last_picture = key, data
    return data


def figure(name, v):
    """Cut the figure out of the picture: from its transparency, or from an even background."""
    v = dict(file=v) if isinstance(v, str) else dict(v); path = os.path.join(CHAR, v['file'])
    if not os.path.exists(path): sys.exit(f'The picture for "{name}" is missing: {path}')
    try: a = _sheet_pixels(path)
    except Exception: sys.exit(f'{path} cannot be read as a picture.')
    if a.size == 0 or a.ndim < 3: sys.exit(f'{path} cannot be read as a picture.')
    if 'box' in v: x0, y0, x1, y1 = v['box']; a = a[y0:y1, x0:x1]
    if not a.size: sys.exit(f'{name}: the crop misses the picture. Check box or --cuts.')
    a = a.copy()
    if v.get('flip'): a = a[:, ::-1]
    if a[..., 3].min() < .5: m = a[..., 3] > .5
    else:
        edge = np.concatenate([a[:3, :, :3].reshape(-1, 3), a[-3:, :, :3].reshape(-1, 3), a[:, :3, :3].reshape(-1, 3), a[:, -3:, :3].reshape(-1, 3)]); bg = np.array(v.get('background', np.median(edge, 0))); tol = v.get('tolerance', .07); far = np.abs(a[..., :3] - bg).max(2); e = np.zeros(far.shape, bool); e[[0, -1]] = True; e[:, [0, -1]] = True
        if ADAPTIVE and 'tolerance' not in v and .1 < bg.mean() < .91:
            noise = np.percentile(np.abs(edge-bg).max(axis=1),90)
            tol = float(np.clip(2.0*noise, .018, .055))
            if name=='side' and a.shape[1]>a.shape[0]*1.18:
                # A cast shadow on a wide creature sheet must not bridge paws.
                tol = max(.055,tol)
            print(f'  {name}: adaptive background tolerance {tol:.3f}')
        if np.abs(edge - bg).max(1).__gt__(tol).mean() > .25: print(f'  {name}: the background is not even ({np.abs(edge - bg).max(1).__gt__(tol).mean() * 100:.0f}% of the border differs): give a picture with a plain or transparent background')
        out = flood(far < tol, e); out |= flood((far < tol * .6) & ~out, shrink((far < tol * .4) & ~out, v.get('gaps', 2))); m = ~out # outside, then closed gaps such as between arm and body
    if ADAPTIVE and a[..., 3].min() >= .5:
        # Grayscale clay often crosses its own background grey. Close very
        # thin cracks before flood selection can sever a whole limb.
        radius = max(1, min(5, round(len(m)*.0035)))
        m = shrink(grow(m,radius),radius)
        if 'tolerance' not in v and 'gaps' not in v and .1<bg.mean()<.91:
            import matte
            m=matte.repair(a,bg,m,flood,shrink,grow)
    if name in D['pictures'] and _NORMAL_VIEW and a[...,3].min() >= .5:
        import sheetcheck
        D.setdefault('_stability',{})[name]=sheetcheck.stability(far,tol,e,v.get('gaps',2),radius if ADAPTIVE else 0)
    big = flood(m, shrink(m, 5)); m = big if big.any() else m; r = np.flatnonzero(m.sum(1) > 1)
    if not len(r): sys.exit(f'No figure found in {path}: it is empty, or the figure has the colour of its background.')
    top, bot = v.get('top', r[0]), v.get('bottom', r[-1] + 1); return a[..., :3], m, top, bot, v
def middle(m, other=None):
    """Column around which the figure mirrors best (or the shift that lays it on another view)."""
    n = 2 * m.shape[1]; f = np.fft.rfft(m.astype(np.float32), n, axis=1); return np.argmax(np.fft.irfft((f * f).sum(0), n)) / 2
def inset(k, c, near_):
    """A larger picture of a piece (the head on a sheet, say) laid into the canvas: size and place are found by trying, and it is used only where both agree."""
    a, m, top, bot, v = near_; a, m = (a[:, ::-1], m[:, ::-1]) if k == 'back' and 'flip' not in v else (a, m); r, q = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0)); a, m = a[r[0]:r[-1] + 1, q[0]:q[-1] + 1], m[r[0]:r[-1] + 1, q[0]:q[-1] + 1].astype(np.float32); h, wd = m.shape
    def tries(units, e, X0, X1, Y0, Y1): # e = grid points per unit; the mean difference for every shift, by Fourier
        X, Y = np.meshgrid(np.arange(X0, X1, 1 / e), np.arange(Y0, Y1, 1 / e)); I = c.at(blur(c.img, .4 * c.Q / e) if c.Q / e > 1.3 else c.img, X, Y); I = np.where((c.at(c.mask.astype(np.float32), X, Y) > .5)[..., None], I, -.6); n = tuple(-(-t // 32) * 32 for t in X.shape); FI, FI2 = np.fft.rfft2(I, n, axes=(0, 1)), np.fft.rfft2((I ** 2).sum(2), n)
        def one(u):
            z = h / u; x, y = np.meshgrid(np.arange(0, wd / z, 1 / e) * z, np.arange(0, u, 1 / e) * z)
            if x.shape[0] > X.shape[0] or x.shape[1] > X.shape[1]: return 9., 0, 0, 0
            g = z / e; t, w_ = sample(blur(a * m[..., None], .4 * g), x, y), sample(blur(m, .4 * g), x, y); out_ = (w_ < .1) & (y < .85 * h); w_ = (w_ > .9).astype(np.float32); t = np.where(out_[..., None], -.6, t * w_[..., None]); w_ = np.maximum(w_, out_); d = (t ** 2).sum() - 2 * np.fft.irfft2((FI * np.conj(np.fft.rfft2(t, n, axes=(0, 1)))).sum(2), n) + np.fft.irfft2(FI2 * np.conj(np.fft.rfft2(w_, n)), n); d = d[:X.shape[0] - x.shape[0] + 1, :X.shape[1] - x.shape[1] + 1] / max(w_.sum(), 1); j, i = np.unravel_index(np.argmin(d), d.shape); return float(d[j, i]), u, X0 + i / e, Y0 + j / e
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(8) as ex: return min(ex.map(one, units))
    y1 = min(D.get('head', [0, 200])[1] * 2.6, 1000); s0 = tries(np.geomspace(90, y1, 46), .6, c.x0, c.x1, -30, y1 + 30); _, u, x0, y0 = s0; s1 = tries(u * np.linspace(.97, 1.03, 13), 1.5, x0 - 12, x0 + wd / h * u + 12, y0 - 12, y0 + u + 12); err, u, x0, y0 = s1 if s1[0] < 9 else s0; z = h / u
    # Reproject only the matched window. Keep a halo wider than both
    # Gaussian supports. The silhouette and the rest of the canvas stay put.
    def span(origin,lo,length,count):
        margin = int(np.ceil(c.Q*8))+2
        first = max(0,int(np.floor((lo-origin)*c.Q))-margin)
        last = min(count,int(np.ceil((lo+length-origin)*c.Q))+margin)
        return slice(first,last), origin+np.arange(first,last)/c.Q
    ix,cols = span(c.x0,x0,wd/z,c.mask.shape[1])
    iy,rows = span(c.y0,y0,h/z,c.mask.shape[0])
    if not len(cols) or not len(rows):
        return
    base,mask = c.img[iy,ix],c.mask[iy,ix]
    p,o = np.meshgrid((cols-x0)*z,(rows-y0)*z)
    box = (p>=0)&(o>=0)&(p<=wd-1)&(o<=h-1)
    src = blur(a,.45*z/c.Q) if z/c.Q>1.3 else a
    im = sample(src,p,o)
    mk = sample(m,p,o)*box
    both = (mk>.5)&mask
    here = box&(o<.85*h)
    one_ = ((mk>.5)|mask)&here
    err = ((im-base)[both]**2).sum(1).mean() if both.any() else 9.
    fits = (both&here).sum()/max(one_.sum(),1)
    if err > .09 or fits < .75: print(f'  {k}: the close-up does not fit anywhere (best: rows {y0:.0f} to {y0 + u:.0f}, outline {fits * 100:.0f}% shared, colours {err:.3f} apart): left out'); return
    same = np.exp(-(blur(np.abs(im - base).max(2) * (mk > .5), 1.2 * c.Q) / .13) ** 4); W = blur((mk > .5).astype(np.float32), .8 * c.Q); W = (np.clip(W * 2 - 1, 0, 1) * same)[..., None]; base[:] = base * (1 - W) + im * W
    print(f'  {k}: close-up laid in, {z:.1f} instead of {D["_px"][k]:.1f} pixels a unit, rows {y0:.0f} to {y0 + u:.0f}, used on {(W[..., 0] > .5).sum() / max((mk > .5).sum(), 1) * 100:.0f}% of its surface (difference {err:.3f})')
def make_canvas(which='pictures', like=None):
    """like: what the dressed pictures gave (size, top, soles, middle); a body set taken by the same camera is laid on the grid exactly the same way."""
    global _NORMAL_VIEW
    _NORMAL_VIEW = which=='pictures'
    out = {}; raw = {k: figure(k, v) for k, v in D[which].items() if v}; FRAME.clear() if like is None else None
    for k, (a, m, top, bot, v) in raw.items():
        same = like.get(k) if like else None; same = same if same and same[0] == a.shape[:2] and not {'top', 'bottom', 'box'} & set(v) else None
        if like and not same: print(f'  {k}: not the same size as the dressed picture, so it is scaled from head to sole on its own; if hair or shoes differ, give "top" and "bottom" (rows in the picture)')
        if same: top, bot = same[1:3]
        near_ = figure('close-up ' + k, D['close_ups'][k]) if like is None and (D.get('close_ups') or {}).get(k) else None
        px = (bot - top) / 1000; Q = min(max(px * (2.2 if near_ else 1), 1.), D.get('pixels', 3.))
        if k == 'back' and 'flip' not in v: a, m = a[:, ::-1], m[:, ::-1]
        if 'middle' in v: mid = v['middle'] if k != 'back' else a.shape[1] - 1 - v['middle']
        elif k == 'side': mid = np.nonzero(m)[1].mean()
        else: mid = middle(m)
        if same: mid = same[3]
        if like is None: FRAME[k] = a.shape[:2], top, bot, mid; D.setdefault('_px', {})[k] = px
        c = np.flatnonzero(m.any(0)); W = max(mid - c[0], c[-1] - mid) / px + 30; x = np.arange(int(2 * W * Q)) / Q - W; y = np.arange(int(1060 * Q)) / Q - 30
        src = blur(a, .45 * px / Q) if px / Q > 1.3 else a
        if ADAPTIVE:
            from matte import sample_canvas
            im,mk = sample_canvas(src,m,x*px+mid,y*px+top)
        else:
            U,V = np.meshgrid(x*px+mid,y*px+top)
            bad = (U<0)|(V<0)|(U>a.shape[1]-1)|(V>a.shape[0]-1)
            im = sample(src,U,V)
            mk = sample(m.astype(np.float32),U,V)>.5
            mk[bad],im[bad] = False,1
        out[k] = Canvas(im.astype(np.float32), mk, Q, -W, -30.); print(f'  {k}: figure {bot - top} px tall, middle at column {mid:.0f}, x from {x[mk.any(0)].min():.0f} to {x[mk.any(0)].max():.0f}')
        if near_: inset(k, out[k], near_)
    if like is not None and all(like.get(k, (0,))[0] == raw[k][0].shape[:2] for k in raw): return out
    if 'back' in out and 'front' in out and 'middle' not in raw['back'][4]: # lay the back on the front, unless its middle was given
        f,b=out['front'],out['back']
        # Score translation once per candidate on independently pre-sampled rows.
        x=np.arange(-150,150,3)
        shifts=np.arange(-25,26)
        y=np.arange(0,1000,5)
        xx,yy=np.meshgrid(x,y)
        rear=b.at(b.mask.astype('f'),xx,yy)>.5
        options=np.arange(x[0]-25,x[-1]+26)
        sample_front=f.at(f.mask.astype('f'),*np.meshgrid(options,y))>.5
        best=max(shifts,key=lambda n:(sample_front[:,x+n-options[0]]==rear).sum())
        if ADAPTIVE and abs(best)==25 and not D.get('parts'):
            # A tall off-centre tail pulls the reflection axis away from the legs.
            # Refine translation on the lower body only when consensus improves.
            def lower_center(c):
                rows=c.mask[np.clip(np.rint((np.arange(840,982)-c.y0)*c.Q).astype(int),0,len(c.mask)-1)]
                ok=rows.any(1)
                if ok.sum()<64:return
                mid=(rows.argmax(1)+rows.shape[1]-1-rows[:,::-1].argmax(1))*.5/c.Q+c.x0
                if np.std(mid[ok])<14:return np.median(mid[ok])
            a0,b0=lower_center(f),lower_center(b)
            if a0 is not None and b0 is not None and abs(a0-b0)<90:
                proposal=round(a0-b0)
                target=f.at(f.mask.astype('f'),xx+proposal,yy)>.5
                if (target==rear).sum()>(sample_front[:,x+best-options[0]]==rear).sum():
                    best=proposal
        b.x0 += best
        FRAME['shift'] = best
    return out
_NORMAL_VIEW=False
FRAME = {}; BODY = D.get('body_groups', ['body', 'hands'])
def canvas_key():
    # A different crop, registration or segmentation requires new images,
    # even when the filename and its modification time have not changed.
    data = {k:D.get(k) for k in ('pictures','body_pictures','close_ups','pixels')}
    data['adaptive'] = 9 if ADAPTIVE else 1
    return json.dumps(data, sort_keys=True)
def keep_canvas(out, name): np.savez(w(name), canvas_key=canvas_key(), stability=json.dumps(D.get('_stability',{})), registration=json.dumps(FRAME,default=float), **{f'{k}_{n}': getattr(c, n) for k, c in out.items() for n in ('img', 'mask', 'Q', 'x0', 'y0')}, views=list(out)); return out
def both_canvases():
    cv = keep_canvas(make_canvas(), 'canvas.npz')
    if not D.get('body_pictures'): os.path.exists(w('canvas_body.npz')) and os.remove(w('canvas_body.npz')); return cv, {}
    print('  the body without its clothes:'); cb = make_canvas('body_pictures', dict(FRAME))
    if 'back' in cb and 'shift' in FRAME and FRAME['back'][0] == figure('back', D['body_pictures']['back'])[0].shape[:2]: cb['back'].x0 += FRAME['shift']
    return cv, keep_canvas(cb, 'canvas_body.npz')
def canvases(name='canvas.npz'):
    if not os.path.exists(w(name)): return both_canvases()[0] if name == 'canvas.npz' else {}
    if name == 'canvas.npz':
        files = [os.path.join(CHAR, v if isinstance(v, str) else v['file']) for k in ('pictures', 'close_ups', 'body_pictures') for v in (D.get(k) or {}).values() if v]; new = [os.path.basename(q) for q in files if os.path.exists(q) and os.path.getmtime(q) > os.path.getmtime(w(name))]
        if new: print('  newer than the canvas, which is made again: ' + ', '.join(new)); return both_canvases()[0]
    with np.load(w(name)) as d:
        if name != 'canvas.npz' or ('canvas_key' in d and str(d['canvas_key']) == canvas_key()):
            if name=='canvas.npz':
                FRAME.clear()
                FRAME.update(json.loads(str(d['registration'])))
                D['_stability']=json.loads(str(d['stability'])) if 'stability' in d else {}
            return {str(k): Canvas(*[d[f'{k}_{n}'] for n in ('img', 'mask', 'Q', 'x0', 'y0')]) for k in d['views']}
    return both_canvases()[0]
def crop(c, x0, y0, x1, y1, k, step=None, dim=0., parts=(), view=None):
    wd, h = int((x1 - x0) * k), int((y1 - y0) * k); X, Y = np.meshgrid(x0 + (np.arange(wd) + .5) / k, y0 + (np.arange(h) + .5) / k); im = np.ones((h, wd, 4), np.float32); q = c.at(c.img, X, Y); m = c.at(c.mask.astype(np.float32), X, Y)[..., None]; im[..., :3] = q * m + (1 - m) * (.86 + .14 * q); im[..., :3] = im[..., :3] * (1 - dim) + dim
    if step: grid(im, x0, x1, y0, y1, step, 0, (.1, .35, .9))
    for i, p in enumerate([*parts, *SHEETS] if parts else ()): draw(im, p, i, view, x0, y0, k)
    return im
def draw(im, p, i, view, x0, y0, k):
    col = COLORS[i % len(COLORS)]; side = p.get('view') == 'side'
    def line(q, closed=False, dots=None):
        q = np.asarray(q, float); q = np.vstack([q, q[:1]]) if closed else q
        for a, b in zip(q[:-1], q[1:]):
            n = int(np.hypot(*(b - a)) * k) + 2; r = ((a + (b - a) * np.linspace(0, 1, n)[:, None] - [x0, y0]) * k).astype(int); ok = (r >= 0).all(1) & (r[:, 0] < im.shape[1]) & (r[:, 1] < im.shape[0]); im[r[ok, 1], r[ok, 0], :3] = col
        for a in (q if dots is None else np.asarray(dots, float).reshape(-1, 2)):
            r = ((a - [x0, y0]) * k).astype(int)
            if 2 < r[0] < im.shape[1] - 3 and 2 < r[1] < im.shape[0] - 3: im[r[1] - 2:r[1] + 3, r[0] - 2:r[0] + 3, :3] = col
        r = ((q[0] - [x0, y0]) * k).astype(int); write(im, i, r[0] + 4, r[1] + 3, col)
    if p['kind'] in sheets.KINDS:
        if p['kind'] == 'ruffle': q = np.array(p['rings'], float); a, e = (q[:, 3], q[:, 4]) if view == 'side' else (q[:, 1], q[:, 2]); line(np.r_[np.c_[a, q[:, 0]], np.c_[e, q[:, 0]][::-1]], True)
        elif (view == 'side') == side: line([v[:2] for v in p['dots']], bool(p.get('closed')))
        elif view == 'side' and all(len(v) > 3 - (p['kind'] != 'lock') for v in p['dots']): line([[v[3 if p['kind'] == 'lock' else 2], v[1]] for v in p['dots']], bool(p.get('closed')))
        return
    if p['kind'] == 'rings':
        y, l, r, f, b, _ = dk.ring_table(p); a, e = (f, b) if view == 'side' else (l, r); t = np.linspace(y[0], y[-1], 60); line(np.r_[np.c_[curve(y, a, t), t], np.c_[curve(y, e, t), t][::-1]], True, np.c_[np.r_[a, e], np.r_[y, y]])
    elif p['kind'] in ('tube', 'limb'):
        C, rr, rb, A = dk.tube_line(p); ax = 1 if view == 'side' else 0; q = C[:, [ax, 2]]; T = np.gradient(q, axis=0); N = np.c_[-T[:, 1], T[:, 0]] / (np.linalg.norm(T, axis=1)[:, None] + 1e-6); hw = (rr if (view == 'side') == side else rb)[:, None]; line(np.r_[q - N * hw, (q + N * hw)[::-1]], True, q[[0, len(q) // 2, -1]] if '_raw' in p or 'dots' not in p else [[v[0], v[1]] for v in p['dots']] if (view == 'side') == side else q[[0, -1]])
    elif p['kind'] == 'ball': c, r = p['at'], p['size']; t = np.linspace(0, 6.283, 40); j = 2 if view == 'side' else 0; line(np.c_[c[j] + r[j] * np.cos(t), c[1] + r[1] * np.sin(t)], False, [[c[j], c[1]]])
    elif 'dots' in p and (view == 'side') == side: line(dk.loop(p['dots']) if p.get('smooth', True) else [v[:2] for v in p['dots']], True, [v[:2] for v in p['dots']])
    elif 'rows' in p and view != 'side': line([[-60, p['rows'][0]], [60, p['rows'][0]]]); line([[-60, p['rows'][1]], [60, p['rows'][1]]])

# ---------------------------------------------------------------- dots
def edge(c, x, y, nx, ny, reach, sigma, inward=0, tint=None):
    """How far along (nx, ny) the clearest edge near (x, y) lies, or nan. The figure's own outline counts double. An edge whose inner side
    (inward: +1 along n, -1 against it) does not show the part's own colour belongs to something else."""
    s = np.arange(-reach, reach + .01, .5); X, Y = x + nx * s, y + ny * s; g = 1.2; own = 1.
    if inward and tint is not None: own = np.min([off(c.at(c.img, X + nx * inward * k, Y + ny * inward * k), tint, .5, 3.) for k in (2.5, 4.5)], 0) < .17
    a = c.at(c.img, X + nx * g, Y + ny * g) - c.at(c.img, X - nx * g, Y - ny * g); M = c.mask; e = np.abs(a).max(1) + .9 * np.abs(c.at(M, X + nx * g, Y + ny * g) - c.at(M, X - nx * g, Y - ny * g)); e = e * own * np.exp(-.5 * (s / sigma) ** 2); i = np.argmax(e); return s[i] if e[i] > .10 else np.nan
def steady(o, lim=5.):
    """Snaps that disagree with their neighbours have caught another edge: take the neighbours' word."""
    o = np.array(o, float); r = o.copy()
    for i in range(len(o)):
        n = o[max(i - 2, 0):i + 3]; n = n[~np.isnan(n)]; m = np.median(n) if len(n) else 0.
        if np.isnan(o[i]): r[i] = m * .5
        elif abs(o[i] - m) > lim: r[i] = m
    return r
def snap(p, cv, log_):
    if not p.get('snap', D.get('snap', True)): return
    side = p.get('view') == 'side'; c = cv.get('side' if side else 'back' if p.get('face') == 'back' else 'front'); tint = hexa(p['color']) if p.get('color') else None
    if p['kind'] == 'rings':
        for view, cols, sg in (('front', (1, 2), 1), ('side', (3, 4), 1)):
            if view not in cv: continue
            for j in cols:
                if j == 3 and p['name'] == (D.get('face') or {}).get('on', 'head'): continue # the outline there is the nose, not the cheeks
                I = [i for i, r in enumerate(p['rings']) if len(r) > j and r[j] is not None]
                if not I: continue
                o = steady([edge(cv[view], p['rings'][i][j], p['rings'][i][0], 1, 0, 12, 6, 1 if j in (1, 3) else -1, tint) for i in I]); log_ += list(np.abs(o))
                for i, v in zip(I, o): p['rings'][i][j] += float(v)
    elif c is None: return
    elif p['kind'] in ('tube', 'limb'):
        q = np.array([v[:3] for v in p['dots']], float); T = np.gradient(q[:, :2], axis=0) if len(q) > 1 else np.zeros((len(q), 2)); N = np.c_[-T[:, 1], T[:, 0]] / (np.linalg.norm(T, axis=1)[:, None] + 1e-6); a, b = [], []
        for (x, y, r), (nx, ny) in zip(q, N): R = float(np.clip(.5 * r + 2, 3, 12)); a.append(edge(c, x + nx * r, y + ny * r, nx, ny, R, R * .5, -1, tint) if r > 2 else np.nan); b.append(edge(c, x - nx * r, y - ny * r, nx, ny, R, R * .5, 1, tint) if r > 2 else np.nan)
        a, b = steady(a), steady(b)
        for v, n, i, j in zip(p['dots'], N, a, b):
            r = v[2] + (i - j) / 2
            if v[2] <= 2 or not .6 < r / v[2] < 1.6: continue
            m = (i + j) / 2; v[0] += float(n[0] * m); v[1] += float(n[1] * m); k = r / v[2]; v[2] = float(r); log_.append(abs(m)); log_.append(abs(i - j) / 2)
    elif 'dots' in p and p.get('smooth', True):
        q, back = np.unique(np.array([v[:2] for v in p['dots']], float), axis=0, return_inverse=True); first = np.array([np.argmax(back.ravel() == k) for k in range(len(q))]); o_ = np.argsort(first); q = q[o_]; T = np.roll(q, -1, 0) - np.roll(q, 1, 0); N = np.c_[-T[:, 1], T[:, 0]] / (np.linalg.norm(T, axis=1)[:, None] + 1e-6); new = {}
        for a, n in zip(q, N):
            o = edge(c, a[0], a[1], n[0], n[1], 6, 3.); new[tuple(a)] = a + n * (o if o == o else 0); log_.append(abs(o) if o == o else 0)
        for v in p['dots']: v[:2] = [float(k) for k in new[(float(v[0]), float(v[1]))]]
def flipped(p):
    q = json.loads(json.dumps({k: v for k, v in p.items() if k not in ('_raw', '_line', '_pts')})); q['name'] = p['name'] + "'"; side = p.get('view') == 'side'
    if '_raw' in p: P, r, rb, A = p['_raw']; k = np.array([-1, 1, 1.]); q['_raw'] = (P * k, r, rb, A * k); q.update({'_pts': p['_pts'] * k} if '_pts' in p else {})
    if 'rings' in q: q['rings'] = [[r[0], -r[2], -r[1]] + r[3:] for r in q['rings']]
    if 'points' in q and not side: q['points'] = [[-v[0]] + v[1:] for v in q['points']]
    if 'at' in q: q['at'][0] = -q['at'][0]; q['lean'] = -q.get('lean', 0.)
    if 'dots' in q and not side: q['dots'] = [[-v[0]] + v[1:] for v in q['dots']]
    if side:
        j = 3 if p['kind'] in ('tube', 'limb') else 2
        for v in q.get('dots', []):
            if len(v) > j and v[j] is not None: v[j] = -v[j]
        if 'd' in q: q['d'] = -q['d']
        if 'from' in q: q['from'], q['to'] = -p['to'], -p['from']
        if 'bow' in q: q['bow'] = -q['bow']
        for v in q.get('points', []): v[2] = -v[2] if p['kind'] == 'plate' else v[2]
        if 'dots' in p and (p['kind'] == 'layer' or p.get('on')): q['face'] = {'front': 'back', 'back': 'front'}.get(p.get('face', 'front'), 'all')
    if 'twist' in q: q['twist'] = (-np.asarray(q['twist'], float)).tolist()
    return q
def rest_on(p, parts):
    """Small things need no depth: every dot is laid on the surface of what the part sits on, a little sunk in."""
    ax = 0 if p.get('view') == 'side' else 1; q = np.array([v[:2] for v in p['dots']], float); lo, hi = np.array([-400., -400, 0]), np.array([400., 400, 0]); R = [dk.reach(parts[j], parts) for j in p['_on']]; lo, hi = np.min([r[0] for r in R], 0), np.max([r[1] for r in R], 0); o = 1 - ax
    lo[o], hi[o], lo[2], hi[2] = max(lo[o], q[:, 0].min() - 3), min(hi[o], q[:, 0].max() + 3), max(lo[2], q[:, 1].min() - 3), min(hi[2], q[:, 1].max() + 3)
    if (hi <= lo).any(): return print(f"  {p['name']}: nothing of {p['on']} lies below it")
    b = dk.Box(lo, hi, 1.5); F, _ = dk.solid(p['_on'], parts, b); ins = F < 0; n = b.n[ax]; far = (p.get('face', 'front') == 'back') != (ax == 0); has = ins.any(ax); k = np.where(has, n - 1 - np.argmax(np.flip(ins, ax), ax) if far else np.argmax(ins, ax), -1); side = 1 if far else -1; z = (k + b.lo[ax]) * b.h
    i, j = np.nonzero(has); C = np.c_[(i + b.lo[o]) * b.h, (j + b.lo[2]) * b.h]
    if not len(C): return print(f"  {p['name']}: nothing of {p['on']} lies below it")
    zz = z[i, j] * side; d = []
    for v in q: # the height of the surface at the dot itself: the plane through what lies round it, a little more where it bulges; a slope must not lift the thing off
        e = C - v; m = (e ** 2).sum(1) < 25
        if m.sum() < 6: d.append(side * zz[np.argmin((e ** 2).sum(1))]); continue
        A = np.c_[np.ones(m.sum()), e[m]]; t = np.linalg.lstsq(A, zz[m], rcond=None)[0]; near_ = (e[m] ** 2).sum(1) < 6; d.append(side * (t[0] + np.clip((zz[m] - A @ t)[near_].max() if near_.any() else 0, 0, 1.5)))
    d = np.array(d, float)
    # something else may lie between (a fold over the scarf, a loop over the belt): up to 9 units further out counts as well
    lo[ax], hi[ax] = (d.min() - 1, d.max() + 11) if far else (d.min() - 11, d.max() + 1); e = dk.Box(lo, hi, 1.5); ins = dk.solid([j for j in range(parts.index(p)) if not parts[j].get('cut') and parts[j]['group'] not in ('hair', 'hands')], parts, e)[0] < 0; ins = np.moveaxis(ins, ax, 2); D_ = e.x.ravel() if ax == 0 else e.d.ravel(); U = [(e.d if ax == 0 else e.x).ravel(), e.y.ravel()]
    for n, v in enumerate(q):
        a, b_ = np.argmin(abs(U[0] - v[0])), np.argmin(abs(U[1] - v[1])); r = np.flatnonzero(ins[a, b_] & ((D_ - d[n]) * side >= 0) & ((D_ - d[n]) * side < 9))
        if len(r): d[n] = (D_[r].max() if far else D_[r].min())
    d = d if len(d) < 3 or p['kind'] in ('tube', 'limb') else np.clip(d, np.median(d) - 12, np.median(d) + 12); thick = p.get('thick', 3.) if p['kind'] == 'plate' else None; p.pop('_line', None)
    for v, a in zip(p['dots'], d):
        if thick is not None: v[2:] = [a + side * thick * p.get('lift', .5)]
        else: r = v[4] if len(v) > 4 and v[4] is not None else max(v[2] * p.get('flat', 1.), .6); v[3:] = [a + side * r * p.get('lift', .3), r]
def ready(cv, quiet=False):
    """The parts as they are built: snapped, hands turned into fingers, mirrored ones doubled. With a body set the body finds its edges there."""
    cb = canvases('canvas_body.npz') if D.get('body_pictures') else {}; out, moved = [], []; bad = []; up = {}
    for p in D['parts']: # layers on layers: distances must reach as far as all of them together
        on = p.get('on') or (); on = [on] if isinstance(on, str) else on; up[p.get('name')] = max([up.get(k, 0) for k in on] or [0]) + (p.get('thick', 3.) if p.get('kind') == 'layer' else 0)
    dk.MARGIN = max(11., max(up.values(), default=0) + 5, max([p.get('blend', 12 if p.get('kind') == 'ball' else 6) for p in D['parts']], default=0) + 2)
    changes = []
    for source, p in zip(D['parts'], json.loads(json.dumps(D['parts']))):
        k = p.get('kind'); need = {'rings': 'rings', 'tube': 'dots', 'limb': 'dots', 'plate': 'dots', 'hand': 'wrist', 'ball': 'size', 'layer': None}
        if k not in need or (need[k] and need[k] not in p) or (k == 'layer' and not ('dots' in p or 'rows' in p)): bad.append(f"{p.get('name')}: kind {k!r} without {need.get(k) or 'dots or rows'}"); continue
        if p.get('joints'): p['_pts'] = [[v[0], v[2], v[1]] for v in p.pop('joints')] # a finger built by hand tells where it bends
        p.setdefault('group', 'body'); snap(p, {**cv, **cb} if cb and p['group'] in BODY else cv, moved) if k != 'hand' else None
        if k in ('rings', 'tube', 'limb'):
            key = 'rings' if k == 'rings' else 'dots'
            for index in p.get('mold_pins', []):
                if not isinstance(index, int) or not 0 <= index < len(p[key]):
                    sys.exit(f"{p['name']}: mold_pins must be zero-based row indices")
                p[key][index] = source[key][index][:]
        changes.extend(mold.refine(p, D, source))
        if p.pop('points_mirror', False) and p.get('points'): p['points'] += [[-v[0]] + v[1:] for v in p['points'] if abs(v[0]) > 1]
        for q in (dk.hand(p) if k == 'hand' else [p]): out.append(q); out += [flipped(q)] if p.get('mirror') else []
    if D.get('face') and not any(p.get('name') == D['face'].get('on', 'head') for p in D['parts']): bad.append(f"face sits on {D['face'].get('on', 'head')!r}, but no part has that name")
    if bad: sys.exit('dots.json: ' + '; '.join(bad))
    twice = sorted({p['name'] for p in out if sum(q['name'] == p['name'] for q in out) > 1}); print('  the same name twice (both are built, one inside the other):', ', '.join(twice)) if twice and not quiet else None
    for p in out:
        if '_raw' in p: dk.raw_line(p)
    for i, p in enumerate(out):
        if p['kind'] == 'layer' or (p.get('on') and p['kind'] in ('tube', 'limb', 'plate') and not (p.get('cut') and 'from' in p)):
            base = [j for j in range(i) if not out[j].get('cut')]; on = p.get('on'); on = [on] if isinstance(on, str) else on
            nm = lambda j: out[j]['name'].rstrip("'").split('.')[0]; p['_on'] = [j for j in base if nm(j) in on or (out[j]['group'] in on and out[j]['group'] not in {nm(k) for k in base})] if on else [j for j in base if out[j]['kind'] != 'layer' and out[j]['group'] == p['group']] or base
            twin = {q['name'] for q in out}; own = [j for j in p['_on'] if not (p['name'].endswith("'") and out[j]['name'] + "'" in twin) and not (p.get('mirror') and not p['name'].endswith("'") and out[j]['name'].endswith("'"))]; p['_on'] = own or p['_on'] # of a pair, the one on its own side
            if p['kind'] == 'layer': g_ = {out[j]['group'] for j in p['_on']}; p['_on'] = sorted(p['_on'] + [j for j in range(min(p['_on'] or [0]), i) if out[j].get('cut') and out[j]['group'] in g_]) if p['_on'] else [] # an opening cut into the garment is an opening for its trims too
            if not p['_on']: sys.exit(f"dots.json: {p['name']} lies on {on}, but no earlier part has that name")
            if p['kind'] != 'layer': rest_on(p, out)
    if not quiet and what in ('show', 'build', 'mold', 'clay', 'reconstruct'):
        print(f"  body molding: {len(changes)} stations adjusted across {len({c['part'] for c in changes})} parts, see mold.json")
        with open(w('mold.json'), 'w', encoding='utf-8') as report:
            json.dump(dict(mode=mold.mode(D.get('mold', 'auto')), mm_per_unit=S*1000, changes=changes), report, indent=2)
    if not quiet: print(f'{len(D["parts"])} parts, {len(out)} with the mirrored ones; {len(moved)} dots snapped, on average {np.mean(moved) if moved else 0:.1f} units ({(np.mean(moved) if moved else 0) * S * 1000:.1f} mm)')
    return out

# ---------------------------------------------------------------- build
def surface(F, box):
    import openvdb as vdb
    g = vdb.FloatGrid(4 * box.h); g.copyFromArray(np.clip(F, -4 * box.h, 4 * box.h), tolerance=0.); P, _, Q = g.convertToPolygons(isovalue=0., adaptivity=0.)
    if not len(Q): return None, None
    T = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]).astype(np.int64); P = (P + box.lo) * box.h; a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    return P, (T if (np.cross(a, b) * c).sum() < 0 else T[:, ::-1]) # x, d, y(down) is a left-handed frame: seen from outside the corners must run the other way round
def dense(P, T): return np.concatenate([P[np.unique(T)], P[T].mean(1), (P[T[:, 0]] + P[T[:, 1]]) / 2, (P[T[:, 1]] + P[T[:, 2]]) / 2, (P[T[:, 2]] + P[T[:, 0]]) / 2])
def splat(c, u, y, n=1):
    m = np.zeros((1060, int(c.x1 - c.x0) + 1), bool); i, j = np.round(u - c.x0).astype(int), np.round(y + 30).astype(int); ok = (i >= 0) & (j >= 0) & (i < m.shape[1]) & (j < 1060); m[j[ok], i[ok]] = True; return shrink(grow(m, n), n)
def outline_fit(P, T, cv, free, rounds=3, calm=None, still=None, guard=None):
    """Pull the model's outline onto the picture's, front and side; what lies inside follows softly."""
    if not free[T].all(1).any(): return P
    P0 = P.copy() if still is not None and still.any() else None
    if guard is not None: traced = P.copy()
    if what == 'reconstruct' and reconstruction[1]:
        # Saturate the second pull. It follows large residuals on stable
        # views without chasing noise around occluded fingertips.
        rounds = 2 if reconstruction[0]['mode']=='humanoid' else 1
    for k in range(rounds):
        for view, ax in (('front', 0), ('side', 1)):
            if view not in cv: continue
            extra = what=='reconstruct' and reconstruction[1] and k>0
            if extra and D.get('_stability',{}).get(view,1.)>.05:
                continue
            c = cv[view]; q = dense(P, T[free[T].all(1)]); m = splat(c, q[:, ax], q[:, 2]); f = blur(m.astype(np.float32), 1.6); gy, gx = np.gradient(f); j, i = np.nonzero(m & ~shrink(m)); n = np.c_[-gx[j, i], -gy[j, i]]; n /= np.linalg.norm(n, axis=1)[:, None] + 1e-9; x, y = i + c.x0, j - 30.; s = np.arange(-14, 14.1, .5); M = c.mask
            t = c.at(M, x[:, None] + n[:, :1] * s, y[:, None] + n[:, 1:] * s) > .5; cross = t[:, :-1] & ~t[:, 1:]; pos = s[:-1] + .25; a = np.where(cross, np.abs(pos), 99); b = np.argmin(a, 1); ok = a[np.arange(len(b)), b] < 13; dist = pos[b]
            A = np.zeros((*m.shape, 3), np.float32); np.add.at(A, (j[ok], i[ok]), np.c_[n[ok] * dist[ok, None], np.ones(ok.sum())]); A = blur(A, 8. if k < 2 else 5.); d = A[..., :2] / (A[..., 2:] + .003); q = sample(d, P[:, ax] - c.x0, P[:, 2] + 30)
            if calm is not None and calm.any() and view == 'side': A = blur(np.dstack([A[..., :2], A[..., 2:]]), 20.); q[calm] = sample(A[..., :2] / (A[..., 2:] + .003), P[calm, ax] - c.x0, P[calm, 2] + 30) # the head follows as a whole: a nose must not become a ridge across the face
            if extra:
                q = 3.*np.tanh(q/3.)*np.array([.78,.34])
            P[:, ax] += q[:, 0]; P[:, 2] += q[:, 1] * (1 if view == 'front' else .4) # hidden parts move along, or they would come out
            if k == rounds - 1: print(f'  outline {view}, round {k + 1}: off by {np.abs(dist[ok]).mean() * S * 1000:.1f} mm on average, {(~ok).mean() * 100:.0f}% of it without a counterpart')
    if guard is not None:
        move = P - traced
        scale = 1. / np.sqrt(1. + np.sum(move * move, axis=1) / 1.5**2)
        P -= move * ((1 - scale) * guard)[:, None]
    if P0 is not None: P[still] = P0[still]
    return P
def face_relief(P, head, f):
    """Nose, lips, chin and eye sockets on the front of the head. With a side picture the profile is read from its outline."""
    x, d, y = P[:, 0], P[:, 1], P[:, 2]; ex, ey, ew, eh = f['eye']; nx, ny = f['nose'][:2]; my, mw = f['mouth'][-1], f.get('mouth_width', ew * 1.1); cy = f['chin'][-1]; n = head & (d < np.median(d[head]))
    row = np.arange(ey - eh * 3, cy + 4, 1.); I = np.flatnonzero(n & (np.abs(x) < 2)); base = np.array([d[I][np.abs(y[I] - r) < 2.5].min() if (np.abs(y[I] - r) < 2.5).any() else np.nan for r in row]); ok = ~np.isnan(base)
    if not ok.any(): return P
    base = np.interp(row, row[ok], base[ok])
    if 'profile' in f: q = np.array(sorted(f['profile'], key=lambda v: v[1]), float); prof = curve(q[:, 1], q[:, 0], row); m = base - prof # dots [d, y] along the face seen from the side
    else: u = cy - ny; t = [ey - eh * 2, ey, (ey * .45 + ny * .55), ny, ny + .16 * u, my - .1 * u, my, my + .13 * u, my + .33 * u, cy - .1 * u, cy + 3]; m = curve(t, np.array([0, .4, 3.4, 8.5, 2., 3.4, 1.6, 3., .4, 2.6, 0]) * f.get('relief', 1.), row)
    wide = curve([ey - eh * 2, ey, ny - 3, ny, ny + 4, my - 4, my, my + 6, cy - 5, cy + 3], [ex * .9, 4, 4.5, 6.5, 6, mw * .7, mw * .95, mw * .7, 13, 16], row); r = np.interp(y, row, m) * np.exp(-(x / np.interp(y, row, wide)) ** 2) * ((y > row[0]) & (y < row[-1])); G = lambda a, b, u, v: np.exp(-((np.abs(x) - a) / u) ** 2 - ((y - b) / v) ** 2)
    r += f.get('relief', 1.) * (1.6 * G(5.2, ny + 1, 2.6, 2.6) - 3.2 * G(ex, ey, ew * 1.05, eh * 1.7) + 2.2 * G(ex, ey, ew * .7, eh * 1.1) - .8 * G(mw, my, 3, 3)); P[n, 1] -= r[n]; return P
def new_face(P, head, f):
    """With a traced profile the whole face gets its form (headform.py); with less, or "form": false, only bumps on the ball."""
    if len(f.get('profile') or ()) < 10 or f.get('form', True) is False or 'chin' not in f: return face_relief(P, head, f)
    x, d, y = P.T; n = np.flatnonzero(head & (d < np.median(d[head]))); rows = np.arange(np.floor(y[n].min()), y[n].max() + 2, 2.); w_ = np.array([np.abs(x[head & (np.abs(y - r) < 2)]).max(initial=0) for r in rows]); w_ = np.convolve(np.pad(w_, 2, 'edge'), [.1, .2, .4, .2, .1], 'valid'); P[n, 1] = headform.form(x[n], y[n], d[n], f, np.interp(y[n], rows, w_)); print('  face: form out of the profile, eyes, nose and mouth'); return P
def off(got, col, lo=.8, hi=1.25):
    """How far a colour is from another one in lighter or darker light."""
    k = np.clip((got * col).sum(-1) / (col @ col + 1e-6), lo, hi); return np.linalg.norm(got - k[..., None] * col, axis=-1)
def distance(m, R=20):
    """Signed distance (pixels, up to R) to the edge of a mask; negative inside."""
    def far(m):
        g = np.where(m, 0, R + 1.).astype(np.float32)
        for _ in range(R): g[1:] = np.minimum(g[1:], g[:-1] + 1); g[:-1] = np.minimum(g[:-1], g[1:] + 1)
        b = g * g
        for d in range(1, R + 1): b[:, d:] = np.minimum(b[:, d:], g[:, :-d] ** 2 + d * d); b[:, :-d] = np.minimum(b[:, :-d], g[:, d:] ** 2 + d * d)
        return np.minimum(np.sqrt(b), R)
    return blur(far(m) - far(~m), 1.)
def shown(g, parts, c, y0, y1, at=None, eye=None):
    """Where the picture shows this group, judged by the colours given to the parts. at: (across, height, part) of everything else, as this picture sees it: a colour only counts near a part that has it, or dark hair is taken for dark tights. eye: (across, height, half width, half height) of an eye: lashes and brows are as dark as hair, so there the surroundings decide."""
    own = np.unique([hexa(p['color']) for p in parts if p['group'] == g and p.get('color')], axis=0); oth = np.unique([hexa(p['color']) for p in parts if p['group'] != g and p.get('color') and not p.get('cut') and dk.reach(p, parts)[0][2] < y1 - 15 and dk.reach(p, parts)[1][2] > y0 + 15], axis=0).reshape(-1, 3)
    if not len(own) or not len(oth): return None
    j0, j1 = max(int((y0 - c.y0) * c.Q), 0), min(int((y1 - c.y0) * c.Q), c.mask.shape[0])
    if j1 <= j0: return None
    q = c.img[j0:j1]; a = np.min([off(q, k, .6, 2.8) for k in own], 0); b = np.full(a.shape, 9., np.float32); tone = {i: tuple(hexa(p['color'])) for i, p in enumerate(parts) if p.get('color')}
    for k in oth:
        e = off(q, k)
        if at is not None: # 16 units around the parts of this colour
            t = np.isin(at[2], [i for i, v in tone.items() if v == tuple(k)]); hw = np.zeros((c.mask.shape[0] // 8 + 1, c.mask.shape[1] // 8 + 1), bool); i, j = ((at[0][t] - c.x0) * c.Q / 8).astype(int), ((at[1][t] - c.y0) * c.Q / 8).astype(int); ok = (i >= 0) & (j >= 0) & (i < hw.shape[1]) & (j < hw.shape[0]); hw[j[ok], i[ok]] = True; hw = grow(hw, max(int(2 * c.Q), 1)); e = np.where(hw.repeat(8, 0).repeat(8, 1)[j0:j1, :c.mask.shape[1]], e, 9.)
        b = np.minimum(b, e)
    v = ((b - a) / (a + b + .02)).astype(np.float32)
    if eye is not None: Y, X = np.mgrid[j0:j1, :c.mask.shape[1]] / c.Q; e = (np.abs(X + c.x0 - eye[0]) < eye[2]) & (np.abs(Y + c.y0 - eye[1]) < eye[3]); f = blur((~e).astype(np.float32), 5 * c.Q); v = np.where(e, blur(np.where(e, 0, v), 5 * c.Q) / np.maximum(f, 1e-3), v).astype(np.float32)
    m = np.zeros(c.mask.shape, bool); m[j0:j1] = blur(v, .8 * c.Q) + .3 * blur(v, 5 * c.Q) > 0; m &= c.mask # where the colour leaves it open, the surroundings decide
    return flood(m, shrink(m, int(2.5 * c.Q)))
def carve(g, F, who, box, parts, cv, rest, restwho):
    """The picture shows pixel by pixel where the hair is: cut away what hides something visible, add what the dots left out."""
    hole = np.full(box.n, dk.FAR, np.float32) # what the dots cut open (the face) stays open: only locks may hang there
    for i, p in enumerate(parts):
        if p['group'] == g and p.get('cut'):
            sl, a = dk.field(i, parts, box)
            if sl is not None: hole[sl] = np.minimum(hole[sl], a)
    F0 = F.copy(); y0, y1 = box.y.ravel()[[0, -1]]; bulk = np.isin(who, [i for i, p in enumerate(parts) if p['kind'] == 'rings']); head = [i for i, p in enumerate(parts) if p['name'] == (D.get('face') or {}).get('on', 'head')]
    if g == 'hair' and head and D.get('scalp', True): h, _ = dk.solid(head, parts, box); low = D['face']['eye'][1] + 12 if D.get('face') else 90; F = dk.smin(F, np.maximum(dk.smax(h - 2.5, box.y - low, 3), -hole), 2.5) # no bald patches
    first = next(i for i, p in enumerate(parts) if p['group'] == g and not p.get('cut')); done = []; lash = None
    if g == 'hair' and head and D.get('face'): ex, ey, ew, eh = D['face']['eye']; q = rest[np.isin(restwho, head) & (np.abs(np.abs(rest[:, 0]) - ex) < 2) & (np.abs(rest[:, 2] - ey) < 2)]; lash = (q[:, 1].min() + 1.2 * ew, ey - 1.2 * eh, 1.6 * ew, min(3.2 * eh, 1.9 * ew)) if len(q) else None # the eye as the side picture shows it, with its brow
    cuts = []; one = np.isin(who, [i for i, p in enumerate(parts) if p.get('alone')]) # the mirrored side picture says nothing about these
    for v, (ax, sg) in VIEW.items():
        c = cv.get(v.rstrip('_'))
        if c is None: continue
        U = (box.d if ax == 0 else box.x).ravel(); X, Y = np.meshgrid(U, box.y.ravel(), indexing='ij'); lay = (lambda a: a[None]) if ax == 0 else (lambda a: a[:, None]); dep = (box.x if ax == 0 else box.d) * sg # grows towards the viewer
        r = int(8 * c.Q); fig = lay(c.at(distance(shrink(grow(c.mask, r), r)), X, Y) / c.Q).astype(np.float32); F = np.where(bulk, dk.smax(F, fig, 1.5), F); m = shown(g, parts, c, y0, y1, (*where(v, rest), restwho), lash if ax == 0 else None)
        if m is None: continue
        sd = lay(c.at(blur(distance(m), 2.5 * c.Q) if ax == 0 else distance(m), X, Y) / c.Q).astype(np.float32); x, y = where(v, rest); n = int(c.x1 - c.x0) + 1; Z = np.full((1060, n), -1e4); i, j = np.clip(np.round(x - c.x0).astype(int), 0, n - 1), np.clip(np.round(y + 30).astype(int), 0, 1059); np.maximum.at(Z, (j, i), rest[:, ax] * sg)
        for _ in range(2): N = np.max([np.roll(Z, s, a) for s, a in ((1, 0), (-1, 0), (1, 1), (-1, 1))], 0); Z = np.where(Z < -999, N, Z)
        has = Z > -999; z = blur(np.where(has, Z, 0).astype(np.float32), 1.5) / np.maximum(blur(has.astype(np.float32), 1.5), 1e-3); z = lay(np.where(sample(has.astype(np.float32), X - c.x0, Y + 30) > .5, sample(z, X - c.x0, Y + 30), -FARZ)).astype(np.float32); cuts.append((v, z, sd, dep)); a = F < 0
        add = np.maximum(sd + .4, np.abs(dep - z - 1.5) - 3) if v != 'side_' or 'side' in cv else None; F = np.where(z > -999, dk.smin(F, np.maximum(np.maximum(add, -sg * box.x if ax == 0 else -99), np.maximum(-hole, F0 - D.get('grow', 6.))), 2.5), F).astype(np.float32); done.append(f'{v} +{(~a & (F < 0)).sum() / max(a.sum(), 1) * 100:.0f}%')
    for v, z, sd, dep in cuts: a = F < 0; F = np.where((z > -999) & ~(one if v == 'side_' else False), np.maximum(F, np.minimum(sd, dep - z + 3)), F); done.append(f'{v} -{(a & (F > 0)).sum() / max(a.sum(), 1) * 100:.0f}%') # where something else shows, nothing of ours stands before it
    print(f'  {g} carved by the picture: ' + '; '.join(done)); return F, first
FARZ = 1e4
def build(quick=False, fine=(), all_fine=False):
    """quick: coarse and fast; fine: these groups at full detail and the rest coarse (work on one region); all_fine: about three times as many triangles."""
    if not D.get('parts'): sys.exit('There are no parts yet: place dots first (parts in dots.json).')
    cv = canvases(); parts = ready(cv); small = {k: lower(c) for k, c in cv.items()}; H = {'hands': .75, 'face': .9, 'hair': 1.2}; H.update({p['group']: 1.2 for p in parts if p['group'].startswith('hair')}); H.update(D.get('voxel', {})); solids = {}; note = []
    names = [g for g in D['order'] if any(p['group'] == g and not p.get('cut') for p in parts)]
    def fill(g):
        ids = [i for i, p in enumerate(parts) if p['group'] == g]; R = [dk.reach(parts[i], parts) for i in ids if not parts[i].get('cut')]; h = H.get(g, 1.5) * (2 if quick or (fine and g not in fine) else .67 if all_fine else 1); lo, hi = np.min([r[0] for r in R], 0), np.max([r[1] for r in R], 0); want = np.prod((hi - lo) / h); most = D.get('cells', 60e6)
        if want > most: h2 = h * (want / most) ** (1 / 3); print(f'  {g}: grid {h2:.2f} instead of {h:.2f}, or it would need {want / 1e6:.0f} million cells'); h = h2; want = most
        with turn: turn.wait_for(lambda: load[0] == 0 or load[0] + want < 160e6); load[0] += want
        try: box = dk.Box(lo, hi, h); return ids, h, box, *dk.solid(ids, parts, box)
        finally:
            with turn: load[0] -= want; turn.notify_all()
    from concurrent.futures import ThreadPoolExecutor; import threading
    turn, load = threading.Condition(), [0.]
    with ThreadPoolExecutor(6) as ex: filled = list(ex.map(fill, names))
    log('solids'); sharp = [g for g in D.get('carve', ['hair']) if g in names]
    for g, (ids, h, box, F, who) in sorted(zip(names, filled), key=lambda q: q[0] in sharp):
        if g in sharp and solids: F, first = carve(g, F, who, box, parts, small, np.concatenate([s[0] for s in solids.values()]), np.concatenate([s[2] for s in solids.values()])); who = np.where(who < 0, first, who); log('carved')
        if what == 'reconstruct' and reconstruction[1]:
            reconstruct.fair_field(F, h)
        P, T = surface(F, box)
        if P is None: print(f'  {g}: empty'); continue
        i = np.clip(np.round(P / h).astype(int) - box.lo, 0, box.n - 1); l = pieces(T, len(P)); n = np.bincount(l[T[:, 0]], minlength=len(P)); T = T[n[l[T[:, 0]]] >= min(60, 60 * (1.5 / h) ** 2)]; solids[g] = [P, T, who[i[:, 0], i[:, 1], i[:, 2]], F, box]; note.append(f'{g} {len(T) // 1000}k')
    solids = {g: solids[g] for g in names if g in solids}
    # what another group covers completely is never seen and only pokes through later
    tint_ = lambda p: hexa(p['color']) if p.get('color') else None; hairs = {p['group'] for p in parts if not p.get('cut') and ft.kind_of(p, tint_(p)) == 'hair'}; D['_hairs'] = sorted(hairs); cloth = {p['group'] for p in parts if not p.get('cut') and (p['kind'] in ('rings', 'layer') or (p['kind'] in ('tube', 'limb') and dk.tube_line(p)[1].max() > 8))} - {'hands'} - hairs; heads = [i for i, p in enumerate(parts) if D.get('face') and p['name'] == D['face'].get('on', 'head')]
    for g, (P, T, who, F, box) in solids.items():
        hid = np.zeros(len(P), bool)
        for k, o in solids.items():
            if k == g: continue
            q = lambda e, F=o[3], b=o[4]: F[tuple(np.clip(np.round((P[ok] + e) / b.h).astype(int) - b.lo, 0, b.n - 1).T)]; i = np.round(P / o[4].h).astype(int) - o[4].lo; ok = ((i > 1) & (i < o[4].n - 2)).all(1); v = q(0); bad = v < (-D.get('poke', 10.) - (20 if g in hairs else 4) if (g in cloth or g in hairs) and names.index(k) < names.index(g) else -D.get('hide', 3.)) # a garment that dips into what it covers stays whole: the inner layer gives way
            hid[np.flatnonzero(ok)[bad]] = True
        hid &= (g not in D.get('keep', [])) & ~np.isin(who, heads); # a gap between two locks looks onto a scalp, not into an empty head
        T = T[~hid[T].all(1)]; u, t = np.unique(T, return_inverse=True); solids[g][:3] = P[u], t.reshape(-1, 3), who[u]
        note.append(f'{g} -{hid.mean() * 100:.0f}%') if hid.mean() > .02 else None
    print('  triangles, and what lay hidden under other groups: ' + ', '.join(note)); solids = {g: s for g, s in solids.items() if len(s[1])}; log('surfaces'); o = 0; Ps, Ts, Ws, Gs, span = [], [], [], [], {}
    for k, (g, s) in enumerate(solids.items()): Ps.append(s[0]); Ts.append(s[1] + o); Ws.append(s[2]); Gs.append(np.full(len(s[1]), k)); span[g] = k; o += len(s[0])
    P, T, who, grp = np.concatenate(Ps).astype(float), np.concatenate(Ts), np.concatenate(Ws), np.concatenate(Gs); nofit = np.array([p.get('fit', True) is False for p in parts] + [False]); fing = [q['_pts'] for q in parts if '_pts' in q and np.mean(q['_pts'], 0)[0] > 0]; n = len(P); P = np.concatenate([P, *fing]) if fing else P; hd = np.zeros(len(P), bool); y0_, y1_ = D.get('head', [0, 200]); vg = np.full(n, -1); vg[T] = grp[:, None]; hd[:n] = np.isin(who, heads) | np.isin(vg, [k for g, k in span.items() if heads and g not in hairs and (g == parts[heads[0]]['group'] and g != 'body' or (P[:n][vg == k][:, 2].min(initial=1e9) > y0_ - 30 and P[:n][vg == k][:, 2].max(initial=0) < y1_ + 25))]); cb = canvases('canvas_body.npz') if D.get('body_pictures') else {}; ib = np.isin(grp, [span[g] for g in BODY if g in span])
    # At the body stage the silhouette often still includes hair. The
    # hairline is not a skull measurement. Fade the limit into the neck.
    guard = None
    protected = heads or [i for i, p in enumerate(parts) if p['name'] == 'head' and p.get('points')]
    if protected and D.get('guard_head', mold.mode(D.get('mold', 'auto')) != 'off'):
        target = parts[protected[0]]
        if target.get('points') or not target.get('snap', D.get('snap', True)):
            scalp = P[:n][np.isin(who, protected)]
            if len(scalp):
                guard = mold.head_guard(P, scalp)
    limited = any('fit_limit' in p for p in parts)
    if limited:
        anchors = P[:n].copy()
    if cb and D.get('fit', True) and ib.any(): u, t = np.unique(T[ib], return_inverse=True); q = P[u]; print('  the body, on its own pictures:'); outline_fit(q, t.reshape(-1, 3), cb, ~nofit[who[u]], calm=hd[u], guard=guard[u] if guard is not None else None); P[u] = q
    own_way = {p['group'] for p in parts} - {p['group'] for p in parts if p.get('fit', True) and not p.get('cut')}; outline_fit(P, T, cv, ~nofit[who], calm=hd, guard=None if hairs else guard, still=np.r_[np.isin(who, [i for i, p in enumerate(parts) if p['group'] in own_way]), np.zeros(len(P) - n, bool)]) if D.get('fit', True) else None # a group whose parts all say "fit": false stays exactly where its dots are
    if limited:
        limits = np.array([p.get('fit_limit', np.inf) for p in parts] + [np.inf], float)[who]
        if np.any(np.isnan(limits) | (limits < 0)):
            sys.exit('fit_limit must be a nonnegative distance in canvas units')
        move = P[:n] - anchors
        scale = np.sqrt(1. + np.sum(move * move, axis=1) / np.maximum(limits, 1e-9)**2)
        P[:n] = anchors + move / scale[:, None]
    if len(fing) >= 5: # the skeleton stage wants the finger joints, thumb first; here they are known
        J = P[n:].reshape(-1, 4, 3)[:5]; J = J[[4, 0, 1, 2, 3]]; txt = 'HAND = [' + ',\n        '.join('[' + ', '.join('(%.4f, %.4f, %.4f)' % (a[0] * S, a[1] * S, (1000 - a[2]) * S) for a in f_) + ']' for f_ in J) + ']'; open(w('clay_hand.txt' if what == 'clay' else 'reconstruction_hand.txt' if what == 'reconstruct' and 'publish' not in REST else 'hand.txt'), 'w').write(txt); print('for character.py:\n' + txt)
    if len(fing)>=5 and what=='reconstruct':
        D['_hand_joints']=[[[x*S,d*S,(1000-y)*S] for x,d,y in row] for row in J]
    P = P[:n]; f = D.get('face') or {}
    hp = [i for i, p in enumerate(parts) if D.get('face') and p['name'] == D['face'].get('on', 'head')]
    if hp and not parts[hp[0]].get('points'): P = new_face(P, np.isin(who, hp), D['face']) if np.isin(who, hp).any() else P; log('face') # with dots of its own the face needs no guess
    E = edges(T); nb = around(E, len(P))
    for _ in range(2): P += (nb(P) - P) * .5; P -= (nb(P) - P) * .52 # takes the voxel steps off without shrinking
    correction = mold.surface(P, T, who, parts, D, normals)
    if correction:
        print(f"  skin fairing: {correction['vertices']} vertices, mean {correction['mean']*S*1000:.3f} mm, max {correction['maximum']*S*1000:.2f} mm")
    # Preserve painted eye and muzzle features at animal scale. Existing
    # authored meshes already have their own choice of local resolution.
    if what=='reconstruct' and reconstruction[1] and reconstruction[0]['mode']=='quadruped':
        mask = np.isin(who,[i for i,p in enumerate(parts) if p['name'] in ('head','muzzle')])
        if mask.any():
            mask &= P[:,1] < np.median(P[mask,1])
            P,T,mask,src,(who,) = ft.refine(P,T,mask,who)
            grp = grp[src]
    zone = np.isin(who, hp)
    if zone.any(): # finer triangles where eyes, nose and lips are; they are smoothed only well inside, or the border would show as a line
        y0_, y1_, x1_ = f['eye'][1] - 6 * f['eye'][3], f['chin'][-1] + 3, f['eye'][0] + 2.4 * f['eye'][2]; zone &= (P[:, 1] < np.median(P[zone, 1])) & (P[:, 2] > y0_ - 4) & (P[:, 2] < y1_ + 4) & (np.abs(P[:, 0]) < x1_ + 4)
        for _ in range(1 if quick or (fine and 'body' not in fine) else 2):
            P, T, zone, src, (who,) = ft.refine(P, T, zone, who); grp = grp[src]; i = np.flatnonzero(zone[T].any(1)); u, t = np.unique(T[i], return_inverse=True); nb_ = around(edges(t.reshape(-1, 3)), len(u)); q = P[u]; k = ss(0, 4, np.minimum(np.minimum(q[:, 2] - y0_, y1_ + 2 - q[:, 2]), x1_ - np.abs(q[:, 0])))[:, None] * zone[u][:, None]
            for _ in range(3): q = q + (nb_(q) - q) * .5 * k; q = q - (nb_(q) - q) * .51 * k
            P[u] = q
        if f.get('eyes') or f.get('lips'): P = ft.carve_face(P, np.isin(who, hp), f)
    keep_ = {g: [None, None, None, *s[3:]] for g, s in solids.items()}
    if what in ('clay','reconstruct'):
        return finish(P, T, grp, who, keep_, cloth, hairs, parts, cv, small, all_fine, None)
    with open(w('shape.pkl'), 'wb') as f_: pickle.dump(dict(P=P, T=T, grp=grp, who=who, solids=keep_, cloth=cloth, hairs=hairs, HAND=open(w('hand.txt')).read() if len(fing) >= 5 else None), f_, 4)
    finish(P, T, grp, who, keep_, cloth, hairs, parts, cv, small, all_fine, open(w('hand.txt')).read() if len(fing) >= 5 else None)
def again():
    """Relief, order of the layers and colours once more on the shape of the last build: for trying out relief, colours and pictures without waiting for the shape."""
    if not os.path.exists(w('shape.pkl')): sys.exit('Build first: there is no shape yet.')
    cv = canvases(); parts = ready(cv, True); s = pickle.load(open(w('shape.pkl'), 'rb'))
    if s['who'].max() >= len(parts): sys.exit('The dots have changed since the last build: build first.')
    D['_hairs'] = sorted(s['hairs']); finish(s['P'], s['T'], s['grp'], s['who'], s['solids'], s['cloth'], s['hairs'], parts, cv, {k: lower(c) for k, c in cv.items()}, False, s['HAND'])
def finish(P, T, grp, who, solids, cloth, hairs, parts, cv, small, all_fine, HAND):
    N = -unit_normals(P, T); amount = np.array([p.get('relief', 0.) for p in parts] + [0.])[who]
    if amount.any():
        a_ = amount[:, None].copy(); nb_a = around(edges(T), len(P))
        for _ in range(6): a_ += (nb_a(a_) - a_) * .6
        amount = np.where(amount > 0, a_[:, 0], 0) # no step where two parts of one group meet
    if amount.any(): P = P + (from_light(P, T, N, grp, amount, who, parts, cv if all_fine else small, list(solids), hairs) if D.get('light', True) else N * (amount * grooves(P, T, N, grp, amount, who, parts, cv if all_fine else small))[:, None]); N = -unit_normals(P, T); log('relief')
    if what!='reconstruct' or (len(solids)>1 and not reconstruction[1]):
        P, T, grp, who = in_order(P, T, N, grp, who, list(solids), solids, cloth | hairs, hairs, parts, cv)
        N = -unit_normals(P, T)
    log('layers in order')
    P, T, grp, who, N = no_scraps(P, T, grp, who, N); names_ = list(solids)
    if SHEETS:
        parts = [*parts, *SHEETS]; first = len(parts) - len(SHEETS); order = [*D.get('order', []), *[p['group'] for p in SHEETS]]; base = P, T, grp, who, list(names_); add_ = []
        for i, X, t in sheets.build(SHEETS, *base, parts[:first]):
            g = SHEETS[i]['group']; names_.append(g) if g not in names_ else None; add_.append((X, t, np.full(len(t), names_.index(g)), np.full(len(X), first + i)))
        for X, t, g, w_ in add_: T = np.concatenate([T, t + len(P)]); P = np.concatenate([P, X]); grp = np.concatenate([grp, g]); who = np.concatenate([who, w_])
        N = -unit_normals(P, T); log(f'surfaces along the dots: {len(add_)} pieces, {sum(len(a[1]) for a in add_) // 1000}k triangles')
    if D.get('lift_small'):
        import clips
        P=clips.lift_small(P,T,grp,names_,parts,D)
        N=-unit_normals(P,T)
    if what == 'reconstruct':
        P = reconstruct.finish(P,T,who,parts,cv,reconstruction,D,seen,FRAME)
        if 'publish' not in REST:
            return
        N = -unit_normals(P,T)
    if what == 'clay':
        return clay(P, T, grp, names_, who)
    if what!='reconstruct':
        import sheetcheck
        labels=np.array([p['name'] for p in parts]+['unknown'])[who]
        sheetcheck.save_check(cv,P,T,D,labels,parts,meshes={str(n):int((grp==i).sum()) for i,n in enumerate(names_)})
    LAB.update(names=[p['name'] for p in parts], who=who, HAND=HAND, parts=parts); colour(P, T, N, who, grp, cv, parts, names_); compare(cv)
def clay(P, T, grp, names, who):
    """Same assembled surface as Quick, without a colour pass or changes to the base."""
    empty()
    X = np.c_[P[:, 0], P[:, 1], 1000 - P[:, 2]] * S
    for g, name in enumerate(names):
        ids, faces = np.unique(T[grp == g], return_inverse=True)
        if len(ids): add(name, mesh(name, X[ids], faces.reshape(-1, 3)))
    np.savez(w('clay.npz'), X=X, T=T, grp=grp, names=names, lab=who[T[:, 0]])
    bpy.ops.wm.save_as_mainfile(filepath=w('clay.blend'))
    log(f'clay: {len(T):,} triangles')
    studio('clay')
    H = D['height']
    sheet([[shot((0, 0, H*.5, angle, 2, H*1.06, 560, 960, max(3., 2*H)))
            for angle in (0, 40, 90, 150)]], w('clay.png'))

def no_scraps(P, T, grp, who, N):
    """Ordering the layers can leave a few loose triangles of an inner one standing: a dot of hair on a cheek. Crumbs under 6 square units go, unless the whole part is that small."""
    l = pieces(T, len(P))[T[:, 0]]; a = np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1) / 2; size_ = np.bincount(l, a, len(P)); whole = np.bincount(who[T[:, 0]] + 1, a, who.max() + 2); keep = (size_[l] > 6) | (whole[who[T[:, 0]] + 1] < 60)
    if keep.all(): return P, T, grp, who, N
    u, t = np.unique(T[keep], return_inverse=True); print(f'  loose scraps taken away: {len(np.unique(l[~keep]))}'); return P[u], t.reshape(-1, 3), grp[keep], who[u], N[u]
def in_order(P, T, N, grp, who, names, solids, outer, sharp, parts, cv, gap=1.8, R=14., deep=22.):
    """The layers in their order once everything has its final place: a point of an inner layer that came out is pushed back under the outer one, unless a picture
    shows the inner colour there. What lies well inside is taken out: it costs triangles and comes through as soon as the model is reduced or moves."""
    from mathutils.bvhtree import BVHTree
    vg = np.full(len(P), -1); vg[T] = grp[:, None]; own = np.array([hexa(p['color']) if p.get('color') else (np.nan,) * 3 for p in parts] + [(np.nan,) * 3]); vis = seen(P, N, cv); trees = {}; gone = np.zeros(len(P), bool); note = []; f = D.get('face'); face = np.zeros(len(P), bool)
    look = [(q > .2, c.at(c.img, *where(v, P))) for v, (q, c) in vis.items()]
    if f: hp = [i for i, p in enumerate(parts) if p['name'] == f.get('on', 'head')]; ex, ey, ew, eh = f['eye']; m = np.isin(who, hp); face = m & (P[:, 1] < np.median(P[m, 1]) - 4) & (N[:, 1] < -.35) & (P[:, 2] > ey - 6 * eh) & (np.abs(P[:, 0]) < ex + 2.6 * ew) if m.any() else face
    for a in range(len(names) - 2, -1, -1): # from the outside in, so that every layer goes under those that are settled
        mine = np.flatnonzero((vg == a) & ~face); push = np.zeros(len(P)); cover = np.zeros(len(P), bool)
        for b in range(a + 1, len(names)):
            if names[b] not in outer or not len(mine) or {names[a], names[b]} <= set(D.get('_hairs', [])): continue # locks of hair are neighbours, not layers of cloth
            F, box = solids[names[b]][3:5]; i = np.round(P[mine] / box.h).astype(int) - box.lo; ok = ((i >= 0) & (i < box.n)).all(1); k = mine[ok]; k = k[np.abs(F[tuple(i[ok].T)]) < deep + 13]
            if not len(k): continue
            if b not in trees: t = T[grp == b]; u, t = np.unique(t, return_inverse=True); t = t.reshape(-1, 3); trees[b] = BVHTree.FromPolygons(P[u].tolist(), t.tolist()), who[u][t[:, 0]]
            tree, lab = trees[b]; deep_ = deep + 10 if names[b] in sharp else deep; A = (P[k] + N[k] * R).tolist(); B = (-N[k]).tolist(); hit = [tree.ray_cast(p, d, R + deep_) for p, d in zip(A, B)]; yes = np.array([q[0] is not None for q in hit]); k = k[yes]; hit = [q for q in hit if q[0] is not None]
            if not len(k): continue
            h = R - np.array([q[3] for q in hit]); up = -(np.array([q[1][:] for q in hit]) * N[k]).sum(1); part = lab[[q[2] for q in hit]]; is_in = np.where(up > .4, h, np.where((up < 0) & (h > 0), R, np.nan)); real = np.zeros(len(k), bool); known = np.zeros(len(k), bool)
            for q, got in look: z = q[k]; d0, d1 = ramp(got[k], own[who[k]], .6, 1.8), ramp(got[k], own[part], .6, 1.8); real |= z & (d0 < .14) & (d0 <= d1); known |= z & (d1 < .6 * d0)
            like = np.linalg.norm(own[who[k]] - own[part], axis=1) < .17 # nearly the same colour: the pictures cannot tell, and nobody would see it
            use = ~np.isnan(is_in) & ~real & ((is_in > -10) | known) & ~(like & (is_in < 0)); k, h = k[use], is_in[use]; push[k] = np.maximum(push[k], gap - h); cover[k] = True
        if push.any():
            j = np.flatnonzero(grp == a); u, t = np.unique(T[j], return_inverse=True); nb = around(edges(t.reshape(-1, 3)), len(u)); q = push[u][:, None]; n = int((q > gap + .2).sum())
            for _ in range(3): q = np.minimum(q, nb(q) * 1.6 + .3) # a single point that asks for much is noise
            need = q.copy()
            for _ in range(8): q = np.maximum(nb(q), need)
            q[face[u]] = 0; P[u] -= N[u] * q; c = cover[u].astype(np.float32)[:, None];
            for _ in range(6): c = np.minimum(c, nb(c))
            gone[u] = np.zeros(len(u), bool) if names[a] in D.get('keep', []) else c[:, 0] > .97 if names[a] != 'body' or not f else (c[:, 0] > .97) & ~np.isin(who[u], hp); note.append(f'{names[a]} {n}') if n > 40 else None
    keep = ~gone[T].all(1); print('  came out from under another layer and went back (points): ' + (', '.join(note) or 'none') + f'; {100 - keep.mean() * 100:.0f}% of the triangles lay under others and are gone'); u, t = np.unique(T[keep], return_inverse=True); return P[u], t.reshape(-1, 3), grp[keep], who[u]
def grooves(P, T, N, grp, amount, who, parts, cv):
    """-1 .. 1 for every point: dark lines of the picture (strands, folds, seams) go in, light ridges come out. Every group reads only the
    pixels that show it and have its colour, or a hand would print itself on the thigh behind it."""
    gv = np.zeros(len(P), int); gv[T.ravel()] = np.repeat(grp, 3); h, t = np.zeros(len(P)), np.zeros(len(P)); jobs = []
    for v, (q, c) in seen(P, N, cv).items():
        x, y = where(v, P); U, V = c.uv(x, y); L = c.img @ np.array([.3, .59, .11], np.float32); r = int(np.ceil(1.6 * c.Q)); pad = int(12 * c.Q)
        def one(g, q=q, c=c, U=U, V=V, L=L, r=r, pad=pad):
            m = np.flatnonzero((gv == g) & (q > 0) & (amount > 0)); tint = np.unique([hexa(parts[i]['color']) for i in np.unique(who[gv == g]) if parts[i].get('color')], axis=0)
            if len(m) < 50 or not len(tint): return
            a0, b0 = max(int(U[m].min()) - pad, 0), max(int(V[m].min()) - pad, 0); a1, b1 = min(int(U[m].max()) + pad, L.shape[1]), min(int(V[m].max()) + pad, L.shape[0]); sub = (slice(b0, b1), slice(a0, a1)); z = np.zeros((b1 - b0, a1 - a0), bool); i, j = np.round(V[m] - b0).astype(int), np.round(U[m] - a0).astype(int); ok = (i >= 0) & (j >= 0) & (i < z.shape[0]) & (j < z.shape[1])
            if not ok.any(): return
            z[i[ok], j[ok]] = True; z = shrink(grow(z, r), r + 1) & c.mask[sub] & (np.min([off(c.img[sub], k, .3, 3.5) for k in tint], 0) < .25); f = z.astype(np.float32); l = L[sub] * f; k = lambda s: blur(l, s * c.Q) / np.maximum(blur(f, s * c.Q), .03); hi = .5 * (k(.5) - k(2.2)) + k(1.2) - k(7) + .4 * (k(3) - k(14)); hi *= np.clip(blur(f, 1.5 * c.Q) * 2 - 1, 0, 1)
            return m, q[m] * sample(hi, U[m] - a0, V[m] - b0), q[m]
        jobs += [(one, g) for g in np.unique(gv[amount > 0])]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:
        for a in ex.map(lambda j: j[0](j[1]), jobs):
            if a: h[a[0]] += a[1]; t[a[0]] += a[2]
    return np.clip(h / np.maximum(t, .3) / .10, -1, 1)
def from_light(P, T, N, grp, amount, who, parts, cv, names_, hairs):
    """Folds, strands and muscles out of the shading of the pictures (shading.py): how far every point moves. Each group reads only the pixels that show it and have its colour."""
    import shading as sh; gv = np.zeros(len(P), int); gv[T.ravel()] = np.repeat(grp, 3); move, tot = np.zeros((len(P), 3)), np.zeros(len(P)); jobs = []
    for v, (q, c) in seen(P, N, cv).items():
        ax, sg = VIEW[v]; mir = -1. if v == 'side_' else 1.; x, y = where(v, P); U, V = c.uv(x, y); n_ = np.stack([N[:, 1] if ax == 0 else N[:, 0], N[:, 2], N[:, ax] * sg], 1); pad = int(6 * c.Q); r = int(np.ceil(1.6 * c.Q))
        def one(g, q=q, c=c, U=U, V=V, n_=n_, v=v, ax=ax, sg=sg, pad=pad, r=r):
            m = np.flatnonzero((gv == g) & (q > 0) & (amount > 0)); tint = np.unique([hexa(parts[i]['color']) for i in np.unique(who[gv == g]) if parts[i].get('color')], axis=0)
            if len(m) < 200 or not len(tint): return
            a0, b0 = max(int(U[m].min()) - pad, 0), max(int(V[m].min()) - pad, 0); a1, b1 = min(int(U[m].max()) + pad, c.mask.shape[1]), min(int(V[m].max()) + pad, c.mask.shape[0]); sub = (slice(b0, b1), slice(a0, a1)); shape = (b1 - b0, a1 - a0); i, j = np.round(V[m] - b0).astype(int), np.round(U[m] - a0).astype(int); ok = (i >= 0) & (j >= 0) & (i < shape[0]) & (j < shape[1])
            if ok.sum() < 200: return
            k = i[ok] * shape[1] + j[ok]; cnt = np.bincount(k, minlength=shape[0] * shape[1]).reshape(shape).astype(np.float32); n = np.stack([np.bincount(k, n_[m[ok], e], minlength=shape[0] * shape[1]).reshape(shape) for e in range(3)], 2).astype(np.float32); am = np.bincount(k, amount[m[ok]], minlength=shape[0] * shape[1]).reshape(shape).astype(np.float32); hgt = np.bincount(k, P[m[ok], ax] * sg, minlength=shape[0] * shape[1]).reshape(shape).astype(np.float32)
            z = shrink(grow(cnt > 0, r), r + 1) & c.mask[sub]; f = z.astype(np.float32); have = blur(cnt, .8 * c.Q) + 1e-4; n = blur(n, .8 * c.Q) / have[..., None]; am = blur(am, .8 * c.Q) / have; hgt = blur(hgt, .8 * c.Q) / have; n /= np.linalg.norm(n, axis=2)[..., None] + 1e-6
            img = c.img[sub]; e = np.stack([off(img, t, .25, 3.5) for t in tint], 0); w_ = tint[e.argmin(0)]; s = (img * w_).sum(2) / ((w_ * w_).sum(2) + 1e-6); like = np.clip(1.6 - e.min(0) / .10, 0, 1) * f; inner = np.clip(blur(f, 1.2 * c.Q) * 2 - 1, 0, 1); wt = like * inner * np.clip(n[..., 2] * 2.5 - .5, 0, 1)
            if (wt > .3).sum() < 150: return
            t = np.flatnonzero(wt.ravel() > .3); t = t[::max(len(t) // 20000, 1)]; return dict(m=m, g=g, hgt=hgt, a0=a0, b0=b0, ax=ax, sg=sg, c=c, s=s, n=n, wt=wt, inner=inner, z=z, am=am, t=t, v=v)
        def two(d, a):
            K = {**dict(wide=16., line=4., deep=9., lam=.001, mu=.004, band=16., own=1., most=4., blunt=2), **(dict(line=5., deep=22., own=.25, band=9., lam=.004, blunt=1) if names_[d['g']] in hairs else {}), **D.get('shade', {}), **(D.get('shade_hair', {}) if names_[d['g']] in hairs else {})}
            m, a0, b0, ax, sg, c, s, n, wt, inner, z, am, t = (d[k] for k in ('m', 'a0', 'b0', 'ax', 'sg', 'c', 's', 'n', 'wt', 'inner', 'z', 'am', 't')); B, X, Y, Z = sh.harmonics(n); s0 = B @ a; size_ = np.median(s.ravel()[t]) / max(np.median(s0.ravel()[t]), .05); s = s / size_; res = s - s0 # the light is the same for all, how light the cloth is only a factor
            nz = np.clip(n[..., 2], .25, 1); T_ = (X @ a) * n[..., 0] + (Y @ a) * n[..., 1] + (Z @ a) * n[..., 2]; gx, gy = ((X @ a) - T_ * n[..., 0]) * nz, ((Y @ a) - T_ * n[..., 1]) * nz # what a slope does to the brightness, seen from the viewer
            low = lambda u, d: blur(u * wt, d * c.Q) / np.maximum(blur(wt, d * c.Q), .03); wide = K['wide']; hi = np.clip(low(res, .45) - low(res, wide), -.22, .22) * inner
            dark = low(res, .5) - low(res, K['line']); dark = np.clip(dark * K['deep'], -K['most'] * .8, K['most'] * .5) * inner # a dark line is a place the light does not reach
            h = sh.solve(hi, gx, gy, wt, dark * c.Q, K['lam'], K['mu'], z) / c.Q; h = np.clip(h, -K['most'], K['most']) * np.clip(am, 0, 2); h = h - low(h, K['band'])
            if K['own'] < 1: f_ = z.astype(np.float32); own = d['hgt'] - blur(d['hgt'] * f_, K['band'] * c.Q) / np.maximum(blur(f_, K['band'] * c.Q), .03); h = h - (1 - K['own']) * np.clip(own, -3, 3) # locks made of dots never lie quite where the picture has them: its own win
            h = h * inner
            return m, h, a0, b0, ax, sg, a, float(np.abs(h[z]).mean())
        jobs += [(one, two, g, v) for g in np.unique(gv[amount > 0])]
    from concurrent.futures import ThreadPoolExecutor
    vis = seen(P, N, cv); note = []
    with ThreadPoolExecutor(8) as ex:
        first = list(ex.map(lambda j: j[0](j[2]), jobs)); light = {}
        for v in {j[3] for j in jobs}: # one light for the whole figure: a trouser leg alone does not show what comes from above
            q = [d for d, j in zip(first, jobs) if d and j[3] == v]
            if not q: continue
            size_ = [np.median(d['s'].ravel()[d['t']]) for d in q]
            for _ in range(4): a = sh.learn(np.concatenate([d['s'].ravel()[d['t']] / k for d, k in zip(q, size_)]), np.concatenate([d['n'].reshape(-1, 3)[d['t']] for d in q]), np.concatenate([d['wt'].ravel()[d['t']] for d in q]), .004); size_ = [np.median(d['s'].ravel()[d['t']]) / max(np.median(sh.harmonics(d['n'].reshape(-1, 3)[d['t']])[0] @ a), .05) for d in q]
            light[v] = a; print(f'  light {v}: across {a[1]:+.2f}, from below {a[2]:+.2f}, from the viewer {a[3]:+.2f}')
        for (_, _, g, v), r in zip(jobs, ex.map(lambda k: jobs[k][1](first[k], light[jobs[k][3]]) if first[k] else None, range(len(jobs)))):
            if not r: continue
            m, h, a0, b0, ax, sg, a, much = r; q, c = vis[v]; U, V = c.uv(*where(v, P[m])); d = sample(h, U - a0, V - b0); k = q[m] ** 1.5; move[m, ax] += k * d * sg; tot[m] += k; note.append(f'{names_[g]} {v} {much:.2f}')
    print('  shape from light, units on average: ' + ', '.join(note)); out = move / np.maximum(tot, .12)[:, None]; E = edges(T); nb = around(E, len(P))
    for _ in range(2): out += (nb(out) - out) * .5
    return out
def unit_normals(P, F): return normals(P, F)
def where(v, P): return (P[:, 1] if v.startswith('side') else P[:, 0]), P[:, 2]
LAB = {}
VIEW = dict(front=(1, -1), back=(1, 1), side=(0, 1), side_=(0, -1))
def seen(P, N, cv, tol=3.5):
    """For every view: how squarely a point faces it, 0 where something else is in front. The side picture also serves the other side."""
    out = {}
    for v, (ax, sg) in VIEW.items():
        c = cv.get(v.rstrip('_'))
        if c is None: continue
        x, y = where(v, P); i, j = np.clip(np.round(x - c.x0).astype(int), 0, int(c.x1 - c.x0)), np.clip(np.round(y + 30).astype(int), 0, 1059); z = P[:, ax] * sg; Z = np.full((1060, int(c.x1 - c.x0) + 1), -1e9); np.maximum.at(Z, (j, i), z); Q = Z.copy()
        for a, b in ((0, 1), (0, -1), (1, 1), (1, -1)): Q = np.maximum(Q, np.roll(Z, b, a))
        from matte import depth_disk
        wide = depth_disk(Z)
        f = np.clip(N[:, ax] * sg, 0, 1); out[v] = (f ** 2 * (z > Q[j, i] - tol - 2 * np.sqrt(1 - f * f) / np.maximum(f, .3)) * (z > wide[j, i] - 14) * (f > .12), c)
    return out
def hexa(s): return np.array([int(s.lstrip('#')[i:i + 2], 16) / 255 for i in (0, 2, 4)])
def ramp(got, col, lo, hi): k = np.clip((got * col).sum(1) / ((col * col).sum(1) + 1e-6), lo, hi); return np.linalg.norm(got - k[:, None] * col, axis=1)
def stray(C, v, c, page, grp, part, parts, seen_):
    """Places where the picture shows the colour of a neighbour and not that of the part itself: outlines never match to the pixel."""
    own = np.array([hexa(p['color']) if p.get('color') else (np.nan,) * 3 for p in parts]); x, y = where(v, C); got = c.at(page, x, y); d0 = ramp(got, own[part], .6, 2.8); e = np.linalg.norm(own[part] - c.img[2, 2], axis=1); bad = np.linalg.norm(got - c.img[2, 2], axis=1) < np.where(e > .9, .5, np.where(e > .4, .12, 0)); i, j = np.round(x - c.x0).astype(int), np.round(y + 30).astype(int); shape = (1060, int(c.x1 - c.x0) + 1); G = np.full(shape, -1, int); k = np.flatnonzero(seen_ > 0); k = k[(i[k] >= 0) & (i[k] < shape[1]) & (j[k] >= 0) & (j[k] < 1060)]; ax, sg = VIEW[v]; k = k[np.argsort(C[k, ax] * sg, kind='stable')]; G[j[k], i[k]] = part[k]; gp = np.array([parts[q]['group'] for q in range(len(parts))] + ['']); gn = np.unique(gp, return_inverse=True)[1]
    look = np.flatnonzero((seen_ > 0) & (d0 > .10)); i_, j_, g_, h_, e_ = i[look], j[look], got[look], gn[part[look]], d0[look]
    for r in (3, 6, 10, 16, 24, 36):
        for a in range(8):
            n = G[np.clip(j_ + int(round(r * math.sin(a * math.pi / 4))), 0, 1059), np.clip(i_ + int(round(r * math.cos(a * math.pi / 4))), 0, shape[1] - 1)]; ok = (n >= 0) & (gn[n] != h_); d1 = ramp(g_, own[np.maximum(n, 0)], .8, 1.25); bad[look[ok & (d1 < (.8 if r < 12 else .6) * e_)]] = True
    f = D.get('face')
    if f and v == 'front': ex, ey, ew, eh = f['eye']; bad &= ~(np.isin(part, [q for q, p in enumerate(parts) if p['name'] == f.get('on', 'head')]) & (np.abs(np.abs(x) - ex) < ew * 1.7) & (y > ey - 5 * eh) & (y < ey + 2 * eh)) # eyes and brows are meant to differ
    q, r = np.clip(j, 0, 1059), np.clip(i, 0, shape[1] - 1); k = seen_ > 0; num, den = np.zeros(shape, np.float32), np.zeros(shape, np.float32); np.add.at(num, (q[k], r[k]), bad[k]); np.add.at(den, (q[k], r[k]), 1); return (blur(num, 1.8) / np.maximum(blur(den, 1.8), 1e-4))[q, r] # one decision for a whole patch, no speckles
def foreign(W, got, C, part, parts):
    """Hair in a picture where the model has skin, and the other way round: an outline a pixel off prints crumbs of one on the other. Such a picture is not believed there."""
    tint = [hexa(p['color']) if p.get('color') else None for p in parts]; kinds = [ft.kind_of(p, t) for p, t in zip(parts, tint)]; f = D.get('face'); y0, y1 = D.get('head', [0, 200]); ours = {k: np.unique([t for t, q in zip(tint, kinds) if q == k and t is not None], axis=0) for k in ('hair', 'skin')}
    if not len(ours['hair']) or not len(ours['skin']): return
    for a, b in (('hair', 'skin'), ('skin', 'hair')):
        m = np.isin(part, [i for i, q in enumerate(kinds) if q == a]) & (C[:, 2] < y1 + 60)
        if a == 'skin' and f: ex, ey, ew, eh = f['eye']; m &= ~((np.abs(C[:, 0]) < ex + 2.2 * ew) & (C[:, 1] < 0) & (C[:, 2] > ey - 7 * eh) & (C[:, 2] < ey + 2.5 * eh)); mx, my = f.get('mouth', [0, y1])[:2]; m &= ~((np.abs(C[:, 0] - mx) < f.get('mouth_width', 9) * 2) & (C[:, 1] < 0) & (np.abs(C[:, 2] - my) < 8)) # lashes, brows and lips are meant to differ
        k = np.flatnonzero(m)
        for j, g in enumerate(got):
            i = k[W[k, j] > 0]
            if len(i): W[i[np.min([off(g[i], t, .5, 1.6) for t in ours[b]], 0) < .7 * np.min([off(g[i], t, .5, 1.6) for t in ours[a]], 0)], j] = 0
def one_light(P, T, C, W, part, grp, got, cell=2.5):
    """Every picture has its own light, so the same cheek is lighter in one than in the other. Where two pictures show the same place their difference is known; it is spread
    from there over the surface, so that all agree in the broad tones and the best view keeps its fine detail. Works on small patches of the surface (cell units wide)."""
    n = -np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); side = np.abs(n).argmax(1) * 2 + (n[np.arange(len(n)), np.abs(n).argmax(1)] > 0); q = np.round(C / cell).astype(np.int64) + 600
    code = ((((grp.astype(np.int64) * 4096 + part) * 8 + side) * 2048 + q[:, 0]) * 2048 + q[:, 1]) * 2048 + q[:, 2]; u, node = np.unique(code, return_inverse=True); node = node.ravel(); M = len(u); area = np.bincount(node, minlength=M).astype(np.float32)
    first = np.full(len(P), -1); first[T.ravel()] = np.repeat(node, 3); e = np.sort(np.c_[np.repeat(node, 3), first[T.ravel()]], 1); e = np.unique(e[e[:, 0] != e[:, 1]], axis=0); nb = around(e, M); mean = lambda v, w=None: np.stack([np.bincount(node, v[:, k] if w is None else v[:, k] * w, minlength=M) for k in range(v.shape[1])], 1).astype(np.float32)
    A = mean(W); wn = A / area[:, None]; soft = wn.copy()
    for _ in range(10): soft += (nb(soft) - soft) * .6
    share = soft * (wn > .01); share /= np.maximum(share.sum(1), 1e-4)[:, None]; cols = [mean(g, W[:, j]) / np.maximum(A[:, j], 1e-4)[:, None] for j, g in enumerate(got)]; mix = sum(s[:, None] * c for s, c in zip(share.T, cols)); out = []
    def fine(v, turns=5): # from patches back to triangles without steps
        a = np.zeros((len(P), v.shape[1]), np.float32); cnt = np.bincount(T.ravel(), minlength=len(P)).astype(np.float32) + 1e-6
        for k in range(v.shape[1]): a[:, k] = np.bincount(T.ravel(), np.repeat(v[node, k], 3), minlength=len(P)) / cnt
        for _ in range(turns): a += (nbP(a) - a) * .7
        return a[T].mean(1)
    nbP = around(edges(T), len(P)); others = wn.sum(1)[:, None] - wn
    unlike = np.zeros(M, np.float32) # two pictures that show different things at one place (a gem, and the gold beside it) say nothing about the light: there the better one alone counts
    for j in range(W.shape[1]):
        rest_ = (mix - share[:, j:j + 1] * cols[j]) / np.maximum(1 - share[:, j:j + 1], .02); k_ = np.clip((cols[j] * rest_).sum(1) / ((rest_ * rest_).sum(1) + 1e-6), .5, 1.8)[:, None]; both = np.minimum(share[:, j], 1 - share[:, j]) > .03; apart = np.where(both, ss(.05, .13, np.linalg.norm(cols[j] - k_ * rest_, axis=1)), 0); unlike = np.maximum(unlike, apart)
        know = (np.minimum(wn[:, j], others[:, j]) > .02) * np.sqrt(np.clip(wn[:, j] * others[:, j], 0, 1)) * (1 - apart); v = np.clip(mix - cols[j], -.3, .3) * know[:, None]; k_ = know[:, None].astype(np.float32)
        for _ in range(28): v = v + (nb(v) - v) * .7; k_ = k_ + (nb(k_) - k_) * .7
        out.append(fine(v / (k_ + .012)).astype(np.float32))
    keep = fine(soft); W2 = np.where(W > .01, keep, 0); W2 = (W2 / np.maximum(W2.max(1), 1e-6)[:, None]) ** (2 + 10 * np.clip(fine(unlike[:, None], 2), 0, 1)); W2 = W2 / np.maximum(W2.sum(1), 1e-6)[:, None] * np.minimum(W.sum(1), 1)[:, None]
    def net(m, have, col, miss):
        """Colours of the triangles 'miss' of one part: the seen ones flow into them over the surface."""
        a = np.zeros(M, np.float32); v = np.zeros((M, 3), np.float32); a[:] = np.bincount(node[have], minlength=M); v[:] = np.stack([np.bincount(node[have], col[have, k], minlength=M) for k in range(3)], 1); mine = np.unique(node[m]); inv = np.full(M, -1); inv[mine] = np.arange(len(mine)); ok = a[mine] > 0; val = np.where(ok[:, None], v[mine] / np.maximum(a[mine], 1)[:, None], np.median(col[have], 0)); fix = val.copy(); q_ = inv[e]; q_ = q_[(q_ >= 0).all(1)]
        if len(q_):
            nb_ = around(q_, len(mine)); deg = np.bincount(q_.ravel(), minlength=len(mine)) > 0
            for _ in range(160): w_ = nb_(val); val = np.where((ok | ~deg)[:, None], fix, w_)
        full = np.zeros((M, 3), np.float32); full[mine] = val; col = col.copy(); col[miss] = full[node[miss]]; t = T[m]; u_, t = np.unique(t, return_inverse=True); t = t.reshape(-1, 3); hid = np.zeros(len(T), bool); hid[miss] = True; hid = hid[m]; cnt = np.bincount(t.ravel(), minlength=len(u_)).astype(np.float32); x = col[m]; r = x.copy()
        for _ in range(6): # patches into even colour; what a picture shows stays
            p_ = np.stack([np.bincount(t.ravel(), np.repeat(x[:, k], 3), minlength=len(u_)) for k in range(3)], 1) / cnt[:, None]; x = np.where(hid[:, None], p_[t].mean(1), r)
        col[m] = x; return col[miss]
    return W2, out, net
def colour(P, T, N, who, grp, cv, parts, names):
    """The pictures become the texture: a triangle facing one picture shows that piece of it, one between two pictures gets its own mixed texel, a hidden one the nearest colour of its part."""
    from mathutils.kdtree import KDTree
    pages, x0 = {}, 0
    for k, c in cv.items():
        a = dilate(np.concatenate([c.img, np.ones((*c.mask.shape, 1), np.float32)], 2)[..., :3], shrink(c.mask, 2), 26)
        for v in ([k, 'side_'] if k == 'side' else [k]): pages[v] = (a.copy(), x0); x0 += a.shape[1] + 4 # the far side gets a page of its own: its light is evened out differently
    C, n = P[T].mean(1), -np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12; vis = seen(C, n, cv); W = np.stack([q for q, _ in vis.values()], 1); cb = canvases('canvas_body.npz') if D.get('body_pictures') else {}; key = lambda v: v
    for j, (v, (_, c)) in enumerate(vis.items()): W[:, j] *= stray(C, v, c, pages[v][0], grp, who[T[:, 0]], parts, W[:, j]) < .42
    foreign(W, [c.at(pages[v][0], *where(v, C)) for v, (_, c) in vis.items()], C, who[T[:, 0]], parts)
    if os.environ.get('DEBUG_COLOUR'): np.savez(w('dbg.npz'), C=C, W=W, raw=np.stack([q for q, _ in vis.values()], 1), n=n, lab=who[T[:, 0]], views=list(vis))
    if cb: # what the clothes hide of the body takes its colour from the body set
        ib = np.flatnonzero(np.isin(grp, [i for i, g in enumerate(names) if g in BODY])); ib = ib[W[ib].sum(1) < .05]; vb = seen(C[ib], n[ib], cb)
        for v, (q, c) in vb.items(): z = np.zeros(len(T)); z[ib] = q; vis[v + '@'] = z, c; W = np.c_[W, z]
        for k, c in cb.items():
            a = dilate(c.img[..., :3], shrink(c.mask, 2), 26)
            for v in ([k, 'side_'] if k == 'side' else [k]): pages[v + '@'] = (a.copy(), x0); x0 += a.shape[1] + 4
    one = np.array([bool(p.get('alone')) for p in parts] + [False])[who[T[:, 0]]]
    if 'side_' in vis and one.any(): W[one, list(vis).index('side_')] = 0 # what only one side has must not take the other side's picture
    views_ = list(vis); W, off_, net = one_light(P, T, C, W, who[T[:, 0]], grp, [c.at(pages[v][0], *where(v, C)).astype(np.float32) for v, (_, c) in vis.items()]) if D.get('even', True) else (W, None, None)
    tot = W.sum(1); best = W.argmax(1); col = np.zeros((len(T), 3), np.float32)
    for j, (v, (_, c)) in enumerate(vis.items()): col += (W[:, j] / np.maximum(tot, 1e-6))[:, None] * (c.at(pages[key(v)][0], *where(v, C)) + (off_[j] if off_ else 0))
    if off_: # the same correction for the pages, where a triangle shows the picture itself
        for j, (v, (_, c)) in enumerate(vis.items()):
            k = np.flatnonzero((best == j) & (W[:, j] > .1)); a, x_ = pages[v]
            if not len(k): continue
            x, y = where(v, C[k]); shape = (1060, int(c.x1 - c.x0) + 1); i = np.clip(np.round(y + 30).astype(int), 0, 1059) * shape[1] + np.clip(np.round(x - c.x0).astype(int), 0, shape[1] - 1); n_ = blur(np.bincount(i, minlength=shape[0] * shape[1]).reshape(shape).astype(np.float32), 1.2) + 1e-3; o_ = np.stack([blur(np.bincount(i, off_[j][k, e], minlength=shape[0] * shape[1]).reshape(shape).astype(np.float32), 1.2) / n_ for e in range(3)], 2)
            X_, Y_ = np.meshgrid(c.x0 + np.arange(a.shape[1]) / c.Q - c.x0, np.arange(a.shape[0]) / c.Q + c.y0 + 30); pages[v] = (np.clip(a + sample(o_, X_, Y_), 0, 1).astype(np.float32), x_)
    good = tot > .05; pf = who[T[:, 0]]; low, top = np.full((len(parts) + 1, 3), 1e9), np.full((len(parts) + 1, 3), -1e9); np.minimum.at(low, pf, C - 3); np.maximum.at(top, pf, C); tone_ = np.array([hexa(q['color']) if q.get('color') else (9.,) * 3 for q in parts])
    for i in np.unique(pf): # hidden places
        m = pf == i; p = parts[i]; miss = np.flatnonzero(m & ~good); have = np.flatnonzero(m & good); own = off(col[have], hexa(p['color']), .5, 1.8) < .16 if p.get('color') and len(have) else np.ones(len(have), bool)
        if p.get('color') and len(have): # a strap of the same hue on a boot: what looks more like the thing beside it is that thing's colour
            mine_ = off(col[have], tone_[i], .8, 1.25); beside = (low[:-1] < top[i]).all(1) & (top[:-1] > low[i]).all(1) & (np.linalg.norm(tone_ - tone_[i], axis=1) > .12) & (tone_[:, 0] < 5)
            for q in np.unique(tone_[beside], axis=0): own &= ~(off(col[have], q, .8, 1.25) < .7 * mine_)
        have = have[own] if own.sum() > 200 else have # an eye or a neighbour's stain is no filling
        if p.get('paint'): col[m] = hexa(p['paint']); best[m] = -1; good[m] = True; continue
        if not len(miss): continue
        if len(have) < max(100, .02 * m.sum()): col[miss] = hexa(p['color']) if p.get('color') else (col[grp == grp[miss[0]]][good[grp == grp[miss[0]]]].mean(0) if good[grp == grp[miss[0]]].any() else .5); continue
        if net: # hidden places take over what surrounds them, evenly, instead of the nearest stain
            col[miss] = net(m, have, col, miss); continue
        have = have[::max(len(have) // 20000, 1)]; kd = KDTree(len(have)); [kd.insert(C[k], a) for a, k in enumerate(have)]; kd.balance(); cs = 1.4 if p['group'] == 'body' and (D.get('face') or {}).get('on', 'head') == p['name'] else 2.5; cell, inv = np.unique(np.round(C[miss] / cs).astype(int), axis=0, return_inverse=True); near = [[n[1] for n in kd.find_n(q, 24)] for q in cell * cs]; col[miss] = np.array([col[have[n]].mean(0) for n in near])[inv.ravel()]
    f = D.get('face'); hair = np.isin(grp, [i for i, g in enumerate(names) if g in D.get('_hairs', ['hair'])]) & good
    if f and hair.sum() > 100: # the top of a head that no picture shows has the colour of the hair round it: a gap between two locks must not look bald
        top = np.flatnonzero(np.isin(pf, [i for i, p in enumerate(parts) if p['name'] == f.get('on', 'head')]) & ~good & (C[:, 2] < f['eye'][1] - 6 * f['eye'][3])); have = np.flatnonzero(hair); have = have[::max(len(have) // 8000, 1)]
        if len(top): kd = KDTree(len(have)); [kd.insert(C[k], a) for a, k in enumerate(have)]; kd.balance(); cell, inv = np.unique(np.round(C[top] / 4).astype(int), axis=0, return_inverse=True); col[top] = np.array([col[have[[n[1] for n in kd.find_n(q, 16)]]].mean(0) for q in cell * 4.])[inv.ravel()]
    single = good & (best >= 0) & (W[np.arange(len(T)), best] > .8 * tot) & (W[np.arange(len(T)), best] > .2); own = np.flatnonzero(~single); wd = max(x0, 1024); hi = max(a.shape[0] for a, _ in pages.values()); rows = len(own) // wd + 2; A = np.ones((hi + rows, wd, 3), np.float32) * .5
    for a, x in pages.values(): A[:a.shape[0], x:x + a.shape[1]] = a
    A[hi + np.arange(len(own)) // wd, np.arange(len(own)) % wd] = col[own]; UV = np.empty((len(T), 3, 2), np.float32); UV[own] = np.c_[(np.arange(len(own)) % wd + .5) / wd, (hi + np.arange(len(own)) // wd + .5) / A.shape[0]][:, None]
    for j, (v, (_, c)) in enumerate(vis.items()): k = single & (best == j); a, b = c.uv(*where(v, P)); UV[k] = np.stack([(a + pages[key(v)][1] + .5) / wd, (b + .5) / A.shape[0]], 1)[T[k]]
    save(A[::-1], w('base.png')); X = np.c_[P[:, 0], P[:, 1], 1000 - P[:, 2]] * S; log(f'colours: {single.mean() * 100:.0f}% straight from a picture, {(good & ~single).mean() * 100:.0f}% mixed, {(~good).mean() * 100:.0f}% never seen in any picture'); lab = LAB['who'][T[:, 0]]; tint = [hexa(p['color']) if p.get('color') else None for p in parts]; W_ = [ft.kind_of(p, t) for p, t in zip(parts, tint)]; o_ = np.argsort(grp, kind='stable'); np.savez(os.path.join(CHAR, 'base.labels.npz'), label=lab[o_].astype(np.int16)); json.dump(dict(names=LAB['names'], groups=[p['group'] for p in parts], kinds=W_, colors=[p.get('color') for p in parts]), open(os.path.join(CHAR, 'base.labels.json'), 'w'), indent=0)
    np.savez(w('base.npz'), X=X, T=T, UV=UV, grp=grp, names=names, lab=lab); D['face'].update(look={**ft.look_of(cv['front'], D['face']), **D['face'].get('look', {})}) if D.get('face') and 'front' in cv else None; ft.draft(os.path.join(CHAR, 'character_draft.py'), D, parts, X, LAB['names'], W_, X[:, 2].min(), LAB['HAND']); open(os.path.join(CHAR, 'paint_draft.py'), 'w', encoding='utf-8').write(ft.PAINT); glb(os.path.join(CHAR, 'base.glb'), X, T, UV, grp, names); blend(X, T, UV, grp, names, parts, cv)
def glb(path, X, T, UV, grp, names):
    """One node per group, one texture; written directly, so a million triangles take a second."""
    blob, views, accs, meshes = [], [], [], []; at = 0; N = normals(X, T)
    def put(a, target=None):
        nonlocal at
        b = a.tobytes(); b += b'\0' * (-len(b) % 4); views.append(dict(buffer=0, byteOffset=at, byteLength=len(b), **({'target': target} if target else {}))); blob.append(b); at += len(b); return len(views) - 1
    for g, nm in enumerate(names):
        t = T[grp == g].ravel(); uv = UV[grp == g].reshape(-1, 2); key = np.empty(len(t), dtype=[('v', '<i8'), ('a', '<f4'), ('b', '<f4')]); key['v'], key['a'], key['b'] = t, uv[:, 0], uv[:, 1]; _, first, inv = np.unique(key, return_index=True, return_inverse=True); v = t[first]; k = len(accs); Y = lambda a: np.c_[a[:, 0], a[:, 2], -a[:, 1]].astype('<f4'); p = Y(X[v])
        accs += [dict(bufferView=put(p, 34962), componentType=5126, count=len(p), type='VEC3', min=p.min(0).tolist(), max=p.max(0).tolist()), dict(bufferView=put(Y(N[v]), 34962), componentType=5126, count=len(p), type='VEC3'), dict(bufferView=put(uv[first].astype('<f4'), 34962), componentType=5126, count=len(p), type='VEC2'), dict(bufferView=put(inv.ravel().astype('<u4'), 34963), componentType=5125, count=len(t), type='SCALAR')]
        meshes.append(dict(name=str(nm), primitives=[dict(attributes=dict(POSITION=k, NORMAL=k + 1, TEXCOORD_0=k + 2), indices=k + 3, material=0)]))
    img = put(np.frombuffer(open(w('base.png'), 'rb').read(), np.uint8)); j = dict(asset=dict(version='2.0', generator='dots.py'), scene=0, scenes=[dict(nodes=list(range(len(names))))], nodes=[dict(name=str(n), mesh=i) for i, n in enumerate(names)], meshes=meshes, materials=[dict(name='picture', pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=.8))], textures=[dict(source=0, sampler=0)], samplers=[dict(magFilter=9729, minFilter=9729)], images=[dict(bufferView=img, mimeType='image/png')], accessors=accs, bufferViews=views, buffers=[dict(byteLength=at)])
    s = json.dumps(j).encode(); s += b' ' * (-len(s) % 4); open(path, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(s) + at) + struct.pack('<II', len(s), 0x4E4F534A) + s + struct.pack('<II', at, 0x004E4942) + b''.join(blob)); print(f'  {path}  {len(T)} triangles, {(28 + len(s) + at) / 1e6:.0f} MB')
def blend(X, T, UV, grp, names, parts, cv):
    """The same as an editable Blender file: one object per group, the dots as points in space, the pictures standing behind."""
    empty(); sc = bpy.context.scene; tex = w('base.png')
    for g, nm in enumerate(names):
        t = T[grp == g]; u, q = np.unique(t, return_inverse=True); uv = UV[grp == g].reshape(-1, 2).copy(); uv[:, 1] = 1 - uv[:, 1]; o = add(str(nm), mesh(str(nm), X[u], q.reshape(-1, 3), uv)); dress(o, tex)
    pts = []
    for p in parts:
        if p['kind'] == 'rings': y, l, r, f, b, _ = dk.ring_table(p); pts += [q for a in zip(y, l, r, f, b) for q in ((a[1], (a[3] + a[4]) / 2, a[0]), (a[2], (a[3] + a[4]) / 2, a[0]), ((a[1] + a[2]) / 2, a[3], a[0]), ((a[1] + a[2]) / 2, a[4], a[0]))]
        elif p['kind'] in ('tube', 'limb'): pts += dk.tube_line(p)[0][::6].tolist()
        elif p['kind'] in sheets.KINDS: pts += [(v[0], v[3 if p['kind'] == 'lock' else 2] if len(v) > (3 if p['kind'] == 'lock' else 2) else p.get('d', 0.), v[1]) for v in p.get('dots', ())]
        elif 'dots' in p: pts += [(v[2] if len(v) > 2 else 0, v[0], v[1]) if p.get('view') == 'side' else (v[0], v[2] if len(v) > 2 else p.get('d', -120), v[1]) for v in p['dots']]
    if pts: q = np.array(pts, float); me = bpy.data.meshes.new('dots'); me.from_pydata((np.c_[q[:, 0], q[:, 1], 1000 - q[:, 2]] * S).tolist(), [], []); o = add('dots', me); o.show_in_front = True; o.hide_render = True
    for v, c in cv.items():
        f = w(f'page_{v}.png'); save(c.img[::-1], f); e = bpy.data.objects.new('picture ' + v, None); sc.collection.objects.link(e); e.empty_display_type = 'IMAGE'; e.data = bpy.data.images.load(f); e.empty_display_size = max(c.img.shape[:2]) / c.Q * S; mid = (c.x0 + c.x1) / 2 * S; z = (1000 - (c.y0 + c.img.shape[0] / c.Q / 2)) * S; far = .8
        e.location, e.rotation_euler = {'front': ((mid, far, z), (math.pi / 2, 0, 0)), 'back': ((mid, -far, z), (math.pi / 2, 0, 0)), 'side': ((-far, mid, z), (math.pi / 2, 0, math.pi / 2))}[v]; e.hide_render = True
    bpy.ops.file.pack_all(); bpy.ops.wm.save_as_mainfile(filepath=os.path.join(CHAR, 'base.blend'), compress=True); log('base.blend')

# ---------------------------------------------------------------- compare
def compare(cv):
    bpy.ops.wm.open_mainfile(filepath=os.path.join(CHAR, 'base.blend')); d = np.load(w('base.npz')); X = d['X']; P = dense(np.c_[X[:, 0] / S, X[:, 1] / S, 1000 - X[:, 2] / S], d['T']); sheets = []
    for v, c in cv.items():
        h, wd = 1060, int(c.x1 - c.x0); ang = dict(front=0, side=90, back=180)[v]; mid = (c.x0 + c.x1) / 2 * S; m = splat(c, *where(v, P))[:, :wd]; X_, Y_ = np.meshgrid(c.x0 + np.arange(wd) + .5, np.arange(h) - 30 + .5); t = c.at(c.mask.astype(np.float32), X_, Y_) > .5; iou = (m & t).sum() / (m | t).sum()
        pose = (0 if v == 'side' else mid, mid if v == 'side' else 0, .5 * S * 1000 + 0 * S, ang, 0, max(h, wd) * S, wd, h, 3.); studio('flat', (1, 1, 1)); a = shot(pose); studio('clay', (.10, .11, .13)); b = shot(pose)
        if v == 'back': a, b = a[:, ::-1], b[:, ::-1]
        df = np.ones((h, wd, 4), np.float32); df[t & m, :3] = .78; df[t & ~m, :3] = (.9, .1, .1); df[m & ~t, :3] = (.1, .3, .95); cd = np.abs(a[..., :3] - c.at(c.img, X_, Y_))[t & m].mean(); print(f'  {v}: {iou * 100:.1f}% of the outline shared (red: missing {(t & ~m).sum() / t.sum() * 100:.1f}%, blue: too much {(m & ~t).sum() / t.sum() * 100:.1f}%), colour off by {cd * 100:.1f}%'); sheets.append([crop(c, c.x0, -30, c.x0 + wd, 1030, 1), a, b, df])
    sheet([[x for s in sheets for x in s]] if len(sheets) == 1 else sheets[:1] + [sum(([s[0], s[1], s[2], s[3]] for s in sheets[1:]), [])], w('compare.png'))
    H = D['height']; studio('clay'); k = [shot((0, 0, H * .52, a_, e_, H * 1.08, 620, 1000, 3.)) for a_, e_ in ((35, 5), (-35, 5), (145, 8))]; studio('flat', (1, 1, 1)); sheet([k + [shot((0, 0, H * .52, 35, 5, H * 1.08, 620, 1000, 3.))]], w('compare_turn.png')); y0 = D.get('head', [0, 200]); z = (1000 - sum(y0) / 2) * S; s = (y0[1] - y0[0]) * 1.1 * S; q = [shot((0, 0, z, a_, 0, s, 560, 560, 3.)) for a_ in (0, 35, 90)]; studio('clay'); sheet([q, [shot((0, 0, z, a_, 0, s, 560, 560, 3.)) for a_ in (0, 35, 90)]], w('compare_head.png'))

def check():
    """Numbers for every feature, and labels.png: the pictures beside the model with each part in a colour of its own."""
    cv = canvases(); parts = [*ready(cv, True), *SHEETS]; d = np.load(w('base.npz')); names = [p['name'] for p in parts]; W_ = [ft.kind_of(p, hexa(p['color']) if p.get('color') else None) for p in parts]; X, T, lab = d['X'], d['T'], d['lab']
    if lab.max() >= len(parts): sys.exit('The dots have changed since the last build: build first.')
    empty(); rng = np.random.default_rng(3); hue = {'skin': (1, .78, .62), 'hair': (.35, .25, .8)}; import colorsys; cols = np.array([np.array(colorsys.hsv_to_rgb((i * .618) % 1, .55 + .35 * ((i * 7) % 3) / 2, .95 - .3 * ((i * 5) % 4) / 3)) for i in range(len(parts))]); o = add('m', mesh('m', X, T)); a = o.data.color_attributes.new('c', 'FLOAT_COLOR', 'CORNER'); a.data.foreach_set('color', np.c_[np.repeat(cols[lab], 3, 0) ** 2.2, np.ones(len(T) * 3)].astype(np.float32).ravel()); studio('vertex', (1, 1, 1)); H = D['height']; y0, y1 = D.get('head', [0, 200]); big = [shot((0, 0, H * .5, a_, 0, H * 1.06, 620, 1000, 3.)) for a_ in (0, 90, 180)]; z = (1000 - (y0 + y1) / 2) * S; s = (y1 - y0) * 1.2 * S; near_ = [shot((0, 0, z, a_, 0, s, 620, 500, 3.)) for a_ in (0, 45, 90)]; sheet([big, near_], w('labels.png'))
    return ft.check(D, parts, X, T, lab, names, W_, None, None)
def look(a):
    """A region close up: the pictures, then the model in colour and in clay from several sides."""
    q = [float(v) for v in a[0].split(',')]; x, y, size = q[:3]; d = q[3] if len(q) > 3 else 0.; turns = [float(v) for v in a[1].split(',')] if len(a) > 1 else [0, 35, 90, 180]; cv = canvases(); n = 520; k = n / size; st = min((5, 10, 20, 50, 100), key=lambda s: abs(size / s - 8)); bpy.ops.wm.open_mainfile(filepath=os.path.join(CHAR, 'base.blend')); rows = [[], []]
    top = [crop(c, (d if v == 'side' else x) - size / 2, y - size / 2, (d if v == 'side' else x) + size / 2, y + size / 2, k, st) for v, c in cv.items()]
    for i, (kind, bg) in enumerate((('flat', (1, 1, 1)), ('clay', (.10, .11, .13)))):
        studio(kind, bg)
        for r in turns: rows[i].append(shot((x * S, d * S, (1000 - y) * S, r, 0 if len(q) < 5 else q[4], size * S, n, n, 3.)))
    sheet([top] + rows, w('look.png'))
# ---------------------------------------------------------------- what to do
def trace_body(apply):
    """A suggestion in the work folder. Only explicit Apply fills an empty project."""
    import autotrace
    import tempfile
    from pathlib import Path
    path = Path(PATH)
    previous = path.read_bytes()
    document = json.loads(previous.decode('utf-8-sig'))
    if apply and (document.get('parts') or list((path.parent/'parts').glob('*.json'))):
        sys.exit('Trace only fills an empty project. Existing parts have been left alone.')
    cv = canvases()
    if D.get('body_pictures'):
        cv = canvases('canvas_body.npz') or cv
    try:
        suggested, notes = autotrace.trace(cv, flood)
    except ValueError as e:
        sys.exit(f'Trace: {e}')
    payload = json.dumps(dict(document, parts=suggested), indent=2, ensure_ascii=False) + '\n'
    Path(w('trace.json')).write_text(payload, encoding='utf-8')
    for note in notes:
        print('  Trace: ' + note)
    print('  Trace: ' + ', '.join(p['name'] for p in suggested) + ' -> work/trace.json')
    if apply:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode='w', encoding='utf-8') as h:
            temp = Path(h.name)
            h.write(payload)
        try:
            if path.read_bytes() != previous or list((path.parent/'parts').glob('*.json')):
                sys.exit('The dots changed during tracing. Nothing was applied.')
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
        print('  Editable parts added to dots.json. Check their depths with dots clay.')

what = REST[0] if REST else 'show'
target=None
if what=='widths':
    target=REST[1] if len(REST)>1 else max(('base','reconstruction'), key=lambda name:
        os.path.getmtime(w(name+'.npz')) if os.path.isfile(w(name+'.npz')) else -1)
    if target not in ('base','reconstruction','rig'):
        sys.exit('Use dots widths [base|reconstruction|rig]')
    if target!='rig' and not os.path.isfile(w(target+'.npz')):
        sys.exit('Build or reconstruct a model first.')
ADAPTIVE=what=='reconstruct' or target=='reconstruction'
if ADAPTIVE:
    from forms import flood_runs as flood
if what == 'canvas':
    cv, cb = both_canvases(); [sheet([[crop(c, c.x0, -30, c.x1, 1030, 1.25, 50) for c in q.values()]], w(f)) for q, f in ((cv, 'canvas_all.png'), (cb, 'canvas_body.png')) if q]; y0, y1 = D.get('head', [0, 200]); r = (y1 - y0) / 2 + 15; sheet([[crop(c, -r, y0 - 10, r, y1 + 10, 4, 10) for c in cv.values()]], w('canvas_head.png'))
elif what == 'adopt':
    import reconstruct
    reconstruct.adopt()
elif what == 'reconstruct':
    import reconstruct
    try:
        reconstruction = reconstruct.prepare(D, canvases(), flood, SHEETS)
    except (TypeError, ValueError) as e:
        sys.exit(f'Reconstruction: {e}')
    build('full' not in REST)
elif what=='sizes':
    import clips
    clips.sizes(D, [*ready(canvases(), True), *SHEETS])
elif what=='widths':
    import sheetcheck
    cv=canvases()
    parts=[*ready(cv,True),*SHEETS] if D.get('parts') else []
    if target=='reconstruction' and not parts and os.path.isfile(w('proposal.json')):
        parts=load_json(w('proposal.json')).get('parts',[])
    sheetcheck.check_saved(cv,D,parts,target)
elif what == 'trace': trace_body('apply' in REST[1:])
elif what == 'zoom':
    cv = canvases(); parts = ready(cv, True) if D.get('parts') else []; ims = []; view = 'front'; cv = canvases('canvas_body.npz') if 'body' in REST else cv
    for a in REST[1:]:
        if a in cv: view = a; continue
        if a in ('plain', 'body'): continue
        if a.endswith('.png'): continue
        x0, y0, x1, y1 = (float(k) for k in a.split(',')); k = min(900 / max(x1 - x0, y1 - y0), 8); st = min((5, 10, 20, 50), key=lambda s: abs(max(x1 - x0, y1 - y0) / s - 12)); ims.append(crop(cv[view], x0, y0, x1, y1, k, st, 0, () if 'plain' in REST else parts, view))
    sheet([ims[i:i + 3] for i in range(0, len(ims), 3)], w(REST[-1] if REST[-1].endswith('.png') else 'zoom.png'))
elif what in ('show', 'mold'):
    cv = canvases(); parts = ready(cv); [print(f'  {i}: {p["name"]} ({p["group"]})') for i, p in enumerate(parts) if not p['name'].endswith("'")]; y0, y1 = D.get('head', [0, 200]); r = (y1 - y0) / 2 + 15
    for v, c in cv.items(): sheet([[crop(c, c.x0, -30, c.x1, 1030, 1.4, 100, .35, parts, v)]], w(f'dots_{v}.png'))
    sheet([[crop(c, -r, y0 - 10, r, y1 + 10, 4, 20, .3, parts, v) for v, c in cv.items() if v != 'back']], w('dots_head.png'))
elif what == 'build': a = REST[1:]; build('quick' in a, {g for k in a if k.startswith('only=') for g in k[5:].split(',')}, 'fine' in a)
elif what == 'clay': build('full' not in REST)
elif what == 'again': again()
elif what == 'look': look(REST[1:])
elif what == 'check': check()
elif what == 'compare': compare(canvases())
else: sys.exit(f'unknown: {what}')
log(what, 'done')
