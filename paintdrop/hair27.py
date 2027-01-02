"""Hair Studio Live 0.2.7: find and cover bare scalp, and paint the locks with brushwork cut from a reference picture."""
import json
from collections import OrderedDict
from hashlib import blake2b

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from . import core26, marks26, strand26

NX, CW, CH = 10, 128, 512       # strips per row of the image, pixels across and along one strip
MOST = 90                       # strips in one image
smooth = strand26.smooth


# ---------------------------------------------------------------- bare scalp

def samples(scalp, roots, many=1600, crown=False):
    """Points on the skin that lie among the roots. The forehead and the neck have roots on one side only: they stay out."""
    a, b, c = (scalp.v[scalp.t[:, k]] for k in range(3))
    n = np.cross(b-a, c-a)
    size = np.linalg.norm(n, axis=1)
    mid = (a+b+c)/3
    n = n/np.maximum(size, 1e-15)[:, None]
    n[((mid-scalp.centre)*n).sum(1)<0] *= -1
    r = scalp.radius
    near = np.full(len(mid), np.inf)
    for i in range(0, len(roots), 32):
        near = np.minimum(near, np.linalg.norm(mid[:, None]-roots[None, i:i+32], axis=2).min(1))
    if crown:
        # The top guides share a part. Sampling only between their roots
        # misses the actual scalp and measures their intentionally buried ends.
        q = (mid-scalp.centre)/r
        z, back = q@scalp.up, -(q@scalp.face)
        near = np.where((z>.44) | ((back>.42)&(z>-.28)), 0., np.inf)
    ids = np.flatnonzero((near<r*.35) & (size>0) & (((mid-scalp.centre)*n).sum(1)>.4*np.linalg.norm(mid-scalp.centre, axis=1)))
    if not len(ids):
        return np.zeros((0, 3)), np.zeros((0, 3))
    rng = np.random.default_rng(7)
    pick = rng.choice(ids, many, p=size[ids]/size[ids].sum())
    w = rng.dirichlet((1, 1, 1), many)
    p, q = w[:, :1]*a[pick]+w[:, 1:2]*b[pick]+w[:, 2:]*c[pick], n[pick]
    if crown:
        return p, q
    inside = np.zeros(many, bool)
    for i in range(many):
        d = roots-p[i]
        d = d[np.linalg.norm(d, axis=1)<r*.6]
        if len(d)>3:
            x = strand26.unit(np.cross(q[i], scalp.up if abs(q[i]@scalp.up)<.9 else scalp.face))
            around = np.sort(np.arctan2(d@np.cross(q[i], x), d@x))
            inside[i] = np.diff(np.r_[around, around[0]+2*np.pi]).max()<np.radians(150)
    return p[inside], q[inside]


def rays(n):
    """Straight out and four times leaning by 35 degrees."""
    x = strand26.unit(np.cross(n, [.31, .52, .79]))
    y = np.cross(n, x)
    return [n]+[.82*n+.57*(np.cos(a)*x+np.sin(a)*y) for a in np.arange(4)*np.pi/2]


def tree_of(scalp, lock):
    """The solid part of a lock: without its thin sides and its first and last bit, which dissolve into strands."""
    s = dict(lock.settings, width=lock.settings['width']*.85)
    b = strand26.build(strand26.Lock(lock.root, lock.normal, lock.guide, lock.x, s), scalp.solid)
    f, along = np.asarray(b['faces']), np.asarray(b['along'])
    mid = along[f].mean(1)
    return b['verts'], f[(mid>.05) & (mid<.85)]


def look(p, n, tree):
    """For every point the five rays that meet hair."""
    out = np.zeros((len(p), 5), bool)
    for i in range(len(p)):
        for k, ray in enumerate(rays(n[i])):
            out[i, k] = tree.ray_cast((p[i]-ray*.002).tolist(), ray.tolist(), .08)[0] is not None
    return out


def bare(hit):
    return ~hit[:, 0] | (hit[:, 1:].sum(1)<3)


def scalp_state(hair):
    s = hair.scalp
    if sum(not row.get('cover') for row in hair.rows.values())<4:
        raise ValueError('Place at least four locks first: they say where hair grows')
    v, f, at = [], [], 0
    for n in hair.rows:
        a, b = tree_of(s, hair.lock(n))
        v.append(a); f.append(b+at)
        at += len(a)
    tree = BVHTree.FromPolygons(np.concatenate(v).tolist(), np.concatenate(f).tolist())
    crown = any(row.get('crown') for row in hair.rows.values())
    p, n = samples(s, np.array([hair.lock(k).root for k, row in hair.rows.items() if not row.get('cover')]), crown=crown)      # cover locks never widen the hair line
    if not len(p):
        raise ValueError('The roots do not surround any scalp yet')
    return p, n, look(p, n, tree)


def hair_bald(d, stage):
    """How much of the scalp between the roots shows skin."""
    from . import hair26
    hair = hair26.studio(d, stage)
    p, _, hit = scalp_state(hair)
    out = bare(hit)
    report = dict(covered_percent=round(100*(1-out.mean()), 1), locks=len(hair.rows))
    if out.any():
        report['worst_at'] = np.round(p[out][crowd(p[out], .02).argmax()], 4).tolist()
    return report


def crowd(p, r):
    return (np.linalg.norm(p[:, None]-p[None], axis=2)<r).sum(1)


def hair_cover(d, stage):
    """Flat locks with full roots on every bare place, combed like the hair beside them."""
    from . import hair26
    hair = hair26.studio(d, stage)
    s, most = hair.scalp, int(d.get('count', 24))
    if not 1<=most<=80:
        raise ValueError('count goes from 1 to 80')
    p, n, hit = scalp_state(hair)
    first = bare(hit)
    left, made = first.copy(), []
    locks = {k: hair.lock(k) for k in hair.rows}
    keys = list(locks)
    roots = np.array([locks[k].root for k in keys])
    unit = s.radius/.1                  # sizes for a head of any scale
    tried = 0
    solid = hair.collider()
    while left.any() and len(made)<most and tried<most*2:
        tried += 1
        ids = np.flatnonzero(left)
        i = ids[crowd(p[ids], .012*unit).argmax()]
        order = np.linalg.norm(roots-p[i], axis=1).argsort()[:3]
        old = locks[keys[order[0]]]
        way = strand26.unit(old.x[min(3, len(old.x)-1)]-old.x[0])
        way = strand26.unit(way-n[i]*(way@n[i]), s.flow(p[i], n[i]))
        size = dict(old.settings, width=float(np.clip(old.settings['width'], .018*unit, .032*unit)), thickness=.0045*unit, length=float(np.clip(old.settings['length']*.5, .045*unit, .11*unit)),
                    taper=.4, tip=.35, bulb=1., lift=0., curl=0., wave=0., twist=0., braid=0., points=10, sides=6)
        size.update({k: float(v) for k, v in (d.get('settings') or {}).items() if k in ('width', 'thickness', 'length', 'taper', 'tip', 'bulb')})
        root, normal = s.near(p[i]-way*size['width']*.3)
        lock = strand26.place(solid, root, normal, size, -s.up, way)
        strand26.settle(lock, solid, .5)
        v, f = tree_of(s, lock)
        tree = BVHTree.FromPolygons(v.tolist(), f.tolist())
        close = ids[np.linalg.norm(p[ids]-p[i], axis=1)<size['length']]
        more = hit[close] | look(p[close], n[close], tree)
        gone = close[~bare(more)]
        if i not in gone and len(gone)<3:
            left[i] = False             # no lock helps here, such as beside an ear
            first[i] = True
            continue
        hit[close] = more
        left[gone] = False
        left[i] = False
        name, number = hair.new_name()
        row = hair.rows[keys[order[0]]]
        hair.keep(name, lock, n=number, preset=row['preset'], keep_clear=[], material=row.get('material'), cover=True, **({'strip': row['strip']} if 'strip' in row else {}))
        made.append(name)
    hair.commit(stage)
    return dict(before_percent=round(100*(1-first.mean()), 1), covered_percent=round(100*(1-bare(hit).mean()), 1), added=[hair.rows[k]['n'] for k in made],
                triangles=hair26.count(hair, made) if made else 0, deepest_mm=round(max([hair26.deepest(hair, k) for k in made], default=0), 2))


# ---------------------------------------------------------------- colours

def oklab(c):
    """Perceived colour of sRGB values 0..1."""
    c = np.asarray(c, float)[..., :3]
    c = np.where(c<=.04045, c/12.92, ((np.clip(c, 0, 1)+.055)/1.055)**2.4)
    m = np.cbrt(c@np.array([[.4122214708, .2119034982, .0883024619], [.5363325363, .6806995451, .2817188376], [.0514459929, .1073969566, .6299787005]]))
    return m@np.array([[.2104542553, 1.9779984951, .0259040371], [.7936177850, -2.4285922050, .7827717662], [-.0040720468, .4505937099, -.8086757660]])


def colour(text):
    t = str(text).strip().lstrip('#')
    try:
        assert len(t)==6
        return np.array([int(t[i:i+2], 16)/255 for i in (0, 2, 4)])
    except (AssertionError, ValueError):
        raise ValueError('Give colours as #rrggbb, not %r'%text) from None


def away(pixels, colours):
    """Distance of every pixel to the nearest of these colours."""
    lab = oklab(pixels)
    return np.min([np.linalg.norm(lab-oklab(c), axis=-1) for c in colours], axis=0) if len(colours) else np.full(lab.shape[:-1], np.inf)


# ---------------------------------------------------------------- brushwork out of a picture

class View:
    """One reference picture and how it sees the hair: hung in the scene, or fitted by marks."""
    def __init__(self, scalp, ref, cam=None):
        img, self.empty = marks26.picture(ref)
        w, h = img.size
        if not w or not h:
            raise ValueError('The picture %s is missing'%img.name)
        a = np.empty(w*h*4, np.float32)
        img.pixels.foreach_get(a)
        every = -(-max(w, h)//2400)     # huge pictures are read coarser
        self.a, self.name, self.masks = a.reshape(h, w, 4)[::-1][::every, ::every], img.name, {}
        self.h, self.w = h, w = self.a.shape[:2]
        self.signature = (self.a.shape, blake2b(self.a.tobytes(), digest_size=16).digest())
        self.cam = cam
        if cam is not None:
            self.to = cam.axes()[2]@cam.ax
            self.scale = cam.scale*w/cam.size[0]
        elif self.empty:
            self.c, self.du, self.dv = marks26.plane(self.empty)
            self.to = strand26.unit(np.cross(self.du, -self.dv))
            self.scale = w/np.linalg.norm(self.du)
        else:
            self.to = None              # a file alone: only for locks with their own line
        edge = max(2, min(w, h)//60)
        rim = np.concatenate([self.a[:edge].reshape(-1, 4), self.a[-edge:].reshape(-1, 4), self.a[:, :edge].reshape(-1, 4), self.a[:, -edge:].reshape(-1, 4)])
        self.ground = [np.median(rim[:, :3], 0)] if (rim[:, 3]>.5).mean()>.5 else []
        self.skin = []
        # A noisy backdrop can be several nearby browns. Estimate its spread
        # from opaque border pixels, capping it for tight crops that touch hair.
        self.margin = .055
        if self.ground:
            rim_sample = rim[rim[:, 3]>.5, :3][::8]
            spread = np.percentile(away(rim_sample, self.ground), 75)
            self.margin = float(np.clip(spread+.038, .065, .115))
        if self.to is not None and self.to@scalp.face>.5:
            # A fringe can obscure the usual sampling point. Test several
            # points down the face, excluding tones already seen on the crown.
            def patch(z):
                point = scalp.centre+scalp.radius*(scalp.face+scalp.up*z)
                x, y = self.project(point[None])[0].astype(int)
                r = max(int(scalp.radius*.11*self.scale), 2)
                block = self.a[max(y-r,0):max(y+r,0), max(x-r,0):max(x+r,0)]
                opaque = block[block[...,3]>.5, :3]
                if len(opaque):
                    return np.median(opaque,0)
            crown = [c for c in (patch(.72), patch(.89)) if c is not None]
            for z in (-.35, -.54, -.68):
                candidate = patch(z)
                if candidate is not None and away(candidate, crown+self.ground)>.075:
                    self.skin = [candidate]
                    break

    def mask(self, colours, avoid):
        """Where the picture shows hair. The outermost pixels are mixed with what lies beside them, so they do not count."""
        key = str((np.round(colours, 3).tolist(), np.round(avoid, 3).tolist()))
        if key not in self.masks:
            # Evaluate the guard mask on a bounded grid. Brush strokes and
            # bilinear colour samples still come from the full drawing.
            step = max(1, (max(self.w,self.h)+639)//640)
            pixels = self.a[::step, ::step]
            lab = oklab(pixels)
            def distance_to(swatches):
                best = np.full(lab.shape[:2], np.inf)
                for swatch in swatches:
                    diff = lab-oklab(swatch)
                    best = np.minimum(best, np.einsum('ijk,ijk->ij',diff,diff))
                return np.sqrt(best)
            far = distance_to(avoid)
            ok = (pixels[..., 3]>.5) & (far>.055)
            if self.ground:
                ok &= distance_to(self.ground)>self.margin
            # Saturated gold ornaments are common beside brown locks.
            red, green, blue = pixels[..., :3].transpose(2, 0, 1)
            gold = (red>.69) & (green>.42) & (green-blue>.23) & (green>red*.54)
            if len(colours):
                distance = distance_to(colours)
                ok &= (distance+.013<far) & (distance<.27)
                gold &= distance>.065
            ok &= ~gold
            for _ in range(2):
                p = np.pad(ok, 1, mode='edge')
                ok = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
            if step>1:
                ok = ok.repeat(step, axis=0).repeat(step, axis=1)[:self.h,:self.w]
                ok &= self.a[..., 3]>.5
            self.masks[key] = ok
        return self.masks[key]

    def project(self, p):
        """World points to pixels, y down."""
        if self.cam is not None:
            return self.cam.project(p)*[self.w/self.cam.size[0], self.h/self.cam.size[1]]
        q = p-self.c
        return np.c_[q@self.du/(self.du@self.du)*self.w, q@self.dv/(self.dv@self.dv)*self.h]


def even(x, n):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
    return np.stack([np.interp(np.linspace(0, s[-1], n), s, x[:, k]) for k in range(x.shape[1])], 1)


def nearest(valid):
    """Indices of the nearest valid sample in each scanline, ties go left."""
    x = np.arange(valid.shape[-1], dtype=np.int32)
    lo = np.maximum.accumulate(np.where(valid, x, -100000), axis=-1)
    hi = np.minimum.accumulate(np.where(valid, x, 100000)[..., ::-1], axis=-1)[..., ::-1]
    return np.where(x-lo<=hi-x, lo, hi)


def soften(a, radius):
    """Three box passes approximate a Gaussian along the fibre only."""
    for _ in range(3):
        padded = np.pad(a, ((radius+1, radius), (0, 0), (0, 0)), mode='edge')
        total = np.cumsum(padded, axis=0)
        width = 2*radius+1
        a = (total[width:]-total[:-width])/width
    return a


# Immutable pixel results, never retain Blender objects across a file load.
_cache = OrderedDict()


def strip(view, line, lock, colours, avoid):
    key = (view.signature, view.scale if view.to is not None else None,
           np.asarray(line, np.float32).tobytes(), tuple(sorted(lock.settings.items())),
           np.asarray(colours).tobytes(), np.asarray(avoid).tobytes())
    if key in _cache:
        _cache.move_to_end(key)
        pixels, share = _cache[key]
        return (pixels.astype(np.float32)/255 if pixels is not None else None), share
    result = sample_strip(view, line, lock, colours, avoid)
    # Keep only 8-bit strips, bounded to 48 MiB.
    if result[0] is not None:
        result = (np.rint(result[0]*255).astype(np.uint8), result[1])
    _cache[key] = result
    if len(_cache)>256:
        _cache.popitem(last=False)
    return (result[0].astype(np.float32)/255 if result[0] is not None else None), result[1]


def sample_strip(view, line, lock, colours, avoid):
    """Use the drawing's resolution. Keep full sampling on broad and long locks."""
    size = np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
    h = int(np.clip(size*1.4, 96, CH))
    q = even(np.asarray(line, float), h)
    t = np.linspace(0, 1, h)
    tn = np.gradient(q, axis=0)
    tn /= np.maximum(np.linalg.norm(tn, axis=1), 1e-9)[:, None]
    side = np.stack([-tn[:, 1], tn[:, 0]], 1)
    s = dict(lock.settings, bulb=0.)
    wide = np.maximum(strand26.profile(s, t)[0], s['width']*.12)*.36
    scale = view.scale if view.to is not None else size/max(s['length'], 1e-6)
    w = int(np.clip(wide.max()*scale*3, 24, CW))
    p = q[:, None]+side[:, None]*(np.linspace(-1, 1, w)[None]*(wide*scale)[:, None])[..., None]
    inside = (p[..., 0]>=0) & (p[..., 0]<=view.w-1) & (p[..., 1]>=0) & (p[..., 1]<=view.h-1)
    X, Y = np.clip(p[..., 0], 0, view.w-1), np.clip(p[..., 1], 0, view.h-1)
    ok = inside & view.mask(colours, avoid)[(Y+.5).astype(int), (X+.5).astype(int)]
    row = ok.mean(1)
    good = row>.15
    if row.mean()<=.25 or not good.any():
        return None, 0.
    x, y = X.astype(int), Y.astype(int)
    fx, fy = (X-x)[..., None], (Y-y)[..., None]
    x1, y1, g = np.minimum(x+1, view.w-1), np.minimum(y+1, view.h-1), view.a[..., :3]
    c = (g[y, x]*(1-fx)+g[y, x1]*fx)*(1-fy)+(g[y1, x]*(1-fx)+g[y1, x1]*fx)*fy
    rows = nearest(good)
    out = c[rows[:, None], nearest(ok)[rows]]
    low = soften(out, max(1, round(15*h/CH)))
    fine = soften(out, max(1, round(2.6*h/CH)))
    out = low+(fine-low)*.35
    mid = out.mean(1, keepdims=True)
    out = mid+(out-mid)*1.3
    # Keep drawn highlights at the tips without allowing a pale streak at a root.
    luma = out @ [.2126, .7152, .0722]
    cap = .70+.30*smooth((t-.70)/.25)
    out *= np.minimum(1., cap[:, None]/np.maximum(luma, .001))[..., None]
    for axis, target in enumerate((CH, CW)):
        if target==out.shape[axis]:
            continue
        u = np.linspace(0, out.shape[axis]-1, target)
        i = u.astype(int)
        frac = (u-i).reshape((-1, 1, 1) if axis==0 else (1, -1, 1))
        out = np.take(out, i, axis)*(1-frac)+np.take(out, np.minimum(i+1, out.shape[axis]-1), axis)*frac
    return np.clip(out, 0, 1), float(row.mean())


def views_of(scalp, d, stage):
    refs = d.get('pictures') or d.get('picture')
    refs = [refs] if isinstance(refs, str) else list(refs or [])
    out = []
    known = marks26.known(stage, scalp.head)
    try:
        cams = marks26.cameras(stage, scalp.head) if known else {}
    except ValueError:
        cams = {}
    for v, cam in cams.items():
        if not refs or known[v]['image'] in refs or v in refs:
            out.append(View(scalp, known[v]['image'], cam))
    names = {v.name for v in out}
    for r in refs:
        if r not in cams and marks26.picture(r)[0].name not in names:
            out.append(View(scalp, r))
    if not out:
        raise ValueError('Name pictures: image empties that hang behind the head in its size, or drawings with marks')
    return out


def brush_tile(palette, variant):
    """A limited painted wash, used only when the artist gives an explicit palette."""
    shadow, pigment, light = palette
    y, x = np.mgrid[0:1:complex(CH), 0:1:complex(CW)]
    tint = (.62+.17*np.sin(variant+2*x))*smooth(y/.29)+.26
    wash = shadow+(pigment-shadow)*tint[..., None]
    for i in range(5):
        # Broken, slightly diagonal strokes, each one with its own length.
        phase = 2.39*variant+3.25*i
        centre = .14+.17*i+.09*np.sin(phase+y*4)
        along = (y-.5-.18*np.cos(phase))/ (.14+.07*np.sin(phase))
        across = (x-centre)/(.085+.035*np.cos(phase))
        mask = smooth(1-np.abs(across)-along**2)
        wash += (light-pigment)*mask[..., None]*(.42+.27*np.cos(phase))
    return np.clip(wash, 0., 1.).astype(np.float32)


def hair_paint(d, stage):
    """Every lock gets the brushwork that lies under it in the picture. Locks no picture shows share the strip of their neighbour."""
    from . import hair26
    hair = hair26.studio(d, stage)
    s, chosen = hair.scalp, hair.pick(d.get('locks'))
    if not chosen:
        raise ValueError('There is no lock to paint')
    lines = {}
    for one in d.get('lines') or []:    # {lock, picture, outline: [[u, v], ...]} for places where drawing and model do not cover each other
        lines[hair.pick([one['lock']])[0]] = one
    palette = [colour(c) for c in d.get('palette', ())]
    if palette and (len(palette)!=3 or d.get('pictures') or d.get('picture') or lines):
        raise ValueError('Give three palette colours (shadow, body, light) OR registered pictures')
    use_views = not palette and (d.get('pictures') or d.get('picture') or len(lines)<len(chosen))
    seen = views_of(s, d, stage) if use_views else []
    extra = {r: View(s, r) for r in {o['picture'] for o in lines.values() if o.get('picture')}}
    colours = [colour(c) for c in d.get('hair') or []]
    avoid = [colour(c) for c in d.get('avoid') or []]
    most = min(max(int(d.get('strips', 60)), 1), MOST)
    cut, places, tiles = {}, {}, {}
    # Reuse the measured face colour on side views, where the sampling
    # point behind the nose would land on hair or the background.
    skin = [c for v in seen for c in v.skin if (not colours or away(c,colours)>.06)
            and c[0]>c[2]]
    for n in chosen:
        lock = hair.lock(n)
        x = strand26.resample(lock.x, 48)
        places[n] = np.r_[x[0], x[24]]
        if palette:
            variant = hair.rows[n]['n'] % 6
            if variant not in tiles:
                tiles[variant] = brush_tile(palette, variant)
            cut[n] = (1., tiles[variant])
            continue
        best = None
        if n in lines:
            line = np.asarray(lines[n]['outline'], float)
            view = extra.get(lines[n].get('picture')) or (seen[0] if seen else None)
            if view is None or line.ndim!=2 or line.shape[1]!=2 or len(line)<2:
                raise ValueError('A line needs its picture and an outline of at least two [u, v]')
            best = (2., view, strand26.resample(np.c_[line, np.zeros(len(line))]*[view.w, view.h, 0], 60)[:, :2])
        else:
            out = strand26.unit(x[8:40].mean(0)-s.centre)
            for view in seen:
                if view.to is None:
                    continue
                q = view.project(x)
                shown = np.linalg.norm(np.diff(q, axis=0), axis=1).sum()/max(view.scale*np.linalg.norm(np.diff(x, axis=0), axis=1).sum(), 1e-9)
                score = float(out@view.to)*min(shown*1.4, 1)
                if score>.12 and (best is None or score>best[0]):
                    best = (score, view, q)
        if best:
            c, share = strip(best[1], best[2], lock, colours, avoid+best[1].ground+skin)
            if c is not None and share>.25:
                cut[n] = (best[0]*share, c)
    if not cut:
        raise ValueError('No lock lies over hair in these pictures. Hang the picture in the size of the head, or give lines')
    hidden = [n for n in chosen if n not in cut or hair.rows[n].get('cover') or hair.rows[n].get('filler')]
    visible = [n for n in cut if n not in hidden]
    own = sorted(visible or cut, key=lambda n: -cut[n][0])
    if palette:
        # Reuse duplicate brush tiles in both the editable and export atlases.
        own = list({hair.rows[n]['n'] % 6: n for n in own}.values())
    if len(own)>most:                   # the widest spread wins, so that every side of the head keeps its own paint
        # Only the newest centre can improve the current nearest distance.
        positions = np.stack([places[k] for k in own])
        scores = np.sqrt([cut[k][0] for k in own])
        far = np.full(len(own), np.inf)
        ids = [0]
        while len(ids)<most:
            far = np.minimum(far, np.linalg.norm(positions-positions[ids[-1]], axis=1))
            far[ids[-1]] = -1
            ids.append(int(np.argmax(far*scores)))
        own = [own[i] for i in ids]
    name = 'Brush silk | '+s.head.name
    if len(name.encode())>63:
        name = name.encode()[:52].decode(errors='ignore')+' '+blake2b(name.encode(),digest_size=4).hexdigest()
    old = bpy.data.materials.get(name)
    before = json.loads(old['pd_strips']) if old and 'pd_strips' in old else None
    if (old and not before) or (not before and bpy.data.images.get(name)):
        raise ValueError('The name '+name+' belongs to another material or image')
    others = [r.get('strip') for n, r in hair.rows.items() if n not in chosen and r.get('material')==name and r.get('strip') is not None]
    start = before['count'] if before and others else 0
    if old and old.node_tree and before:
        for field in ('shine','iridescence'):
            knob = old.node_tree.nodes.get(field.title())
            if knob and knob.type=='VALUE':
                before[field] = float(knob.outputs[0].default_value)
    quiet = bool(hidden and most>1 and visible)
    if quiet and len(own)==most:
        own.pop()
    total = start+len(own)+int(quiet)
    if total>MOST*2:
        raise ValueError('The strips are full. Paint all locks in one step')
    index = {n: start+i for i, n in enumerate(own)}
    centres = np.stack([places[o] for o in own])
    variants = {hair.rows[n]['n'] % 6: i for n, i in index.items()} if palette else {}
    for n in chosen:
        cell = variants.get(hair.rows[n]['n'] % 6) if palette else index.get(n)
        if quiet and n in hidden:
            cell = total-1
        elif cell is None:
            cell = start+int(np.argmin(np.linalg.norm(centres-places[n], axis=1)))
        hair.keep(n, hair.lock(n), strip=cell, material=name)
    ny = -(-total//NX)
    sheet = np.zeros((ny*CH, NX*CW, 3), np.float32)
    was = pixels_of(name)
    if start and was is None:
        raise ValueError('Cannot keep the existing strips. The source image is missing')
    if start:
        sheet[:min(len(was), len(sheet))] = was[:len(sheet), :, :3]
    for n, i in index.items():
        sheet[i//NX*CH:(i//NX+1)*CH, i%NX*CW:(i%NX+1)*CW] = cut[n][1]
    tint = np.median(np.concatenate([cut[n][1][::16, ::8].reshape(-1, 3) for n in own]), 0)
    if quiet:
        i = total-1
        base = min(own, key=lambda k: np.linalg.norm(cut[k][1][::16, ::8].mean((0, 1))-tint))
        calm = cut[base][1]
        sheet[i//NX*CH:(i//NX+1)*CH, i%NX*CW:(i%NX+1)*CW] = .84*(calm*.24+calm.mean((0, 1))*.76)
    tint = tint/max(tint.max(), .05)*.65+.35
    if start:
        tint = np.asarray(before['tint'])
    info = dict(nx=NX, ny=ny, count=total, style='brush29')
    for field, default in [('shine', .62), ('iridescence', .42)]:
        value = float(d.get(field, (before or {}).get(field, default)))
        if not 0<=value<=1:
            raise ValueError(field+' must be between 0 and 1')
        info[field] = before.get(field, default) if start else value
    head = s.head.name
    unpainted = [n for n in chosen if n in bpy.data.objects and 'pd_cell' not in bpy.data.objects[n]]
    frame = place_of(s)

    def do():
        active = bpy.data.materials.get(name)
        if (before is None and (active or bpy.data.images.get(name))) or (before and not active):
            raise ValueError('Hair material changed since the preview')
        if before and not np.array_equal(pixels_of(name), was):
            raise ValueError('The hair texture was painted since the preview')
        img = write_pixels(name, sheet)
        silk(bpy.data.materials.get(name) or bpy.data.materials.new(name), img, NX, ny, bpy.data.objects[head], *frame, tint=tint, info=info)
    stage.also(do, lambda: None)
    hair.commit(stage)

    def undo():
        for n in unpainted:
            if n in bpy.data.objects and 'pd_cell' in bpy.data.objects[n]:
                del bpy.data.objects[n]['pd_cell']
        m, img = bpy.data.materials.get(name), bpy.data.images.get(name)
        if before is None:
            if m and not m.users:
                bpy.data.materials.remove(m)
            if img and not img.users:
                bpy.data.images.remove(img)
        else:
            silk(m or bpy.data.materials.new(name), write_pixels(name, was[..., :3]), before['nx'], before['ny'], bpy.data.objects[head], *frame, tint=before['tint'], info=before)
    return dict(painted=len(chosen), strips=total-start, calm_rows=len(hidden) if quiet else 0, own_brushwork=len(cut), shared=len(chosen)-(total-start), material=name, pictures=[v.name for v in seen+list(extra.values())]), undo


def paint_step(d, stage):
    """The way back runs after the locks have their old material again, so it is put before them on the stage."""
    at = len(stage.steps)
    report, undo = hair_paint(d, stage)
    do, _ = stage.steps[at]
    stage.steps[at] = do, undo
    return report


def pixels_of(name):
    img = bpy.data.images.get(name)
    if not img:
        return None
    a = np.empty(img.size[0]*img.size[1]*4, np.float32)
    img.pixels.foreach_get(a)
    return a.reshape(img.size[1], img.size[0], 4)[::-1]


def write_pixels(name, a):
    h, w = a.shape[:2]
    img = bpy.data.images.get(name) or bpy.data.images.new(name, w, h)
    if tuple(img.size)!=(w, h):
        img.scale(w, h)
    img.pixels.foreach_set(np.concatenate([a[::-1], np.ones((h, w, 1), np.float32)], 2).astype(np.float32).ravel())
    img.update()
    img.pack()
    return img


def strip_uv(uv, cell, info):
    """Where a corner of a lock lies in the image with all strips. The same rule as in the material."""
    a = 1-np.abs(1-2*uv[:, 0])
    return np.c_[(cell%info['nx']+.03+.94*a)/info['nx'], 1-(cell//info['nx']+.01+.98*uv[:, 1])/info['ny']]


def place_of(scalp):
    """Centre of the hair in the head object's own space, and the light: from the front, above and a little from the side."""
    m = np.array(scalp.head.matrix_world)
    centre = (np.linalg.inv(m)@np.r_[scalp.centre, 1])[:3]
    turn = m[:3, :3]/np.linalg.norm(m[:3, :3], axis=0)
    return tuple(centre), turn, scalp.right, scalp.face, scalp.up


# ---------------------------------------------------------------- the material

def arrange(tree, output):
    """Put the controls above the surface and the brush network in upstream columns."""
    source = {}
    for edge in tree.links:
        source.setdefault(edge.to_node, []).append(edge.from_node)
    depths = {}
    pending = [(output, 0)]
    while pending:
        node, depth = pending.pop()
        if depths.get(node, -1)>=depth:
            continue
        depths[node] = depth
        pending.extend((prev, depth+1) for prev in source.get(node, ()))
    offsets = {}
    for node in list(tree.nodes):
        if node not in depths:
            tree.nodes.remove(node)  # No export-only coverage branch on a live material.
            continue
        node.select = False
        if node.type=='VALUE':
            node.location = (-330, 420 if node.name=='Shine' else 230)
            node.use_custom_color = True
            node.color = (.25, .16, .37)
            continue
        column = depths[node]
        node.location = (-320*column, offsets.get(column, 0))
        node.hide = node.type in {'MATH', 'VECT_MATH', 'COMBXYZ', 'SEPXYZ'}
        offsets[column] = node.location.y-(85 if node.hide else 500)


def silk(m, image, nx, ny, head=None, centre=None, turn=None, right=None, face=None, up=None,
         tint=(.5, .42, .95), info=None, squash=.85, bake=False):
    """Flat brush strokes with one shine for the whole head of hair.
    For a bake return the colour, alpha and fibre sockets before applying light.
    Only the lit material needs the head and its frame.
    """
    m.use_nodes = True
    m.surface_render_method = 'DITHERED'
    m.use_backface_culling = False
    nt = m.node_tree
    nt.nodes.clear()
    links = nt.links

    def node(kind, **more):
        n = nt.nodes.new(kind)
        for k, v in more.items():
            setattr(n, k, v)
        return n

    def feed(n, values):
        for i, v in enumerate(values):
            if isinstance(v, bpy.types.NodeSocket):
                links.new(v, n.inputs[i])
            elif v is not None:
                n.inputs[i].default_value = v
        return n

    def ma(op, *a, clamp=False):
        return feed(node('ShaderNodeMath', operation=op, use_clamp=clamp), a).outputs[0]

    def ve(op, *a):
        return feed(node('ShaderNodeVectorMath', operation=op), a).outputs['Value' if op=='DOT_PRODUCT' else 'Vector']

    def scaled(v, s):
        n = feed(node('ShaderNodeVectorMath', operation='SCALE'), (v,))
        links.new(s, n.inputs['Scale']) if isinstance(s, bpy.types.NodeSocket) else setattr(n.inputs['Scale'], 'default_value', s)
        return n.outputs[0]

    def step(x, a, b):
        n = node('ShaderNodeMapRange')
        n.interpolation_type = 'SMOOTHSTEP'
        return feed(n, (x, a, b, 0., 1.)).outputs[0]

    def vector(*a):
        return feed(node('ShaderNodeCombineXYZ'), a).outputs[0]

    def mixed(k, a, b):
        n = node('ShaderNodeMix', data_type='RGBA')
        c = [s for s in n.inputs if s.type=='RGBA']
        links.new(k, n.inputs[0]) if isinstance(k, bpy.types.NodeSocket) else setattr(n.inputs[0], 'default_value', k)
        links.new(a, c[0]); links.new(b, c[1])
        return next(s for s in n.outputs if s.type=='RGBA')

    def world(*a):
        return tuple(float(x) for x in a[0]*np.asarray(right)*-1+a[1]*np.asarray(face)+a[2]*np.asarray(up))
    uv = node('ShaderNodeSeparateXYZ')
    links.new(node('ShaderNodeUVMap', uv_map='Hair').outputs[0], uv.inputs[0])
    u, v = uv.outputs[0], uv.outputs[1]
    read = lambda kind, name: node('ShaderNodeAttribute', attribute_type=kind, attribute_name=name).outputs['Fac']
    cell = ma('ADD', read('OBJECT', 'pd_cell'), read('GEOMETRY', 'strip'))
    seed = ma('ADD', node('ShaderNodeObjectInfo').outputs['Random'], read('GEOMETRY', 'lock_random'))
    a = ma('PINGPONG', ma('MULTIPLY', u, 2.), 1.)
    under = ma('GREATER_THAN', u, .5)
    row = ma('FLOOR', ma('DIVIDE', ma('ADD', cell, .01), float(nx)))
    column = ma('MODULO', ma('ADD', cell, .01), float(nx))

    def paint(x, y):
        x, y = (ma('MINIMUM', ma('MAXIMUM', q, 0.), 1.) for q in (x, y))
        x = ma('DIVIDE', ma('ADD', ma('FLOOR', column), ma('MULTIPLY_ADD', x, .94, .03)), float(nx))
        y = ma('SUBTRACT', 1., ma('DIVIDE', ma('ADD', row, ma('MULTIPLY_ADD', y, .98, .01)), float(ny)))
        t = node('ShaderNodeTexImage', image=image, interpolation='Linear')
        links.new(vector(x, y), t.inputs[0])
        return t.outputs[0]

    def noise(across, along, more):
        n = node('ShaderNodeTexNoise')
        links.new(vector(ma('MULTIPLY', a, across), ma('MULTIPLY', v, along), ma('MULTIPLY_ADD', seed, 37., more)), n.inputs['Vector'])
        n.inputs['Scale'].default_value, n.inputs['Detail'].default_value = 1., 2.
        return n.outputs[0]
    # Broad broken paint follows the guide. Avoid fine parallel grooves.
    fine, wide = noise(8., 4., 0.), noise(5.5, 2.45, 9.)
    off = ma('SUBTRACT', fine, .5)

    def strokes(across, along, more, rag):
        """Long cells along the lock with drawn-out ends. Each is one flat colour, taken where its middle lies."""
        bend = ma('MULTIPLY', ma('SUBTRACT', wide, .5), 1.1)
        n = node('ShaderNodeTexVoronoi', voronoi_dimensions='3D', feature='F1')
        links.new(vector(ma('MULTIPLY_ADD', a, across, bend), ma('ADD', ma('MULTIPLY', v, along), ma('MULTIPLY', off, rag)), ma('MULTIPLY_ADD', seed, 37., more)), n.inputs['Vector'])
        n.inputs['Scale'].default_value, n.inputs['Randomness'].default_value = 1., .85
        p, h = node('ShaderNodeSeparateXYZ'), node('ShaderNodeSeparateXYZ')
        links.new(n.outputs['Position'], p.inputs[0]); links.new(n.outputs['Color'], h.inputs[0])
        return paint(ma('DIVIDE', ma('SUBTRACT', p.outputs[0], bend), across), ma('DIVIDE', p.outputs[1], along)), h.outputs[0], h.outputs[1]
    big, b1, _ = strokes(2.4, 2.7, 0., .42)
    small, s1, s2 = strokes(4.6, 5.2, 50., .6)
    top = ma('GREATER_THAN', s2, .58)
    local = paint(a, v)
    colours = ve('MAXIMUM', mixed(top, mixed(.38, big, local), small), scaled(local, .92))      # dark strokes stay close to the paint around them, light ones may stand out
    stroke = ma('MAXIMUM', ma('MULTIPLY', ma('ADD', ma('SUBTRACT', b1, .5), ma('MULTIPLY', ma('SUBTRACT', s1, .5), top)), .24), -.05)
    # Leave the root solid. Vary only the very edge and the tip.
    edge = ma('MULTIPLY', ma('MINIMUM', a, ma('SUBTRACT', 1., a)), 2.)
    alpha = step(ma('MULTIPLY_ADD', off, .075, edge), .015, .065)
    alpha = ma('MULTIPLY', alpha, ma('SUBTRACT', 1., step(ma('MULTIPLY_ADD', ma('SUBTRACT', wide, .5), .10, v), .965, 1.015)))
    # The game uses its own lighting. Keep the same dabs, fibres and underside.
    tone = ma('MULTIPLY', ma('ADD', ma('MULTIPLY_ADD', off, .08, 1.), stroke), ma('MULTIPLY_ADD', step(v, 0., .30), .32, .68))
    tone = ma('MULTIPLY', tone, ma('MULTIPLY_ADD', under, -.45, 1.))
    if bake:
        return scaled(colours, tone), alpha, fine
    # one shape for the light: the whole head of hair
    geo = node('ShaderNodeNewGeometry')
    ball = ve('SUBTRACT', node('ShaderNodeTexCoord', object=head).outputs['Object'], tuple(float(x) for x in centre))
    if np.abs(np.asarray(turn)-np.eye(3)).max()>1e-4:
        ball = vector(*(ve('DOT_PRODUCT', ball, tuple(float(x) for x in r)) for r in np.asarray(turn)))
    ball = ve('NORMALIZE', ve('MULTIPLY', ball, tuple(float(x) for x in 1-(1-squash)*np.abs(np.asarray(up)))))
    normal = ve('NORMALIZE', ve('ADD', scaled(ball, .79), scaled(geo.outputs['Normal'], .21)))
    hair_way = ve('NORMALIZE', ve('CROSS_PRODUCT', normal, node('ShaderNodeTangent', direction_type='UV_MAP', uv_map='Hair').outputs[0]))
    light = world(.39, .56, .735)

    def shine(power):
        t = ve('NORMALIZE', ve('ADD', hair_way, scaled(normal, ma('MULTIPLY', ma('SUBTRACT', s1, .5), .30))))
        d = ve('DOT_PRODUCT', t, ve('NORMALIZE', ve('ADD', geo.outputs['Incoming'], light)))
        q = ma('POWER', ma('SQRT', ma('SUBTRACT', 1., ma('MULTIPLY', d, d), clamp=True)), power)
        return ma('MULTIPLY', q, ma('MULTIPLY_ADD', ve('DOT_PRODUCT', normal, light), .9, .1, clamp=True))
    band = ma('MULTIPLY', step(shine(60.), .35, .95), step(ma('MULTIPLY_ADD', off, .25, b1), .38, .56))
    tone = ma('MULTIPLY', ma('MULTIPLY_ADD', ve('DOT_PRODUCT', normal, world(.30, .45, .84)), .20, .90), tone)
    tone = ma('MULTIPLY', tone, ma('MULTIPLY_ADD', step(ve('DOT_PRODUCT', ball, geo.outputs['Incoming']), -.45, .05), .45, .55))
    base = scaled(colours, tone)
    # Interrupted glints across the entire crown. Only the grazing band
    # changes hue. Keep the original pigment and the dark split at the root.
    def control(name, default, y):
        n = node('ShaderNodeValue')
        n.label = n.name = name.title()
        n.location = (100, y)
        n.outputs[0].default_value = (info or {}).get(name, default)
        return n.outputs[0]

    lustre = control('shine', .62, 700)
    iridescence = control('iridescence', .42, 500)
    ramp = node('ShaderNodeValToRGB', label='Broken opal highlight')
    cr = ramp.color_ramp
    cr.elements[0].color, cr.elements[1].color = (0, 0, 0, 1), (.034, .024, .055, 1)
    for at, c in [(.57, (0,0,0)), (.65,(.025,.016,.056)), (.70,(.008,.004,.012)),
                  (.78,(.07,.045,.11)), (.84,(.30,.21,.29)), (.875,(.076,.054,.12))]:
        cr.elements.new(at).color = (*c, 1)
    facing = ve('DOT_PRODUCT', normal, geo.outputs['Incoming'])
    gleam = ma('MULTIPLY_ADD', ma('SUBTRACT', s1, .5), .12, ve('DOT_PRODUCT', normal, light))
    links.new(gleam, ramp.inputs[0])
    sheen = scaled(ramp.outputs[0], ma('MULTIPLY', ma('MULTIPLY_ADD', wide, 1.2, .24), lustre))
    rim = ma('MULTIPLY', ma('SUBTRACT', 1., step(facing, .08, .52)), step(facing, -.22, .04))
    edge_colour = ve('ADD', (.055,.13,.24), scaled((.20,-.07,-.09), step(gleam, .24, .8)))
    glint = scaled(tuple(float(x) for x in tint), ma('MULTIPLY', band, .12))
    spec = ve('ADD', glint, scaled(colours, ma('MULTIPLY', shine(13.), .32)))
    glow = ve('ADD', scaled(base, .8), ve('ADD', sheen, scaled(spec, lustre)))
    glow = ve('ADD', glow, scaled(edge_colour, ma('MULTIPLY', rim, iridescence)))
    p = node('ShaderNodeBsdfPrincipled')
    links.new(scaled(base, .24), p.inputs['Base Color'])
    links.new(glow, p.inputs['Emission Color'])
    p.inputs['Emission Strength'].default_value = 1.
    p.inputs['Roughness'].default_value, p.inputs['Specular IOR Level'].default_value = .5, 0.
    links.new(normal, p.inputs['Normal'])
    # Closed sculpted guides already have a tapered silhouette.
    p.inputs['Alpha'].default_value = 1.
    output = node('ShaderNodeOutputMaterial')
    links.new(p.outputs[0], output.inputs[0])
    arrange(nt, output)
    m.diffuse_color = (*(float(x)*.25 for x in tint), 1)
    m['pd_strips'] = json.dumps(dict(info or dict(nx=nx, ny=ny, count=nx*ny), tint=[round(float(x), 4) for x in tint]))
    return m


OPS = dict(hair_bald=hair_bald, hair_cover=hair_cover, hair_paint=paint_step)
READS = {'hair_bald'}
