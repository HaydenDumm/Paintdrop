"""Match the face to the artwork: marks on the drawings, landmarks on the model, one camera per drawing, a careful match.

Marks are (u, v, sure) in the picture itself: u from the left, v from the top, 0..1. Moving the sheet never breaks them.
`_l` and `_r` are the character's own sides. Inside, a head uses core26.frame: x its own right, y forward, z up."""
from pathlib import Path
from types import SimpleNamespace

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import core26, face22

SIDED = ('eye_in', 'eye_out', 'pupil', 'mouth', 'jaw', 'ear_root', 'lobe')
FRONT = ('eye_in_l', 'eye_out_l', 'eye_in_r', 'eye_out_r', 'pupil_l', 'pupil_r', 'nose_tip', 'nose_base', 'mouth_l', 'mouth_r',
         'lip_centre', 'chin', 'jaw_l', 'jaw_r', 'ear_root_l', 'ear_root_r', 'lobe_l', 'lobe_r')
PROFILE = ('eye_out', 'eye_in', 'pupil', 'nose_tip', 'nose_base', 'lip_centre', 'mouth', 'chin', 'jaw', 'ear_root', 'lobe')
NAMES = dict(front=FRONT, profile=PROFILE)
FIXES = ('yaw', 'pitch', 'roll', 'mm_per_px')


def three(x):
    return float('%.3g'%x)


# ---------------------------------------------------------------- the picture in the scene

def picture(ref):
    """(image, empty or None) of an image empty, an image already in the file, or a picture file."""
    o = bpy.data.objects.get(ref) if isinstance(ref, str) else ref
    if isinstance(o, bpy.types.Object):
        if o.type!='EMPTY' or not o.data:
            raise ValueError('%s is no reference picture'%o.name)
        return o.data, o
    if ref in bpy.data.images:
        return bpy.data.images[ref], None
    if not Path(str(ref)).is_file():
        raise ValueError('There is no reference picture named %r'%ref)
    return bpy.data.images.load(str(ref), check_existing=True), None


def plane(o):
    """World corner at (0,0), the top left of the picture, and the vectors along u and v."""
    w, h = o.data.size[0]*o.data.display_aspect[0], o.data.size[1]*o.data.display_aspect[1]
    if not w or not h:
        raise ValueError('The picture of %s is missing'%o.name)
    k = o.empty_display_size/max(w, h)
    w, h, (a, b) = w*k, h*k, o.empty_image_offset
    m = np.array(o.matrix_world)
    p = lambda x, y: (m@[x, y, 0, 1])[:3]
    corner = p(a*w, (b+1)*h)
    return corner, p((a+1)*w, (b+1)*h)-corner, p(a*w, b*h)-corner


def on_plane(o, u, v):
    c, du, dv = plane(o)
    return c+u*du+v*dv


def hit(o, origin, ray):
    """(u, v, distance) where a ray meets the picture, or None."""
    c, du, dv = plane(o)
    m = np.c_[du, dv, -np.asarray(ray, float)]
    if abs(np.linalg.det(m))<1e-14:
        return None
    u, v, t = np.linalg.solve(m, np.asarray(origin, float)-c)
    return (float(u), float(v), float(t)) if 0<=u<=1 and 0<=v<=1 and t>0 else None


# ---------------------------------------------------------------- landmarks on the model

def round_things(stage, head, p, org, ax):
    """The two eyeballs: round meshes of the right size inside the head, one on each side."""
    found, size = [], np.ptp(p[:, 2])
    for o in bpy.context.view_layer.objects:
        if o.type!='MESH' or o==head or len(o.data.vertices)<24 or not o.visible_get():
            continue
        box = (np.array([o.matrix_world@Vector(c) for c in o.bound_box])-org)@ax.T
        d = np.ptp(box, axis=0)
        if d.max()>.4*size or d.min()<.06*size:
            continue
        a = (stage.world(o, {})-org)@ax.T
        d, c = np.ptp(a, axis=0), (a.min(0)+a.max(0))/2
        if d.max()<1.5*d.min() and .06*size<d.max()<.35*size and .1*size<abs(c[0])*2<.7*size and (c>p.min(0)).all() and (c<p.max(0)).all():
            found.append((abs(d.max()-d.min()), o, c[0]))
    out = [min((f for f in found if (f[2]<0)==left), key=lambda f: f[0], default=None) for left in (True, False)]
    return [f[1] for f in out if f]


def axes_of(stage, head, eyes):
    """core26.frame, facing the way the eyes sit when the scene does not say it."""
    org, ax = core26.frame(head)
    a = (stage.world(head, {})-org)@ax.T
    found = [core26.mesh(e, 'eye') for e in eyes] if eyes else round_things(stage, head, a, org, ax)
    if found and not bpy.context.scene.get('pd21_forward'):
        at = np.mean([((stage.world(o, {})-org)@ax.T).mean(0)[1] for o in found])
        if at<(a[:, 1].min()+a[:, 1].max())/2:
            org, ax = core26.frame(head, '+Y')
    return org, ax, found


class Face:
    """One head in its own axes, neutral expression, present pose, with everything that can be measured on it."""
    def __init__(self, stage, head, eyes=None):
        self.o = o = core26.mesh(head)
        self.stage = stage
        self.org, self.ax, self.eyes = axes_of(stage, o, eyes)
        self.a = a = self.local(stage.world(o, {}))
        self.tri = core26.triangles(o)
        slots = np.empty(len(o.data.loop_triangles), np.int32)
        o.data.loop_triangles.foreach_get('material_index', slots)
        self.skin = self.tri[slots==np.bincount(slots).argmax()]
        self.on_skin = np.zeros(len(a), bool)
        self.on_skin[self.skin] = True
        self.tree = BVHTree.FromPolygons(a.tolist(), self.skin.tolist())
        mid = a[self.on_skin&(np.abs(a[:, 0])<.05*np.ptp(a[:, 0]))]
        self.chin = mid[(mid@[0, .8, -.6]).argmax()]
        self.height = float(a[:, 2].max()-self.chin[2])
        if self.height<=0:
            raise ValueError('This head has no chin that can be measured')
        self.s = self.height/.2
        self.marks = {}
        self.measure()

    def local(self, w):
        return (np.asarray(w, float)-self.org)@self.ax.T

    def world(self, p):
        return np.asarray(p, float)@self.ax+self.org

    def front(self, x, z, tree=None):
        r = (tree or self.tree).ray_cast(Vector((x, 1., z)), Vector((0, -1, 0)))[0]
        return None if r is None else r.y

    def near(self, p):
        d = ((self.a-p)**2).sum(1)
        d[~self.on_skin] = np.inf
        return int(d.argmin())

    def measure(self):
        a, s, m = self.a, self.s, self.marks
        m['chin'] = self.chin
        z = np.arange(self.chin[2], self.chin[2]+.12*s, .0005*s)
        y = np.array([np.nan if (v := self.front(0, q)) is None else v for q in z])
        good = np.isfinite(y)
        z, y = z[good], y[good]
        up = z-self.chin[2]
        band = (up>.035*s)&(up<.1*s)
        tip = int(np.flatnonzero(band)[y[band].argmax()]) if band.any() else None
        lip = self.mouth()
        if tip is not None:
            m['nose_tip'] = np.array([0, y[tip], z[tip]])
            # The corner under the nose is the point furthest behind the line from the tip to the upper lip.
            low = (z>(lip+.002*s if lip else z[tip]-.03*s))&(z<z[tip])
            if low.sum()>4:
                i = np.flatnonzero(low)
                q = i[:max(3, len(i)//3)]
                foot = q[y[q].argmax()]
                i = np.arange(foot, tip)
                if len(i)>3:
                    t = (z[i]-z[foot])/(z[tip]-z[foot])
                    k = i[(y[foot]+(y[tip]-y[foot])*t-y[i]).argmax()]
                    m['nose_base'] = np.array([0, y[k], z[k]])
        for e in self.eyes:
            self.eye(e)
        lip = lip or self.chin[2]+.04*s
        level = self.chin[2]+.65*(lip-self.chin[2])
        for side, sign in (('l', -1), ('r', 1)):
            low = np.flatnonzero(self.on_skin&(np.abs(a[:, 2]-level)<.004*s)&(a[:, 1]<self.chin[1]-.02*s)&(a[:, 0]*sign>.02*s))
            if len(low):
                m['jaw_'+side] = a[low[(a[low, 0]*sign).argmax()]]
        self.ears = {}
        for side, sign in (('l', -1), ('r', 1)):
            self.ear(side, sign)

    def mouth(self):
        """Corners and line of the lips from the movement of the open expression. Returns the height of the line."""
        name = next((k for k in self.stage.blocks(self.o) if k.lower()=='open'), None)
        if not name:
            return None
        t = face22.Mouth.__new__(face22.Mouth)
        t.h = SimpleNamespace(a=self.a, s=self.s, chin=self.chin, faces=self.skin.tolist())
        t.d = self.local(self.stage.world(self.o, {name: 1}))-self.a
        t.ta, t.far = self.tree, float(self.a[:, 1].max()+.1*self.s)
        try:
            t.line()
        except ValueError:
            return None
        for n, x, z in (('mouth_l', t.xs[0], t.zs[0]), ('mouth_r', t.xs[-1], t.zs[-1]), ('lip_centre', 0., t.z)):
            y = t.front(t.ta, x, z)
            if y is not None:
                self.marks[n] = np.array([x, y, z])
        return t.z

    def eye(self, o):
        p = self.local(self.stage.world(o, {}))
        tree = BVHTree.FromPolygons(p.tolist(), core26.triangles(o).tolist())
        lo, hi, s = p.min(0), p.max(0), self.s
        c = (lo+hi)/2
        side = '_l' if c[0]<0 else '_r'
        front = np.flatnonzero(p[:, 1]>c[1]+.35*(hi[1]-lo[1])/2)
        fan = np.bincount(core26.triangles(o).ravel(), minlength=len(p))
        pole = front[fan[front].argmax()]
        if fan[pole]<10:            # no fan of triangles at the pupil: the point furthest in front
            pole = front[p[front, 1].argmax()]
        self.marks['pupil'+side] = p[pole]
        seen = []
        for x in np.arange(lo[0]-.001*s, hi[0]+.001*s, .0005*s):
            for z in np.arange(lo[2], hi[2], .0005*s):
                y = self.front(x, z, tree)
                if y is not None and (self.front(x, z) or -9.)<y:
                    seen.append((x, y, z))
        if len(seen)<20:
            return
        seen = np.array(seen)
        order = np.abs(seen[:, 0]).argsort()
        n = max(2, len(seen)//150)
        for name, q in (('eye_in', order[:n]), ('eye_out', order[-n:])):
            self.marks[name+side] = self.a[self.near(seen[q].mean(0))]

    def ear(self, side, sign):
        """The ear stands out from the smooth side of the skull. Root: its front edge at half height. Lobe: its lowest skin."""
        a, s = self.a, self.s
        out = a[:, 0]*sign
        lateral = np.flatnonzero(self.on_skin&(out>0)&(a[:, 2]>self.chin[2]+.01*s)&(a[:, 1]<self.chin[1]-.02*s))
        if len(lateral)<20:
            return
        tip = a[lateral[out[lateral].argmax()]]
        d = np.linalg.norm(a[lateral, 1:]-tip[1:], axis=1)
        ring = lateral[(d>.032*s)&(d<.06*s)&(out[lateral]>.4*out.max())]
        disc = lateral[d<.045*s]
        if len(ring)<12:
            return
        f = lambda i: np.c_[np.ones(len(i)), *(a[i, 1:]-tip[1:]).T, *((a[i, 1:]-tip[1:])**2).T, np.prod(a[i, 1:]-tip[1:], axis=1)]
        fit = ring
        for _ in range(3):
            c = np.linalg.lstsq(f(fit), out[fit], rcond=None)[0]
            r = out[ring]-f(ring)@c
            fit = ring[np.abs(r-np.median(r))<2*np.median(np.abs(r-np.median(r)))+1e-5]
        ear = disc[out[disc]-f(disc)@c>.0035*s]
        if len(ear)<8 or np.ptp(a[ear, 2])<.02*s:
            return
        self.ears[side] = ear
        e = a[ear]
        self.marks['lobe_'+side] = e[e[:, 2].argsort()[:3]].mean(0)
        middle = e[np.abs(e[:, 2]-(e[:, 2].min()+e[:, 2].max())/2)<.15*np.ptp(e[:, 2])]
        self.marks['ear_root_'+side] = middle[middle[:, 1].argmax()]

    def named(self, name):
        """Places on the model behind one mark: a profile mark without a side means both sides."""
        if name in self.marks:
            return [name]
        return [n for n in (name+'_l', name+'_r') if n in self.marks]


def facing(names, cam):
    """Of the two sides of the head, the one this camera sees."""
    return names[-1] if cam.base=='right' else names[0]


def find(stage, head, eyes=None):
    """{name: (nearest vertex of the head, world place)}. Pupils lie on the eyeball, their vertex is the closest skin."""
    f = Face(stage, head, eyes)
    return {n: (f.near(p), f.world(p)) for n, p in f.marks.items()}


def blob(a, centre, radii):
    return 1-face22.smooth((np.linalg.norm((a-centre)/radii, axis=1)-.75)/.6)


def regions(stage, head, face=None):
    """{region: weight per vertex}, soft at the borders. Neighbours overlap."""
    f = face or Face(stage, head)
    a, s, m = f.a, f.s, f.marks
    out = {n: np.zeros(len(a)) for n in core26.REGIONS}
    eye = f.chin[2]+.09*s
    for side in 'lr':
        p = [m[n+side] for n in ('eye_in_', 'eye_out_') if n+side in m]
        if len(p)==2:
            c, w = (p[0]+p[1])/2, np.linalg.norm(p[0]-p[1])
            eye = c[2]
            out['eye_'+side] = blob(a, c, [.72*w, .9*w, .5*w])
            out['brows'] = np.maximum(out['brows'], blob(a, c+[0, 0, .62*w], [.8*w, w, .3*w]))
        if side in f.ears:
            e = a[f.ears[side]]
            c, r = (e.min(0)+e.max(0))/2, np.ptp(e, axis=0)/2+.004*s
            near = np.min([np.linalg.norm(a-q, axis=1) for q in e[::max(1, len(e)//200)]], axis=0)
            out['ear_'+side] = blob(a, c, r*1.5)*(1-face22.smooth((near-.001*s)/(.006*s)))
    ears = np.maximum(out['ear_l'], out['ear_r'])
    side = 1-face22.smooth((f.chin[1]-.075*s-a[:, 1])/(.03*s))      # 1 in front of the ears
    tip, base = m.get('nose_tip', f.chin+[0, .01*s, .055*s]), m.get('nose_base', f.chin+[0, 0, .045*s])
    out['nose'] = blob(a, np.array([0, tip[1], (base[2]+eye)/2]), [.018*s, .035*s, (eye-base[2])/2+.002*s])
    lip = m.get('lip_centre', f.chin+[0, 0, .03*s])
    half = (m['mouth_r'][0]-m['mouth_l'][0])/2 if 'mouth_l' in m and 'mouth_r' in m else .024*s
    out['mouth'] = blob(a, lip, [half*1.15, .03*s, .012*s])
    out['chin'] = blob(a, f.chin+[0, 0, .004*s], [.022*s, .025*s, .014*s])
    under = face22.smooth((f.chin[2]-a[:, 2]+.10*np.maximum(0, f.chin[1]-a[:, 1]))/(.012*s)-.4)
    out['neck'] = under*(a[:, 2]<f.chin[2]+.02*s)
    up = face22.smooth((a[:, 2]-eye-.028*s)/(.014*s))
    out['forehead'] = up*side
    out['back'] = (1-side)*(1-ears)*(1-out['neck'])
    low = 1-face22.smooth((a[:, 2]-lip[2]-.004*s)/(.014*s))
    out['jaw'] = low*(1-out['neck'])*(1-out['chin'])*(1-out['mouth'])*side*(1-ears)
    eyes = np.max([out[n] for n in ('eye_l', 'eye_r', 'brows', 'nose', 'mouth')], axis=0)
    out['cheeks'] = (1-low)*(1-up)*side*(1-eyes)*(1-ears)
    return out


# ---------------------------------------------------------------- the camera of a drawing

BASE = dict(front=[[-1, 0, 0], [0, 0, 1], [0, 1, 0]], left=[[0, -1, 0], [0, 0, 1], [-1, 0, 0]], right=[[0, 1, 0], [0, 0, 1], [1, 0, 0]])


class Camera:
    """How one drawing sees the head. The head stays upright: the tilt of the drawing belongs to its camera.
    yaw, pitch and roll are degrees away from the straight view; focal is the distance in metres, None without perspective."""
    def __init__(self, face, size, base='front', values=(0, 0, 0, 1000, 0, 0, 0)):
        self.org, self.ax, self.size, self.base = face.org, face.ax, size, base
        self.v = np.array(values, float)    # yaw, pitch, roll, pixels per metre, centre x, centre y, 1/distance
        self.residual, self.error, self.degrees, self.percent = {}, 0., None, None

    yaw = property(lambda c: float(c.v[0]))
    pitch = property(lambda c: float(c.v[1]))
    roll = property(lambda c: float(c.v[2]))
    scale = property(lambda c: float(c.v[3]))
    mm_per_px = property(lambda c: 1000/float(c.v[3]))
    focal = property(lambda c: 1/float(c.v[6]) if c.v[6]>1e-6 else None)

    def axes(self, v=None):
        """Rows right, up, towards the viewer, in the head's own axes."""
        y, p, r = np.radians((self.v if v is None else v)[:3])
        cy, sy, cp, sp, cr, sr = np.cos(y), np.sin(y), np.cos(p), np.sin(p), np.cos(r), np.sin(r)
        turn = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])@[[1, 0, 0], [0, cp, -sp], [0, sp, cp]]@np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        return turn@np.array(BASE[self.base], float)

    def local(self, p, v=None):
        v = self.v if v is None else v
        q = np.asarray(p, float)@self.axes(v).T
        k = v[3]/np.maximum(1-q[:, 2]*v[6], .2)
        return np.c_[v[4]+k*q[:, 0], v[5]-k*q[:, 1]]

    def project(self, world):
        return self.local((np.atleast_2d(np.asarray(world, float))-self.org)@self.ax.T)

    def rays(self, p):
        """Unit directions towards the viewer at places given in the head's axes."""
        r = self.axes()
        if not self.v[6]:
            return np.broadcast_to(r[2], (len(p), 3))
        d = r[2]/self.v[6]-p
        return d/np.linalg.norm(d, axis=1)[:, None]

    def fit(self, p, want, weight, fixed=()):
        """Robust least squares. Soft limits keep a flat set of marks from turning the head for nothing."""
        lean = np.array([1/8, 1/12, 1/8, 0, 0, 0, 0])*.006*np.hypot(*self.size)
        unit = np.array([1, 1, 1, self.v[3]*.01, 1, 1, .1])
        def solve(free, start):
            v, rows = start.copy(), None
            for turn in range(40):
                e = self.local(p, v)-want
                size = np.linalg.norm(e, axis=1)
                noise = max(1., 1.5*np.median(size))
                w = np.sqrt(weight*np.minimum(1, noise/np.maximum(size, 1e-9)))
                rows = np.column_stack([((self.local(p, v+unit*(np.arange(7)==k)*1e-3)-want-e)*w[:, None]).ravel()/1e-3 for k in free])
                soft = np.array([np.where(np.arange(7)==k, lean, 0)[free] for k in range(3)])
                m = np.vstack([rows, soft])
                step = np.linalg.lstsq(m, -np.r_[(e*w[:, None]).ravel(), lean[:3]*v[:3]], rcond=None)[0]
                v[free] += step*unit[free]
                if np.abs(step).max()<1e-5:
                    break
            e = np.linalg.norm(self.local(p, v)-want, axis=1)
            spread = float(np.sqrt((w[:, None]**2*(self.local(p, v)-want)**2).sum()/max(1, 2*len(p)-len(free))))
            return v, e, spread, m
        free = [k for k in range(6) if k not in fixed]
        v, e, spread, m = solve(free, self.v)
        if len(p)>=9:
            v2, e2, spread2, m2 = solve(free+[6], v)
            if 1e-3<v2[6]<3 and spread2<.8*spread:
                v, e, spread, m, free = v2, e2, spread2, m2, free+[6]
        self.v, self.error = v, float(np.sqrt((e**2).mean()))
        sure = np.zeros(7)
        sure[free] = np.sqrt(np.diag(np.linalg.pinv(m.T@m)))*spread*unit[free]
        self.degrees, self.percent = float(np.hypot(*sure[:2])), float(100*sure[3]/v[3])
        return e


def base_of(view, entry):
    return 'front' if view=='front' else entry.get('facing', 'left')


def known(stage, head):
    kept = getattr(stage, 'marks26', {})
    return kept.get(head.name) or core26.settings(head).get('marks') or {}


def pixels(points, size):
    return np.array([p[:2] for p in points], float).reshape(-1, 2)*size


def camera_of(face, view, entry):
    img = bpy.data.images.get(entry['image'])
    size = np.array(img.size if img and img.size[0] else entry['size'], float)
    pairs = [(n, face.marks[k[0]] if len(k)==1 or base_of(view, entry)=='left' else face.marks[k[1]], p)
             for n, p in entry['points'].items() if (k := face.named(n))]
    if len(pairs)<4:
        raise ValueError('The %s drawing needs at least 4 marks, better 8'%view)
    q, want = np.array([p[1] for p in pairs]), pixels([p[2] for p in pairs], size)
    cam = Camera(face, size, base_of(view, entry))
    flat = cam.local(q, np.r_[0, 0, 0, 1., 0, 0, 0])
    scale = np.linalg.norm(want-want.mean(0))/max(np.linalg.norm(flat-flat.mean(0)), 1e-9)
    cam.v[3], fixed = scale, []
    for k, n in enumerate(FIXES):
        if n in entry.get('camera', {}):
            cam.v[k] = 1000/entry['camera'][n] if n=='mm_per_px' else entry['camera'][n]
            fixed.append(k)
    cam.v[4:6] = (want-flat*cam.v[3]).mean(0)
    e = cam.fit(q, want, np.array([1. if p[2][2] else .15 for p in pairs]), fixed)
    cam.residual = {p[0]: float(x) for p, x in zip(pairs, e)}
    return cam


def cameras(stage, head, face=None):
    """{view: Camera} for every drawing with marks."""
    head = core26.mesh(head)
    face = face or Face(stage, head)
    return {v: camera_of(face, v, e) for v, e in known(stage, head).items() if v in NAMES}


def camera_report(cam):
    out = dict(yaw=three(cam.yaw), pitch=three(cam.pitch), roll=three(cam.roll), mm_per_px=three(cam.mm_per_px),
               error_px=three(cam.error), unsure_deg=three(cam.degrees), unsure_percent=three(cam.percent))
    if cam.focal:
        out['distance_m'] = three(cam.focal)
    return out


# ---------------------------------------------------------------- op marks

def guess(face, view, img, empty, crop, facing):
    """First marks from the model itself, seen straight. Always unsure."""
    size = np.array(img.size, float)
    u0, v0, u1, v1 = crop or (0, 0, 1, 1)
    base = 'front' if view=='front' else facing
    right = np.array(BASE[base][0], float)
    names = [n for n in NAMES[view] if face.named(n)]
    p = np.array([face.marks[face.named(n)[0 if base!='right' else -1]] for n in names])
    if empty and not crop:
        # A picture hung in the size and height of the model gives scale and height. Beside the model it is centred.
        c, du, dv = plane(empty)
        k = 1/np.linalg.norm(du)
        w = face.world(p)
        v = (w-c)@dv/(dv@dv)
        u = (w-c)@du/(du@du)
        if abs(du@face.ax.T@right)*k<.9 or du@face.ax.T@right<0 or not (.2<u.mean()<.8):
            u = .5+(p-(face.a.min(0)+face.a.max(0))/2)@right*k
        if .05<v.min() and v.max()<.98:
            return {n: [round(float(a), 5), round(float(b), 5), 0] for n, a, b in zip(names, u, v)}
    k = .5*(v1-v0)*size[1]/face.height
    x = (u0+u1)/2*size[0]+(p-(face.a.min(0)+face.a.max(0))/2)@right*k
    y = (v0+.72*(v1-v0))*size[1]-(p[:, 2]-face.chin[2])*k
    return {n: [round(float(a/size[0]), 5), round(float(b/size[1]), 5), 0] for n, a, b in zip(names, x, y)}


def keep(stage, head, views):
    """Write the marks when the batch is applied. Steps after this one already see them."""
    old = core26.settings(head).get('marks')
    if not hasattr(stage, 'marks26'):
        stage.marks26 = {}
    stage.marks26[head.name] = views
    name = head.name
    stage.also(lambda: core26.settings(core26.mesh(name), {'marks': views}), lambda: core26.settings(core26.mesh(name), {'marks': old}))


def op_marks(d, stage):
    head, view = core26.mesh(d.get('head'), 'head'), d.get('view', 'front')
    if view not in NAMES:
        raise ValueError('view is front or profile')
    views = {k: dict(v) for k, v in known(stage, head).items()}
    entry = dict(views.get(view, {}))
    face = Face(stage, head, d.get('eyes'))
    changed = False
    if d.get('reference'):
        img, empty = picture(d['reference'])
        if entry.get('image')!=img.name:
            entry = {}
        entry.update(image=img.name, size=list(img.size))
        if empty:
            entry['reference'] = empty.name
        changed = True
    if not entry:
        return dict(head=head.name, view=view, points={}, hint='Give a reference picture', model=sorted(face.marks))
    if d.get('crop'):
        entry['crop'] = [float(x) for x in d['crop']]
    given = {}
    for n, p in (d.get('points') or {}).items():
        if n not in NAMES[view]:
            raise ValueError('There is no %s mark named %s. Use: %s'%(view, n, ', '.join(NAMES[view])))
        if p is None:
            given[n] = None
            continue
        if not (len(p)>=2 and 0<=p[0]<=1 and 0<=p[1]<=1):
            raise ValueError('%s needs [u, v] between 0 and 1'%n)
        given[n] = [round(float(p[0]), 5), round(float(p[1]), 5), int(bool(p[2])) if len(p)>2 else 1]
    points = dict(entry.get('points', {}))
    points.update(given)
    points = {n: p for n, p in points.items() if p}
    if view=='profile':
        if d.get('facing') in ('left', 'right'):
            entry['facing'] = d['facing']
        elif 'nose_tip' in given and any(n in points for n in ('ear_root', 'lobe', 'jaw')):
            back = next(points[n] for n in ('ear_root', 'lobe', 'jaw') if n in points)
            entry['facing'] = 'left' if points['nose_tip'][0]<back[0] else 'right'
        entry.setdefault('facing', 'left')
    if d.get('camera') is not None:
        if set(d['camera'])-set(FIXES):
            raise ValueError('camera takes '+', '.join(FIXES))
        entry['camera'] = {k: float(v) for k, v in {**entry.get('camera', {}), **d['camera']}.items() if v is not None}
        if entry['camera'].get('mm_per_px', 1)<=0:
            raise ValueError('mm_per_px must be above 0')
    changed |= bool(given) or bool(d.get('camera') is not None) or bool(d.get('crop')) or bool(d.get('facing'))
    entry['points'] = points
    if not points and changed:
        img = bpy.data.images[entry['image']]
        entry['points'] = guess(face, view, img, bpy.data.objects.get(entry.get('reference', '')), entry.get('crop'), entry.get('facing', 'left'))
    if changed:
        views[view] = entry
        keep(stage, head, views)
    points = entry['points']
    out = dict(head=head.name, view=view, picture=entry['image'], marks=len(points),
               unsure=[n for n, p in points.items() if not p[2]], missing=[n for n in NAMES[view] if n not in points])
    if not given:
        out['points'] = {n: [three(p[0]), three(p[1])] for n, p in points.items()}
    if view=='profile':
        out['facing'] = entry['facing']
    if len(points)>=4:
        cam = camera_of(face, view, entry)
        worst = sorted(cam.residual.items(), key=lambda r: -r[1])[:4]
        out.update(camera=camera_report(cam), worst_px={n: three(e) for n, e in worst})
    return out


# ---------------------------------------------------------------- the jaw line

def grey(img):
    a = np.empty(len(img.pixels), np.float32)
    img.pixels.foreach_get(a)
    a = a.reshape(img.size[1], img.size[0], -1)[::-1]
    return a[..., :3]@np.array([.3, .59, .11], np.float32)


def jaw_line(face, cam, img):
    """Six places on the model's jaw edge from chin to ear, and how far the drawn edge lies from each.
    Rows (place, head axes; direction down in the picture; pixels to the drawing, or None where nothing clear is drawn)."""
    a, tri = face.a, face.skin
    n = np.zeros_like(a)
    f = np.cross(a[tri[:, 1]]-a[tri[:, 0]], a[tri[:, 2]]-a[tri[:, 0]])
    for i in range(3):
        np.add.at(n, tri[:, i], f)
    n /= np.linalg.norm(n, axis=1)[:, None]+1e-20
    sign = -1 if cam.base=='left' else 1
    side = 'l' if sign<0 else 'r'
    lobe = face.marks.get('lobe_'+side)
    if lobe is None or 'jaw_'+side not in face.marks:
        return []
    light, s, rows, reach = grey(img), face.s, [], .012*face.s*cam.scale
    top = face.marks.get('lip_centre', face.chin+[0, 0, .03*s])[2]
    for t in np.linspace(.12, .88, 6):
        y = face.chin[1]+(lobe[1]+.006*s-face.chin[1])*t
        slab = np.flatnonzero(face.on_skin&(np.abs(a[:, 1]-y)<.0035*s)&(a[:, 0]*sign>.004*s)&(a[:, 2]>face.chin[2]-.004*s)&(a[:, 2]<max(top, lobe[2])))
        if not len(slab):
            continue
        k = slab[(n[slab]@[.6*sign, 0, -.8]).argmax()]
        c = cam.local(a[k][None])[0]
        steps = np.arange(-reach, reach+.5)
        cols = np.array([[light[int(np.clip(c[1]+q, 0, light.shape[0]-1)), int(np.clip(c[0]+w, 0, light.shape[1]-1))] for q in steps] for w in (-3, -1, 1, 3)]).mean(0)
        smooth = np.convolve(cols, np.ones(5)/5, 'same')
        fall = np.r_[np.zeros(4), smooth[:-8]-smooth[8:], np.zeros(4)]
        fall[:6] = fall[-6:] = 0
        j = int(fall.argmax())
        rows.append((a[k], float(steps[j]) if fall[j]>.06 else None))
    return rows


# ---------------------------------------------------------------- op match

def free_of(face, parts, d, locks):
    """1 where the match may move the skin. Ears move as a piece later, the seam to the body never moves."""
    use = face22.edge_use(face.skin.tolist())
    a, s = face.a, face.s
    # Only the open rim at the neck holds still. Seams at lashes and lids are open rims too, but not low down.
    rim = np.array(sorted({v for e, f in use.items() if len(f)==1 for v in e if a[v, 2]<face.chin[2]-.002*s}), int)
    free = np.ones(len(a))
    if len(rim):
        near = np.full(len(a), np.inf)
        for v in rim[::max(1, len(rim)//160)]:
            near = np.minimum(near, ((a-a[v])**2).sum(1))
        free = face22.smooth((np.sqrt(near)-.004*s)/(.016*s))
    free *= face22.smooth((a[:, 1]-(face.chin[1]-.125*s))/(.05*s))
    limit = d.get('regions')
    for n in list(limit or [])+list(locks):
        if n not in parts:
            raise ValueError('There is no region named %s. Use: %s'%(n, ', '.join(core26.REGIONS)))
    if limit:
        free *= np.max([parts[n] for n in limit], axis=0)
    for n in locks:
        free *= 1-parts[n]
    return free


def with_head(stage, face, words, given):
    """Teeth or earrings of this head: the named ones, or visible meshes with that word in the name that sit in its box."""
    if given is not None:
        return [core26.mesh(n) for n in ([given] if isinstance(given, str) else given)]
    lo, hi, out = face.a.min(0)-.02*face.s, face.a.max(0)+.02*face.s, []
    for o in bpy.context.view_layer.objects:
        if o.type=='MESH' and o.visible_get() and any(w in o.name.lower() for w in words) and o!=face.o:
            c = face.local(stage.world(o, {})).mean(0)
            if ((c>lo-[0, 0, .02*face.s])&(c<hi)).all():
                out.append(o)
    return out


def op_match(d, stage):
    head = core26.mesh(d.get('head'), 'head')
    amount, limit, protect = float(d.get('amount', .5)), float(d.get('max_mm', 3))/1000, d.get('protect', 'front')
    if not 0<=amount<=1 or not limit>0:
        raise ValueError('amount is 0 to 1 and max_mm above 0')
    if protect not in ('front', None):
        raise ValueError('protect is front or null')
    face = Face(stage, head, d.get('eyes'))
    marks = known(stage, head)
    views = [v for v in d.get('views', ['front', 'profile']) if v in marks]
    if not views:
        raise ValueError('Mark a drawing first: there are no marks for this head')
    if protect and 'front' not in marks:
        raise ValueError('Mark the front drawing first, or pass protect null: its view cannot be protected yet')
    cams = {v: camera_of(face, v, marks[v]) for v in set(views)|({'front'} if protect else set())}
    parts, s = regions(stage, head, face), face.s
    free = free_of(face, parts, d, d.get('locks', core26.settings(head).get('locks') or []))
    # What each drawing asks of each landmark: rows of a small linear system in metres.
    asks = {n: [] for n in face.marks}
    for v in views:
        cam = cams[v]
        r = cam.axes()
        for n, p in marks[v]['points'].items():
            if not p[2] and not d.get('unsure'):
                continue
            both = face.named(n)
            if not both:
                continue
            # A profile shows one side. The far side takes the same correction.
            e = (np.array(p[:2])*cam.size-cam.local(face.marks[facing(both, cam)][None])[0])/cam.scale
            for k in both:
                asks[k] += [(v, n, r[0], e[0]), (v, n, r[1], -e[1])]
    jaw, extra = [], []     # the drawn jaw line against the model's
    if 'profile' in views:
        img = bpy.data.images.get(marks['profile']['image'])
        if img and img.size[0]:
            jaw = jaw_line(face, cams['profile'], img)
    if d.get('jaw') and jaw:
        cam, r = cams['profile'], cams['profile'].axes()
        for p, gap in jaw:
            if gap is not None:
                for q in (p, p*[-1, 1, 1]):
                    extra.append((q, [('profile', 'jaw line', r[1], -gap/cam.scale)]))
    places, want, conflicts = [], [], {}
    px = 1024/face.height
    front = cams.get('front')
    for name, p, rows in [(n, face.marks[n], asks[n]) for n in face.marks]+[('jaw line', p, r) for p, r in extra]:
        move = np.zeros(3)
        if rows and protect:
            ray = front.rays(p[None])[0]
            side = [r for r in rows if r[0]=='profile']
            if side:
                j, e = np.array([r[2]@ray for r in side]), np.array([r[3] for r in side])
                move = ray*(j@e)/(j@j+.05)
                left = np.abs(e-np.array([r[2] for r in side])@move).max()*px
                if left>4:
                    conflicts[side[0][1]] = max(round(float(left)), conflicts.get(side[0][1], 0))
        elif rows:
            m, e = np.array([r[2] for r in rows]), np.array([r[3] for r in rows])
            w = np.array([1. if r[0]=='front' or abs(r[2][2])<.5 else .4 for r in rows])
            move = np.linalg.lstsq(np.vstack([m*w[:, None], np.eye(3)*.02]), np.r_[e*w, 0, 0, 0], rcond=None)[0]
        places.append(p); want.append(move*amount)
    places, want = np.array(places), np.array(want)
    if d.get('symmetric'):
        flip = [int(((places*[-1, 1, 1]-p)**2).sum(1).argmin()) for p in places]
        want = (want+want[flip]*[-1, 1, 1])/2
    want *= np.minimum(1, limit/np.maximum(np.linalg.norm(want, axis=1), 1e-12))[:, None]
    radius = float(d.get('radius_mm', 60))/1000*s
    solve = np.linalg.solve(face22.kernel(places, places, radius)+np.eye(len(places))*.05, want)
    def field(p):
        m = face22.kernel(p, places, radius)@solve
        if protect:
            ray = front.rays(p)
            m = ray*(m*ray).sum(1)[:, None]
        return m*np.minimum(1, limit/np.maximum(np.linalg.norm(m, axis=1), 1e-12))[:, None]
    move = field(face.a)*free[:, None]
    # Ears keep their form: each takes the movement of the skin at its root.
    for side in face.ears:
        k, w = face.near(face.marks['ear_root_'+side]), parts['ear_'+side]
        move = move*(1-w)[:, None]+move[k]*w[:, None]
    # Lids and lashes keep their depth to the eyeball, which moves as one piece. Else it comes through them.
    ray = front.rays(face.a) if front else np.array([[0., 1., 0.]])
    for side in ('l', 'r'):
        w, deep = parts['eye_'+side], (move*ray).sum(1)
        if (w>.5).any():
            move += ray*((deep[w>.5].mean()-deep)*w)[:, None]
    stay = np.linalg.norm(move, axis=1)<2e-6
    move[stay] = 0
    seen = front or cams['profile']
    shift = np.linalg.norm(seen.local(face.a+move)-seen.local(face.a), axis=1).max()/seen.scale*px
    ids = np.flatnonzero(~stay)
    stage.edit(head, ids, stage.to_own(head, move@face.ax)[ids])
    carried = {}
    def carry(o, delta, which=None):
        """One rigid move for a hard part, or for one loose half of it."""
        n = len(o.data.vertices)
        which = np.arange(n) if which is None else which
        if len(which) and np.linalg.norm(delta)>2e-6:
            stage.edit(o, which, stage.to_own(o, np.tile(delta@face.ax, (n, 1)))[which])
            carried[o.name] = max(three(np.linalg.norm(delta)*1000), carried.get(o.name, 0))
    for o in face.eyes:
        c = face.local(stage.world(o, {})).mean(0)
        w = parts['eye_l' if c[0]<0 else 'eye_r']
        ring = w>.5
        if ring.any():
            carry(o, move[ring].mean(0))
    lips = parts['mouth']>.6
    if lips.any():
        for o in with_head(stage, face, ('teeth', 'tongue'), d.get('teeth')):
            carry(o, move[lips].mean(0))
    for o in with_head(stage, face, ('earring',), d.get('earrings')):
        p = face.local(stage.world(o, {}))
        for side, sign in (('l', -1), ('r', 1)):
            if side in face.ears:
                carry(o, move[face.near(face.marks['lobe_'+side])], np.flatnonzero(p[:, 0]*sign>0))
    drift = {}
    for v in views:
        cam, rows = cams[v], {}
        for n, p in marks[v]['points'].items():
            k = face.named(n)
            if k:
                k = facing(k, cam)
                at = np.array(p[:2])*cam.size
                moved = face.marks[k]+(move[face.near(face.marks[k])])
                off = [round(float(np.linalg.norm(cam.local(q[None])[0]-at)/cam.scale*px)) for q in (face.marks[k], moved)]
                rows[n] = off[0] if v=='front' and protect else off
        drift[v] = rows
    out = dict(drift_px=drift, front_moved_px=round(float(shift), 3) if front else None, max_mm=three(np.linalg.norm(move, axis=1).max()*1000),
               with_it=carried)
    if conflicts:
        out['conflicts'] = conflicts
    if jaw:
        mm = 1000/cams['profile'].scale
        out['jaw_mm'] = [None if g is None else three(g*mm) for _, g in jaw]
    return out


# ---------------------------------------------------------------- marking by hand

SURE, UNSURE, LINE = (1., .78, .25, 1.), (1., 1., 1., .75), (1., .3, .25, 1.)
_draw = {}


def to_screen(region, r3d, p):
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    return location_3d_to_region_2d(region, r3d, Vector(p))


def paint(op):
    import blf
    import gpu
    from gpu_extras.batch import batch_for_shader
    o = bpy.data.objects.get(op.sheet)
    region, r3d = bpy.context.region, bpy.context.region_data
    if not o or not r3d or bpy.context.area!=op.area:
        return
    flat = gpu.shader.from_builtin('UNIFORM_COLOR')
    gpu.state.blend_set('ALPHA')
    def shape(kind, points, colour):
        flat.bind(); flat.uniform_float('color', colour)
        batch_for_shader(flat, kind, {'pos': points}).draw(flat)
    around = [(np.cos(t), np.sin(t)) for t in np.linspace(0, 2*np.pi, 17)]
    for n, p in op.points.items():
        c = to_screen(region, r3d, on_plane(o, p[0], p[1]))
        if not c:
            continue
        if n in op.model:
            m = to_screen(region, r3d, on_plane(o, *op.model[n]))
            if m:
                shape('LINES', [tuple(c), tuple(m)], LINE)
        ring = [(c.x+5*a, c.y+5*b) for a, b in around]
        if p[2]:
            shape('TRIS', [q for a, b in zip(ring, ring[1:]) for q in (tuple(c), a, b)], SURE)
        else:
            shape('LINE_STRIP', ring, UNSURE)
        blf.size(0, 12)
        blf.color(0, *(SURE if p[2] else UNSURE))
        blf.position(0, c.x+9, c.y-4, 0)
        blf.draw(0, op.words(n))
    gpu.state.blend_set('NONE')


class PAINTDROP_OT_mark_reference(bpy.types.Operator):
    bl_idname = 'paintdrop.mark_reference'
    bl_label = 'Mark the artwork'
    bl_description = 'Click the eyes, nose, lips, chin and ears on the drawing. Backspace takes one back, Enter keeps them'
    bl_options = {'REGISTER', 'UNDO'}
    head: bpy.props.StringProperty(name='Head')
    view: bpy.props.EnumProperty(name='Drawing', items=[('front', 'Front', ''), ('profile', 'Profile', '')])

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type=='VIEW_3D'

    @staticmethod
    def words(n):
        """Clear for somebody who looks at the drawing: the character's left is on the right of a front picture."""
        side = {'_l': ', right in the picture', '_r': ', left in the picture'}.get(n[-2:])
        return (n[:-2] if side else n).replace('_', ' ')+(side or '')

    def invoke(self, context, event):
        o = bpy.data.objects.get(self.head) or context.active_object
        if not o or o.type!='MESH':
            self.report({'WARNING'}, 'Select the head first')
            return {'CANCELLED'}
        self.head, self.area = o.name, context.area
        # Started from the sidebar, the mouse still belongs to the view beside it.
        self.region = next(r for r in self.area.regions if r.type=='WINDOW')
        self.r3d = self.area.spaces.active.region_3d
        entry = known(core26.Stage(), o).get(self.view, {})
        self.sheet = entry.get('reference', '')
        self.points = {n: list(p) for n, p in entry.get('points', {}).items()}
        self.model, self.order, self.drag = {}, [], None
        self.face = Face(core26.Stage(), o)
        self.next = next((n for n in NAMES[self.view] if not self.points.get(n, [0, 0, 0])[2]), None)
        self.fit()
        _draw['handler'] = bpy.types.SpaceView3D.draw_handler_add(paint, (self,), 'WINDOW', 'POST_PIXEL')
        context.window_manager.modal_handler_add(self)
        self.tell(context)
        return {'RUNNING_MODAL'}

    def tell(self, context):
        context.workspace.status_text_set('%s   |   Drag a mark to correct it   |   Backspace: take back   |   Enter: keep   |   Esc: discard'%(
            'Click: '+self.words(self.next) if self.next else 'All marks are set'))
        self.area.tag_redraw()

    def entry(self):
        o = bpy.data.objects[self.sheet]
        old = known(core26.Stage(), core26.mesh(self.head)).get(self.view, {})
        e = dict(old if old.get('image')==o.data.name else {}, reference=o.name, image=o.data.name, size=list(o.data.size), points=self.points)
        if self.view=='profile':
            back = next((self.points[n] for n in ('ear_root', 'lobe', 'jaw') if n in self.points), None)
            if back and 'nose_tip' in self.points:
                e['facing'] = 'left' if self.points['nose_tip'][0]<back[0] else 'right'
            e.setdefault('facing', 'left')
        return e

    def fit(self):
        """Where the model's own landmarks fall in the drawing now: the ends of the red lines."""
        self.model = {}
        if len(self.points)<5 or self.sheet not in bpy.data.objects:
            return
        e = self.entry()
        cam = camera_of(self.face, self.view, e)
        for n in self.points:
            k = self.face.named(n)
            if k:
                q = cam.local(self.face.marks[facing(k, cam)][None])[0]/cam.size
                self.model[n] = (float(q[0]), float(q[1]))

    def under(self, context, event):
        """The nearest visible picture under the mouse: (name, u, v)."""
        from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d
        xy = self.mouse(event)
        start, ray = region_2d_to_origin_3d(self.region, self.r3d, xy), region_2d_to_vector_3d(self.region, self.r3d, xy)
        best = None
        for o in context.view_layer.objects:
            if o.type=='EMPTY' and o.empty_display_type=='IMAGE' and o.data and o.data.size[0] and o.visible_get():
                h = hit(o, start, ray)
                if h and (best is None or h[2]<best[3]):
                    best = o.name, h[0], h[1], h[2]
        return best

    def mouse(self, event):
        return event.mouse_x-self.region.x, event.mouse_y-self.region.y

    def inside(self, event):
        """Over the view itself, not over a sidebar or header that lies on it."""
        over = lambda r: r.x<=event.mouse_x<r.x+r.width and r.y<=event.mouse_y<r.y+r.height
        return over(self.region) and not any(over(r) for r in self.area.regions if r.type!='WINDOW' and r.width>1 and r.height>1)

    def grabbed(self, event):
        o = bpy.data.objects.get(self.sheet)
        x, y = self.mouse(event)
        if o:
            for n, p in self.points.items():
                c = to_screen(self.region, self.r3d, on_plane(o, p[0], p[1]))
                if c and np.hypot(c.x-x, c.y-y)<9:
                    return n

    def place(self, n, at):
        self.order.append((n, self.points.get(n)))
        self.points[n] = [round(at[1], 5), round(at[2], 5), 1]

    def step(self):
        self.next = next((n for n in NAMES[self.view] if not self.points.get(n, [0, 0, 0])[2]), None)

    def modal(self, context, event):
        if event.type=='ESC' or event.type in ('RET', 'NUMPAD_ENTER'):
            if event.value!='PRESS':
                return {'RUNNING_MODAL'}
            return self.end(context, event.type!='ESC')
        if event.type=='BACK_SPACE' and event.value=='PRESS':
            if self.order:
                n, old = self.order.pop()
                if old is None:
                    self.points.pop(n, None)
                    self.next = n
                else:
                    self.points[n] = old
                    self.step()
                self.fit()
            self.tell(context)
            return {'RUNNING_MODAL'}
        if event.type=='LEFTMOUSE' and event.value=='PRESS' and self.inside(event):
            n, at = self.grabbed(event), self.under(context, event)
            if n and at:
                self.drag = n
                self.order.append((n, list(self.points[n])))
            elif at and self.next:
                if at[0]!=self.sheet:
                    if any(p[2] for p in self.points.values()):
                        self.report({'INFO'}, 'These marks belong to %s'%self.sheet)
                        return {'RUNNING_MODAL'}
                    self.sheet, self.points, self.order = at[0], {}, []
                self.place(self.next, at)
                self.drag = self.next
                self.step()
            self.tell(context)
            return {'RUNNING_MODAL'} if at else {'PASS_THROUGH'}
        if event.type=='MOUSEMOVE' and self.drag:
            at = self.under(context, event)
            if at and at[0]==self.sheet:
                self.points[self.drag] = [round(at[1], 5), round(at[2], 5), 1]
            self.area.tag_redraw()
            return {'RUNNING_MODAL'}
        if event.type=='LEFTMOUSE' and event.value=='RELEASE' and self.drag:
            self.drag = None
            self.step()
            self.fit()
            self.tell(context)
            return {'RUNNING_MODAL'}
        return {'PASS_THROUGH'}

    def end(self, context, save):
        self.cancel(context)
        if not save or self.sheet not in bpy.data.objects:
            return {'CANCELLED'}
        head = core26.mesh(self.head)
        views = dict(known(core26.Stage(), head), **{self.view: self.entry()})
        core26.settings(head, {'marks': views})
        self.report({'INFO'}, '%d marks kept'%len(self.points))
        return {'FINISHED'}

    def cancel(self, context):
        if 'handler' in _draw:
            bpy.types.SpaceView3D.draw_handler_remove(_draw.pop('handler'), 'WINDOW')
        context.workspace.status_text_set(None)
        self.area.tag_redraw()


OPS = {'marks': op_marks, 'match': op_match}
READS = set()


def register():
    bpy.utils.register_class(PAINTDROP_OT_mark_reference)


def unregister():
    if 'handler' in _draw:
        bpy.types.SpaceView3D.draw_handler_remove(_draw.pop('handler'), 'WINDOW')
    bpy.utils.unregister_class(PAINTDROP_OT_mark_reference)
