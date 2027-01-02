"""Hair locks: an artist draws the shape, light physics drapes it over the head, a clean mesh comes out.

A lock is a centreline. `guide` is the drawn shape, `x` the shape now. The solver works on the turn of every segment
away from the guide, so lengths are exact and any stiffness is stable. Everything is in metres and world space."""
import hashlib

import numpy as np
from mathutils.bvhtree import BVHTree
from . import tips29

DEFAULTS = dict(length=.22, width=.022, thickness=.006, taper=.75, tip=.15, stiffness=.7, lift=.35, curl=0., curl_size=.02,
                wave=0., twist=0., weight=1., clump=.0, points=24, sides=6, gap=.0015, braid=0., bulb=0., forks=0, split=.59, sweep=.68, rounded=0.)
PRESETS = {
    'bangs': dict(length=.11, width=.024, thickness=.007, taper=.7, tip=.3, stiffness=.8, lift=.45, points=18, bulb=.5),
    'side lock': dict(length=.24, width=.021, thickness=.008, taper=.7, tip=.25, stiffness=.65, lift=.3, wave=.25, bulb=.5),
    'back sheet': dict(length=.34, width=.05, thickness=.009, taper=.45, tip=.15, stiffness=.6, lift=.2, clump=.5, sides=12, bulb=.5),
    'ponytail': dict(length=.38, width=.05, thickness=.034, taper=.7, tip=.35, stiffness=.55, lift=.8, clump=.5, sides=12, points=28),
    'braid': dict(length=.32, width=.03, thickness=.022, taper=.35, tip=.08, stiffness=.5, lift=.3, braid=1., sides=8, points=28),
    'layered mass': dict(length=.19, width=.045, thickness=.006, taper=.52, tip=.31, stiffness=.8,
                         lift=.23, points=18, sides=10, bulb=.55, forks=2, split=.58, sweep=.65),
    'flyaway': dict(length=.13, width=.004, thickness=.002, taper=.8, tip=.5, stiffness=.9, lift=.8, curl=.2, points=14, sides=4),
}
_grids = {}


def cross(a, b):
    return np.stack([a[..., 1]*b[..., 2]-a[..., 2]*b[..., 1], a[..., 2]*b[..., 0]-a[..., 0]*b[..., 2], a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]], -1)


def dot(a, b):
    return np.einsum('...i,...i->...', a, b)


def unit(a, other=(0., 0., 1.)):
    a = np.asarray(a, float)
    n = np.sqrt(dot(a, a))[..., None]
    return np.where(n>1e-12, a/np.maximum(n, 1e-12), other)


def turn(a, b):
    """Smallest rotation from unit vectors a to b, as axis times angle."""
    c = cross(a, b)
    s = np.sqrt(dot(c, c))
    d = dot(a, b)
    flat = (s<1e-9)&(d<0)
    if flat.any():
        c[flat] = unit(cross(a[flat], np.where(np.abs(a[flat][:, :1])<.8, [[1., 0, 0]], [[0, 1., 0]])))
        s = np.where(flat, 1e-12, s)
        return c*np.where(flat, np.pi, np.arctan2(s, d)/np.maximum(s, 1e-12))[:, None]
    return c*(np.arctan2(s, d)/np.maximum(s, 1e-12))[:, None]


def rotate(v, w):
    a = np.sqrt(dot(w, w))[..., None]
    k = w/np.maximum(a, 1e-12)
    c, s = np.cos(a), np.sin(a)
    return v*c+cross(k, v)*s+k*dot(k, v)[..., None]*(1-c)


def chain(root, dirs, seg):
    return np.concatenate([root[None], root+np.cumsum(dirs*seg, 0)])


def smooth(t):
    t = np.clip(t, 0, 1)
    return t*t*(3-2*t)


class Lock:
    def __init__(self, root, normal, guide, x=None, settings=None, pins=None, frozen=False):
        self.root, self.normal = np.array(root, float), unit(np.array(normal, float))
        self.guide = np.array(guide, float)
        self.x = np.array(guide if x is None else x, float)
        self.settings = {**DEFAULTS, **(settings or {})}
        self.pins = {int(k): np.array(v, float) for k, v in (pins or {}).items()}
        self.frozen = bool(frozen)
        self.held = None                       # (index, position) while the artist holds a point
        self.v = np.zeros_like(self.x)
        self._solve = None

    def to_dict(self):
        r = lambda a: np.round(np.asarray(a, float), 5).tolist()
        return dict(root=r(self.root), normal=r(self.normal), guide=r(self.guide), x=r(self.x), settings=dict(self.settings),
                    pins={str(k): r(v) for k, v in self.pins.items()}, frozen=self.frozen)

    @classmethod
    def from_dict(cls, d):
        return cls(d['root'], d['normal'], d['guide'], d.get('x'), d.get('settings'), d.get('pins'), d.get('frozen', False))


class Collider:
    """Everything a lock must stay outside of. The first mesh is the head: it decides where the grid lies."""
    def __init__(self, parts=(), locks=(), cell=.0035, below=.32, around=.07):
        self.grid = None
        meshes = [(np.asarray(v, float).reshape(-1, 3), np.asarray(t, int).reshape(-1, 3)) for v, t in parts]
        meshes = [m for m in meshes if len(m[1])]
        if meshes:
            h = hashlib.blake2b(repr((cell, below, around)).encode(), digest_size=12)
            for v, t in meshes:
                h.update(np.round(v, 5).astype(np.float32).tobytes()); h.update(t.astype(np.int32).tobytes())
            self.digest = h.hexdigest()
            if self.digest not in _grids:
                while len(_grids)>=4:
                    _grids.pop(next(iter(_grids)))
                _grids[self.digest] = self.bake_grid(meshes, cell, below, around)
            self.low, self.cell, self.grid = _grids[self.digest]
            self.flat = self.grid.ravel()
        self.set_frozen(locks)

    @staticmethod
    def bake_grid(meshes, cell, below, around):
        head = meshes[0][0]
        low, high = head.min(0)-around, head.max(0)+around
        low[2] -= below
        verts, tris, at = [], [], 0
        for v, t in meshes:
            inside = ((v>low-.05)&(v<high+.05)).all(1)
            t = t[inside[t].any(1)]
            verts.append(v); tris.append(t+at); at += len(v)
        verts, tris = np.concatenate(verts), np.concatenate(tris)
        tree = BVHTree.FromPolygons(verts.tolist(), tris.tolist())
        rays = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
        def within(q):     # beside an open garment the nearest face alone may say 'inside' wrongly
            hits = [(tree.ray_cast(q, r)[1], r) for r in rays]
            return sum(n is not None and n[0]*r[0]+n[1]*r[1]+n[2]*r[2]>0 for n, r in hits)>=4
        def query(p):
            out = np.empty(len(p), np.float32)
            find = tree.find_nearest
            for i, q in enumerate(p.tolist()):
                c, n, _, d = find(q)
                out[i] = d if (q[0]-c[0])*n[0]+(q[1]-c[1])*n[1]+(q[2]-c[2])*n[2]>=0 or not within(q) else -d
            return out
        k = 4
        big = np.ceil((high-low)/(cell*k)).astype(int)+1
        ax = [low[a]+np.arange(big[a])*cell*k for a in range(3)]
        coarse = query(np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)).reshape(big)
        fine = coarse
        for a in range(3):                      # linear in between, exact again near the surface
            n = (fine.shape[a]-1)*k+1
            t = np.arange(n)/k
            i = np.minimum(t.astype(int), fine.shape[a]-2)
            f = (t-i).reshape([-1 if b==a else 1 for b in range(3)]).astype(np.float32)
            fine = np.take(fine, i, a)*(1-f)+np.take(fine, i+1, a)*f
        near = np.argwhere(np.abs(fine)<.016)
        fine[tuple(near.T)] = query(low+near*cell)
        return low, cell, fine

    def set_frozen(self, locks):
        a, b, r = [], [], []
        for l in locks:
            p = profile(l.settings, np.linspace(0, 1, len(l.x)))[1]*.5
            a.append(l.x[1:-1]); b.append(l.x[2:]); r.append((p[1:-1]+p[2:])*.5)
        self.a = np.concatenate(a) if a else np.zeros((0, 3))
        self.ab = np.concatenate(b)-self.a if b else np.zeros((0, 3))
        self.r = np.concatenate(r) if r else np.zeros(0)
        self.len2 = np.maximum(dot(self.ab, self.ab), 1e-12)
        self.mid = self.a+self.ab*.5
        self.reach = np.sqrt(self.len2)*.5+self.r

    def distance(self, points):
        """Signed distance to the meshes and its direction, negative inside. Far away it is only a large number."""
        p = np.asarray(points, float)
        if self.grid is None:
            return np.full(len(p), 1.), np.tile([0., 0, 1.], (len(p), 1))
        s = self.grid.shape
        q = (p-self.low)/self.cell
        out = ((q<0)|(q>np.array(s)-1.001)).any(1)
        q = np.clip(np.nan_to_num(q), 0, np.array(s)-1.001)
        i = q.astype(int)
        f = q-i
        at = (i[:, 0]*s[1]+i[:, 1])*s[2]+i[:, 2]
        X, Y = s[1]*s[2], s[2]
        c = self.flat[at[:, None]+np.array([0, 1, Y, Y+1, X, X+1, X+Y, X+Y+1])].astype(float)
        fx, fy, fz = f.T
        z = c[:, ::2]*(1-fz[:, None])+c[:, 1::2]*fz[:, None]
        dz = c[:, 1::2]-c[:, ::2]
        y0, y1 = z[:, 0]*(1-fy)+z[:, 1]*fy, z[:, 2]*(1-fy)+z[:, 3]*fy
        d = y0*(1-fx)+y1*fx
        g = np.stack([y1-y0, (z[:, 1]-z[:, 0])*(1-fx)+(z[:, 3]-z[:, 2])*fx,
                      (dz[:, 0]*(1-fy)+dz[:, 1]*fy)*(1-fx)+(dz[:, 2]*(1-fy)+dz[:, 3]*fy)*fx], 1)
        d[out] = np.maximum(d[out], .05)
        return d, unit(g)

    def pairs(self, points, radius, reach=.008):
        """Which frozen locks are near enough to matter this step."""
        if not len(self.a):
            return None
        e = points[:, None]-self.mid[None]
        i, j = np.nonzero(dot(e, e)<(self.reach[None]+(radius+reach)[:, None])**2)
        return (i, j) if len(i) else None

    def off_locks(self, p, radius, pairs, out):
        i, j = pairs
        e = p[i]-self.a[j]
        t = np.clip(dot(e, self.ab[j])/self.len2[j], 0, 1)
        e = e-t[:, None]*self.ab[j]
        away = out[i]
        inward = np.minimum(dot(e, away), 0)      # a lock lies over another one, it is never pressed into the head
        e = e-away*inward[:, None]
        d = np.sqrt(dot(e, e))
        push = self.r[j]+radius[i]-d
        on = push>0
        if on.any():
            i, e, d, push = i[on], e[on], d[on], push[on]
            n = np.where(d[:, None]>1e-6, e/np.maximum(d, 1e-9)[:, None], out[i])
            total, count = np.zeros_like(p), np.zeros(len(p))
            np.add.at(total, i, n*push[:, None]); np.add.at(count, i, 1)
            p = p+total/np.maximum(count, 1)[:, None]
        return p

    def push(self, points, radius=0., locks=True):
        p = np.array(points, float)
        radius = np.broadcast_to(np.asarray(radius, float), (len(p),))
        for _ in range(3):
            d, n = self.distance(p)
            need = np.maximum(radius-d, 0)
            p += n*need[:, None]
            near = self.pairs(p, radius) if locks else None
            if near:
                p = self.off_locks(p, radius, near, n)
            elif need.max()<1e-6:
                break
        return p


def spread(e):
    """A push at one point takes its neighbours along, so a lock bows over an ear instead of breaking there."""
    n = len(e)
    wide = np.zeros((n+6, 3))
    wide[3:-3] = e
    size = np.sqrt(dot(wide, wide))
    fall = np.array([.15, .4, .7, 1, .7, .4, .15])
    at = np.arange(n)[:, None]+np.arange(7)
    best = (size[at]*fall).argmax(1)
    return wide[np.arange(n)+best]*fall[best][:, None]


def clearance(s, n):
    """How far the centreline stays off the skin. It starts at nothing in the root."""
    ramp = smooth(np.linspace(0, 1, n)*max(length_of(s), .01)/.02)
    return (s['gap']+profile(s, np.linspace(0, 1, n))[1]*.5)*ramp


def length_of(s):
    return max(float(s['length']), .002)


def place(collider, point, normal, settings=None, down=(0, 0, -1), direction=None):
    s = {**DEFAULTS, **(settings or {})}
    n = max(int(s['points']), 4)
    seg = length_of(s)/(n-1)
    root, normal, down = np.array(point, float), unit(np.array(normal, float)), unit(np.array(down, float))
    along = np.array(direction, float) if direction is not None else down
    flat = along-normal*(along@normal)
    if np.linalg.norm(flat)<.15:
        flat = normal-down*(normal@down)
        flat = flat if np.linalg.norm(flat)>.05 else np.array([0., -1, 0])
        flat = flat-normal*(flat@normal)
    flat = unit(flat)
    lift = float(np.clip(s['lift'], 0, 1))
    d = unit(normal*np.sin(lift*1.45)+flat*np.cos(lift*1.45))
    keep = clearance(s, n)
    fall = 1-np.exp(-seg/(.012+.05*lift))
    x = [root]
    for i in range(1, n):
        p = x[-1]+d*seg
        for _ in range(3):
            dist, g = collider.distance(p[None])
            if dist[0]<keep[i]:
                p = p+g[0]*(keep[i]-dist[0])
            p = x[-1]+unit(p-x[-1])*seg
        d = unit(p-x[-1])
        x.append(p)
        d = unit(d+down*fall)
    x = np.array(x)
    first = unit(x[1]-x[0])
    for i in range(24):
        x[1:-1] = x[1:-1]*.5+(x[2:]+x[:-2])*.25
        x[1] = x[1]*.5+(root+first*seg)*.5
        dist, g = collider.distance(x)
        x[1:] += spread(g*np.maximum(keep-dist, 0)[:, None])[1:]
        x = chain(root, unit(np.diff(x, axis=0)), seg)
    x = chain(root, unit(np.diff(collider.push(x, keep), axis=0)), seg)
    return Lock(root, normal, x, settings=s)


def _matrices(lock, n, dt, gravity, length):
    """Elastic turn between neighbours, weight below every segment and its inertia, solved in one go. Kept until a setting changes."""
    s = lock.settings
    key = n, dt, gravity, length, s['stiffness'], s['weight'], s.get('bulb', 0)
    if lock._solve and lock._solve[0]==key:
        return lock._solve[1]
    k = float(np.clip(s['stiffness'], 0, 1))
    bend = .004+.6*k*k/(1-k+1e-4)
    t = 1-(np.arange(n)+.5)/n
    load = np.maximum(float(s['weight']), 0)*max(gravity, 0)/9.81*t/n
    mass = t/n*(t*.67+.1)*length/9.81
    D = np.eye(n)-np.eye(n, k=-1)
    D[0] *= 2
    firm = 1+4*fullness(s, np.arange(n)/n)          # the full root holds its lift, the thin end swings
    K = bend*n*(D.T@(firm[:, None]*D))
    left = np.linalg.inv(np.diag(mass+dt*dt*load)+dt*dt*K)
    lock._solve = key, (left, (mass+dt*dt*load)[:, None], (dt*dt*load)[:, None])
    return lock._solve[1]


def step(lock, collider, dt=1/60, wind=(0, 0, 0), gravity=9.81, iterations=12, damping=5.):
    """One moment further. Returns the highest speed in metres per second."""
    if lock.frozen:
        return 0.
    s, old, root = lock.settings, lock.x, lock.root
    n = len(old)
    guide = np.diff(lock.guide, axis=0)
    seg = np.sqrt(dot(guide, guide))[:, None]
    guide = guide/np.maximum(seg, 1e-9)
    length = float(seg.sum())
    if lock.v.shape!=old.shape:
        lock.v = np.zeros_like(old)
    speed = np.sqrt(dot(lock.v, lock.v))[:, None]
    v = lock.v*np.exp(-damping*dt)*np.minimum(1, 4/np.maximum(speed, 1e-9))
    now = unit(np.diff(old+v*dt, axis=0), guide)
    left, right, load = _matrices(lock, n-1, dt, gravity, length)
    pull = np.array([0., 0, -1])+np.asarray(wind, float)*.12
    w = left@(right*turn(guide, now)+load*cross(now, np.broadcast_to(pull, now.shape)))
    x = chain(root, rotate(guide, w), seg)
    keep = clearance(s, n)
    pins = dict(lock.pins)
    if lock.held:
        pins[int(lock.held[0])] = np.asarray(lock.held[1], float)
    pins = sorted((k, p) for k, p in pins.items() if 0<k<n)
    where = np.concatenate([[0], np.cumsum(seg[:, 0])])
    near = collider.pairs(x, keep)
    touch = np.zeros(n, bool)
    for it in range(max(int(iterations), 1)):
        d, out = collider.distance(x)
        need = keep-d
        need[0] = 0
        touch |= need>-2e-4
        moved = bool(need.max()>(1e-6 if it==0 else 2e-5))
        if moved:
            x = x+spread(out*np.maximum(need, 0)[:, None])
            x[0] = root
        if near:
            y = collider.off_locks(x, np.where(where>.03, keep, 0), near, out)
            y[0] = root
            moved = moved or bool(np.abs(y-x).max()>2e-5)
            x = y
        last, shift = 0, np.zeros(3)
        for k, p in pins:
            e = p-x[k]
            f = ((where-where[last])/max(where[k]-where[last], 1e-9)).clip(0, 1)[:, None]
            x = x+(e*f if last==0 else np.where(np.arange(n)[:, None]>last, e*f, 0))
            moved = moved or bool(np.abs(e).max()>1e-5)
            last = k
        x = chain(root, unit(np.diff(x, axis=0), guide), seg)
        if not moved:
            break
    touch[0] = False
    if touch.any():                                # friction on the skin
        go = x-old
        side = go-out*dot(go, out)[:, None]
        size = np.sqrt(dot(side, side))
        grip = np.where(size<3e-5, .9, .25)*touch
        y = x-side*grip[:, None]
        d, out = collider.distance(y)
        y[1:] += (out*np.maximum(keep-d, 0)[:, None])[1:]
        x = chain(root, unit(np.diff(y, axis=0), guide), seg)
    last = 0
    for k, p in pins:                              # what the loop left over at a pin
        if np.abs(p-x[k]).max()>5e-5:
            x = np.concatenate([x[:last], _reach(x[last:], k-last, p)])
        last = k
    if not np.isfinite(x).all():
        x, old = lock.guide.copy(), lock.guide
    lock.v = (x-old)/dt
    lock.x = x
    return float(np.sqrt(dot(lock.v, lock.v)).max())


def settle(lock, collider, seconds=2, **kw):
    """Let it come to rest. Long still moments first, then real ones. Returns the steps it took."""
    if lock.frozen:
        return 0
    quiet, steps = 0, max(int(seconds*60), 2)
    lock.v = np.zeros_like(lock.x)
    for i in range(steps):
        slow = i<steps*.7 and quiet<3
        speed = step(lock, collider, **{**kw, 'dt': .12 if slow else 1/60, 'damping': 14.})
        if slow:
            quiet = quiet+1 if speed<5e-5 else 0
            lock.v[:] = 0
        elif speed<1e-4:
            break
    lock.v[:] = 0
    return i+1


def _reach(x, k, target):
    """Bend a chain so that point k gets to target with the least bending. Lengths stay, the rest beyond k turns with it."""
    dirs = np.diff(x, axis=0)
    seg = np.sqrt(dot(dirs, dirs))[:, None]
    dirs = unit(dirs)
    span = float(seg[:k].sum())
    full = np.linalg.norm(target-x[0])
    if full>span*.998:
        target = x[0]+(target-x[0])*(span*.998/full)
    ease = np.minimum(1, .25+np.arange(k)/3)[:, None]       # the root keeps its direction as long as it can
    for i in range(60):
        e = target-x[k]
        if np.abs(e).max()<1e-5:
            break
        r = x[k]-x[:k]
        J = (ease*r).T@r
        y = np.linalg.solve(np.eye(3)*(np.trace(J)+1e-9*span*span)-J, e)
        w = cross(r, np.broadcast_to(y, r.shape))*ease
        if i==0 and np.linalg.norm(x[k]-x[0])>span*.995:    # a straight lock needs a side to bow to
            side = cross(r[:1], np.array([[1., .3, .2]]))
            w = w+unit(side)*(np.linspace(1, -1, k)*.04)[:, None]
        w *= min(1, .35/max(np.sqrt(dot(w, w)).max(), 1e-9))
        w = np.cumsum(w, 0)
        dirs = unit(rotate(dirs, np.concatenate([w, np.repeat(w[-1:], len(dirs)-k, 0)])))
        x = chain(x[0], dirs, seg)
    return x


def grab(lock, index, target):
    """Pull one point of the lock. Drawn shape and present shape follow, so it stays after letting go."""
    k = int(np.clip(index if index>=0 else len(lock.x)+index, 1, len(lock.x)-1))
    target = np.asarray(target, float)
    lock.guide = _reach(lock.guide, k, lock.guide[k]+target-lock.x[k])
    lock.x = _reach(lock.x, k, target)
    lock.v = np.zeros_like(lock.x)
    if k in lock.pins:
        lock.pins[k] = lock.x[k].copy()


# ---------------------------------------------------------------- mesh

def fullness(s, t):
    """1 where the bulb of the root is fullest, 0 along the rest of the lock."""
    return float(np.clip(s.get('bulb', 0), 0, 1))*(1-smooth((np.asarray(t, float)-.04)/.36))


def profile(s, t):
    """Width and thickness along the lock: a soft root, a full belly, a drawn-out tip. A bulb makes the root the fullest part, so that neighbours close over the scalp."""
    taper, tip = float(np.clip(s['taper'], 0, 1)), float(np.clip(s['tip'], .01, 1))
    body = (.42+.3*np.sqrt(np.clip(t/.07, 0, 1))+.28*smooth(t/.28))*(1-taper*smooth((t-.2)/.95)**1.1)
    end = np.clip((t-(1-tip))/tip, 0, 1)
    if s.get('rounded'):
        # A soft lining hem beneath the visible tapered tips.
        body *= np.sqrt(np.maximum(1.-end**2, .10))
    else:
        body *= np.maximum(1-end**1.7, .03)
    thick = (.55+.45*smooth(t/.2))*(1-.6*taper*smooth((t-.3)/.8))*np.maximum(1-end**2.2, .05)
    if s.get('rounded'):
        thick = np.maximum(thick, .43)
    full = fullness(s, t)
    body, thick = body+(1.3-body)*full, thick+(2.1*(.45+.55*smooth(t/.05))-thick)*full
    return s['width']*body, s['thickness']*thick


def resample(x, count, ease=0.):
    """Even points on a smooth curve through x."""
    n = len(x)
    ext = np.concatenate([[2*x[0]-x[1]], x, [2*x[-1]-x[-2]]])
    t = np.linspace(0, 1, count)*(n-1)
    i = np.minimum(t.astype(int), n-2)
    f = (t-i)[:, None]
    a, b, c, d = ext[i], ext[i+1], ext[i+2], ext[i+3]
    return .5*(2*b+(c-a)*f+(2*a-5*b+4*c-d)*f*f+(3*b-a-3*c+d)*f**3)


def frames(x, normal, collider=None):
    """Tangent, outward side and width side. The flat side faces the head and turns as little as possible."""
    t = unit(np.gradient(x, axis=0))
    n = np.empty_like(x)
    last = normal if abs(normal@t[0])<.95 else np.cross(t[0], [1., 0, 0] if abs(t[0][0])<.8 else [0, 1., 0])
    for i in range(len(x)):
        last = last-t[i]*(last@t[i])
        last = last/max(np.linalg.norm(last), 1e-9)
        n[i] = last
        if i+1<len(x):
            # Parallel transport by reflecting across the tangent bisector.
            # This is the same minimal rotation on the normal plane, with no trig per segment.
            h = t[i]+t[i+1]
            hh = h@h
            if hh>1e-10:
                last = last-h*(2*(last@h)/hh)
            else:
                last = rotate(last, turn(t[i:i+1], t[i+1:i+2])[0])
    if collider is not None and collider.grid is not None:
        d, g = collider.distance(x)
        g = g-t*dot(g, t)[:, None]
        size = np.sqrt(dot(g, g))
        trust = np.clip(1-(d-.01)/.05, 0, 1)*size**2
        a = np.where(dot(g, n)<-.2, 0, trust)[:, None]
        n = unit(n*(1-a)+unit(g, n)*a, n)
        for _ in range(10):
            m = n.copy()
            m[1:-1] = n[1:-1]*.5+(n[2:]+n[:-2])*.25
            m[-1] = n[-1]*.5+n[-2]*.5
            n = unit(m-t*dot(m, t)[:, None], n)
    return t, n, cross(t, n)


def around(c, n, b, width, collider):
    """How far the two edges of a wide lock lean in to follow the head."""
    d = collider.distance(c)[0]
    near = np.clip(1-(d-.012)/.03, 0, 1)
    out = [np.clip(collider.distance(c+b*(k*width*.5)[:, None])[0]-d, 0, .22*width)*near for k in (-1, 1)]
    out = np.array(out).T
    for _ in range(4):
        out[1:-1] = out[1:-1]*.5+(out[2:]+out[:-2])*.25
    return out


def tube(c, t, n, b, width, thick, s, sides, hollow=True, lean=None):
    """One flat-oval skin of quads around the centres c. Both ends are closed with quads."""
    rows, sides = len(c), max(4, int(round(sides/2))*2)
    a = np.pi*(1-2*np.arange(sides)/sides)          # starts at one edge, goes over the outside to the other
    u, v = np.cos(a), np.sin(a)
    u = np.sign(u)*np.abs(u)**.85
    top = v>1e-6
    v = np.where(top, np.abs(v)**.8, -np.abs(v)*(.3 if hollow else 1.))
    along = np.linspace(0, 1, rows)
    k = np.abs(dot(np.gradient(t, axis=0), b))/np.maximum(np.linalg.norm(np.gradient(c, axis=0), axis=1), 1e-9)
    width = np.minimum(width, 1.7/np.maximum(k, 1e-6))
    arch = (1-u*u)*(.22 if hollow else 0)
    ridge = np.zeros(sides)
    if s['clump'] and sides>=8:
        inner = np.flatnonzero(top)
        ridge[inner[1::2] if len(inner)%2 else inner[len(inner)//2-1:len(inner)//2+1]] = -.9*float(s['clump'])
    deep = np.maximum(1, .22*width/np.maximum(thick, 1e-9))
    v = v[None]+arch[None]+ridge[None]*(smooth(along/.15)*(1-.5*along)*deep)[:, None]
    ring = c[:, None]+b[:, None]*(u[None]*width[:, None]*.5)[..., None]+n[:, None]*(v*thick[:, None]*.5)[..., None]
    if lean is not None:
        ring -= n[:, None]*(np.where(u<0, lean[:, :1], lean[:, 1:])*u*u)[..., None]
    i = np.arange(rows-1)[:, None]*sides+np.arange(sides)[None]
    j = np.arange(rows-1)[:, None]*sides+(np.arange(sides)[None]+1)%sides
    faces = np.stack([i, i+sides, j+sides, j], -1).reshape(-1, 4)
    r, q = np.arange(rows-1)[:, None]/(rows-1), np.arange(sides)[None]/sides
    one = np.ones_like(i, float)
    uv = np.stack([np.stack([q*one, r*one], -1), np.stack([q*one, (r+1/(rows-1))*one], -1),
                   np.stack([(q+1/sides)*one, (r+1/(rows-1))*one], -1), np.stack([(q+1/sides)*one, r*one], -1)], 2).reshape(-1, 4, 2)
    caps, cuv = [], []
    for at, flip, h in ((0, False, 0.), ((rows-1)*sides, True, 1.)):
        for m in range(sides//2-1):
            f = [m, m+1, sides-m-2, sides-m-1]
            caps.append([at+z for z in (f[::-1] if flip else f)])
            cuv.append([[z/sides, h] for z in (f[::-1] if flip else f)])
    return ring.reshape(-1, 3), np.concatenate([faces, np.array(caps)])[:, ::-1], np.concatenate([uv, np.array(cuv, float)])[:, ::-1]


def build(lock, collider=None, points=None, sides=None):
    """The mesh of one lock. `uvs` has one pair per face corner, in the order of the faces. `roots` are the vertices of the first ring, `along` is 0 in the root and 1 in the tip."""
    s = lock.settings
    braid = float(s.get('braid', 0))>.5
    rows = max(int(points or s['points']), 4)
    sides = max(int(sides or s['sides']), 4)
    if braid:
        rows = int(rows*1.6)
    x = resample(lock.x, rows)
    along = np.linspace(0, 1, rows)
    length = float(np.linalg.norm(np.diff(x, axis=0), axis=1).sum())
    t, n, b = frames(x, lock.normal, collider)
    width, thick = profile(s, along)
    if s['twist']:
        a = (float(s['twist'])*2*np.pi*smooth(along*1.05))[:, None]
        n, b = n*np.cos(a)+b*np.sin(a), b*np.cos(a)-n*np.sin(a)
    if s['wave']:
        turns = np.clip(length/.11, .75, rows/7)
        x = x+b*(np.sin(along*turns*2*np.pi)*smooth(along/.3)*float(s['wave'])*.012)[:, None]
    if s['curl']:
        curl, size = float(np.clip(s['curl'], 0, 1)), max(float(s['curl_size']), .001)
        turns = min(curl*length/(size*2.2), rows/7)
        a = along*turns*2*np.pi
        x = x+(b*np.sin(a)[:, None]+n*(1-np.cos(a))[:, None])*(size*.5*min(curl*2.5, 1)*smooth(along/.35))[:, None]
    if s['wave'] or s['curl']:
        if collider is not None:
            y = collider.push(x, clearance(s, rows)*.9, False)
            y[0] = x[0]
            x = y
        t = unit(np.gradient(x, axis=0))
        n = unit(n-t*dot(n, t)[:, None], n)
        b = cross(t, n)
    parts = []
    if braid:
        turns = max(length/(s['width']*1.9), 1.)
        for k in range(3):
            a = along*turns*2*np.pi+k*2*np.pi/3
            fade = smooth((1-along)/.12)*.9+.1
            c = x+b*(np.sin(a)*width*.27*fade)[:, None]+n*(np.sin(2*a)*thick*.24*fade)[:, None]
            tt = unit(np.gradient(c, axis=0))
            nn = unit(n-tt*dot(n, tt)[:, None], n)
            parts.append(tube(c, tt, nn, cross(tt, nn), width*.5, thick*.62, s, sides, False))
    else:
        lean = around(x, n, b, width, collider) if collider is not None and collider.grid is not None else None
        if s.get('rounded') and lean is not None:
            # Keep a broad cap planar. A bent rim can fold through the last side quad.
            lean[-1] = 0.
        parts.append(tube(x, t, n, b, width, thick, s, sides, True, lean))
    verts, faces, uvs, roots, at = [], [], [], [], 0
    for k, (v, f, uv) in enumerate(parts):
        count = len(v)//rows
        if collider is not None and collider.grid is not None:
            free = np.repeat(np.arange(rows), count)*length/(rows-1)>.012
            for _ in range(12):
                d, g = collider.distance(v)
                push = g*(np.maximum(.0004-d, 0)*free)[:, None]
                mid, go = collider.distance(v[f].mean(1))
                deep = np.maximum(.0004-mid, 0)*free[f].all(1)
                if not (d*free<-1e-5).any() and deep.max()<5e-4:
                    break
                for c in range(4):
                    more = go*deep[:, None]
                    big = np.linalg.norm(more, axis=1)>np.linalg.norm(push[f[:, c]], axis=1)
                    push[f[big, c]] = more[big]
                v = v+push
        v[:count] -= lock.normal*.003
        if not braid and s.get('forks'):
            v, f, uv = tips29.fork(v, f, uv, rows, s, collider)
        uv = uv*[1/len(parts), 1]+[k/len(parts), 0]
        verts.append(v); faces.append(f+at); uvs.append(uv); roots.append(np.arange(count)+at)
        at += len(v)
    faces = np.concatenate(faces)
    uv = np.concatenate(uvs).reshape(-1, 2)
    v = np.concatenate(verts)
    weights = np.zeros(len(v))
    weights[faces.ravel()] = uv[:, 1]
    return dict(verts=v, faces=faces, uvs=uv, roots=np.concatenate(roots), tris=np.concatenate([faces[:, :3], faces[:, [0, 2, 3]]]),
                along=weights, rows=rows,
                layout=(rows, len(roots[0]), len(parts), int(s['sweep'] < 0) if s.get('forks') else 0,
                        tips29.plan(s, rows, len(roots[0]))))


def bake(locks, collider=None, budget=None):
    """All locks as one mesh, with a bone chain for each. `budget` is the most triangles there may be."""
    locks = list(locks)
    if not locks:
        raise ValueError('There is no lock to bake')
    scale, made = 1., None
    for _ in range(12):
        made = [build(l, collider, max(5, int(round(l.settings['points']*scale))), max(4, int(round(l.settings['sides']*max(scale, .5)**.5/2))*2)) for l in locks]
        tris = sum(len(m['tris']) for m in made)
        if not budget or tris<=budget:
            break
        scale *= min(.93, (budget/tris)**.8)
    wide = np.array([l.settings['width'] for l in locks], float)
    left = np.concatenate([[0], np.cumsum(wide)])/wide.sum()
    verts, faces, uvs, local, who, bone_of, weight, bones, at = [], [], [], [], [], [], [], [], 0
    for i, (l, m) in enumerate(zip(locks, made)):
        verts.append(m['verts']); faces.append(m['faces']+at)
        local.append(m['uvs'])
        uvs.append(m['uvs']*[(left[i+1]-left[i])*.96, .98]+[left[i]+(left[i+1]-left[i])*.02, .01])
        who.append(np.full(len(m['verts']), i))
        length = float(np.linalg.norm(np.diff(l.x, axis=0), axis=1).sum())
        joints = int(np.clip(round(length/.07)+1, 3, 5))
        joint = resample(l.x, joints+1)
        first = len(bones)
        k = float(l.settings['stiffness'])
        for j in range(joints):
            bones.append(dict(lock=i, name='Hair_%02d_%d'%(i+1, j+1), parent=first+j-1 if j else -1, head=np.round(joint[j], 5).tolist(), tail=np.round(joint[j+1], 5).tolist(),
                              stiffness=round(min(1., k*(1-.5*j/joints)*(1+.5*float(fullness(l.settings, j/joints)))), 3), drag=round(.25+.35*k, 3), gravity=round(.3*(1-k)*float(l.settings['weight']), 3),
                              radius=round(float(profile(l.settings, np.array([(j+.5)/joints]))[1][0])*.5, 4)))
        t = m['along']*joints-.5
        a = np.clip(np.floor(t).astype(int), 0, joints-1)
        f = np.clip(t-a, 0, 1)
        z = np.minimum(a+1, joints-1)
        f = np.where(z==a, 0, f)
        bone_of.append(np.stack([a, z], 1)+first); weight.append(np.stack([1-f, f], 1))
        at += len(m['verts'])
    return dict(verts=np.concatenate(verts), faces=np.concatenate(faces), uvs=np.concatenate(uvs), local=np.concatenate(local), lock=np.concatenate(who), bones=bones,
                bone_ids=np.concatenate(bone_of), weights=np.concatenate(weight), tris=tris, over=bool(budget and tris>budget))
