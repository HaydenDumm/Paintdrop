"""Portrait Studio: ears and the jaw line.

The ear is found by what stands out from the side of the head. A chart lies on it: u from the cheek to the back, v from the lobe
to the top, n outwards. The relief (rim, branching ridge, bowl, tragus, lobe) is drawn on the chart and only its outer face moves."""
import math

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import core26

STEP = .0015
PARTS = ('rim', 'ridge', 'bowl', 'tragus', 'lobe')
# Curves on the unit disc of an ear: x from the cheek (-1) to the back (1), y from the lobe (-1) to the top (1).
RIDGE = [(-.02, -.47), (.26, -.42), (.45, -.18), (.47, .08), (.38, .30)]
UPPER = [(.38, .30), (.33, .48), (.20, .70)]
LOWER = [(.38, .30), (.12, .40), (-.22, .45)]
CRUS = [(-.12, .02), (-.42, .10), (-.70, .28)]
BOWL = [(-.50, -.30), (-.15, -.36), (.16, -.30), (.31, -.10), (.31, .10), (.20, .24), (-.20, .33), (-.48, .28), (-.52, 0.)]


def ramp(x, a, b):
    t = np.clip((x-a)/(b-a), 0, 1)
    return t*t*(3-2*t)


def edges(o):
    e = np.empty(len(o.data.edges)*2, np.int32)
    o.data.edges.foreach_get('vertices', e)
    return e.reshape(-1, 2)


def mean(e, a, n):
    """Average of the neighbours of every point."""
    out, c = np.zeros((n, a.shape[1])), np.bincount(e.ravel(), minlength=n)
    for k in range(a.shape[1]):
        out[:, k] = np.bincount(e[:, 0], a[e[:, 1], k], n)+np.bincount(e[:, 1], a[e[:, 0], k], n)
    return out/np.maximum(c, 1)[:, None]


def normals(p, tri):
    f = np.cross(p[tri[:, 1]]-p[tri[:, 0]], p[tri[:, 2]]-p[tri[:, 0]])
    out = np.zeros_like(p)
    for k in range(3):
        np.add.at(out, tri[:, k], f)
    return out/np.maximum(np.linalg.norm(out, axis=1), 1e-12)[:, None]


def spread(a, r, f):
    """Largest or smallest value in a round window of r cells."""
    out = a.copy()
    for i in range(-r, r+1):
        w = int(math.sqrt(r*r-i*i))
        for j in (range(-w, w+1) if abs(i)==r else (-w, w) if w else (0,)):
            out = f(out, shift(a, i, j))
    if r>2:
        for q in (r//3, 2*r//3):
            for i in range(-q, q+1):
                w = int(math.sqrt(q*q-i*i))
                for j in (-w, w):
                    out = f(out, shift(a, i, j))
    return out


def shift(a, i, j):
    p = np.pad(a, ((abs(i), abs(i)), (abs(j), abs(j))), 'edge')
    return p[abs(i)+i:abs(i)+i+a.shape[0], abs(j)+j:abs(j)+j+a.shape[1]]


def sample(g, ys, zs, y, z):
    i, j = np.clip((y-ys[0])/STEP, 0, len(ys)-1.001), np.clip((z-zs[0])/STEP, 0, len(zs)-1.001)
    a, b = i.astype(int), j.astype(int)
    f, h = i-a, j-b
    return g[a, b]*(1-f)*(1-h)+g[a+1, b]*f*(1-h)+g[a, b+1]*(1-f)*h+g[a+1, b+1]*f*h


def largest(mask, weight, ok):
    """The connected patch with the largest sum of `weight` among those whose middle is ok."""
    left, best, got = mask.copy(), 0., None
    while left.any():
        i, j = np.argwhere(left)[0]
        left[i, j] = False
        patch, todo = [], [(i, j)]
        while todo:
            i, j = todo.pop()
            patch.append((i, j))
            for a, b in ((i+1, j), (i-1, j), (i, j+1), (i, j-1)):
                if 0<=a<mask.shape[0] and 0<=b<mask.shape[1] and left[a, b]:
                    left[a, b] = False
                    todo.append((a, b))
        patch = np.array(patch)
        s = weight[patch[:, 0], patch[:, 1]].sum()
        if s>best and ok(patch.mean(0)):
            best, got = s, patch
    out = np.zeros_like(mask)
    if got is not None:
        out[got[:, 0], got[:, 1]] = True
    return out


def side_map(p, tree, s, ys, zs):
    """How far the head reaches out, seen straight from one side."""
    g = np.full((len(ys), len(zs)), 0.)
    down = Vector((-s, 0, 0))
    for i, y in enumerate(ys):
        for j, z in enumerate(zs):
            h = tree.ray_cast(Vector((s*.5, y, z)), down)[0]
            if h is not None:
                g[i, j] = max(h.x*s, 0.)
    return g


def find(stage, head):
    """Charts of both ears: {'l': chart, 'r': chart}. l is the character's left. A chart has ids and weight of all ear points,
    outer (ids of its outer face), origin and axes (rows u, v, n) in world space, and the outline as a radius per angle."""
    o = core26.mesh(head, 'head')
    org, ax = core26.frame(o)
    p = (stage.world(o)-org)@ax.T
    tri, e = core26.triangles(o), edges(o)
    nor = normals(p, tri)
    tree = BVHTree.FromPolygons(p.tolist(), tri.tolist())
    lo, hi = p.min(0), p.max(0)
    ys, zs = np.arange(lo[1], hi[1]+STEP, STEP), np.arange(lo[2], hi[2]+STEP, STEP)
    size = hi-lo
    out = {}
    for name, s in (('l', 1), ('r', -1)):
        g = side_map(p, tree, s, ys, zs)
        r = max(4, int(round(.085*size[1]/STEP)))
        rough = g-spread(spread(g, r, np.minimum), r, np.maximum)
        def ok(m):
            y, z = m[0]/len(ys), m[1]/len(zs)
            return .3<y<.8 and .08<z<.8
        core = largest(rough>.0035, rough, ok)
        if core.sum()*STEP**2<1e-4:
            continue
        # The head below the ear: closed over the patch like a skin.
        hole = spread(core.astype(float), 4, np.maximum)>.5
        base = g.copy()
        base[hole] = base[~hole&(spread(hole.astype(float), 3, np.maximum)>.5)].mean()
        for _ in range(500):
            m = (shift(base, 1, 0)+shift(base, -1, 0)+shift(base, 0, 1)+shift(base, 0, -1))/4
            base[hole] = m[hole]
        ear = largest((g-base>.0012)&hole, g-base, ok)
        at = np.argwhere(ear)
        q = np.c_[s*g[ear], ys[at[:, 0]], zs[at[:, 1]]]
        mid = q.mean(0)
        n = np.linalg.svd(q-mid, full_matrices=False)[2][2]
        n = n*np.sign(n[0]*s)
        flat = (q-mid)-np.outer((q-mid)@n, n)
        v = np.linalg.svd(flat, full_matrices=False)[2][0]
        v = v*np.sign(v[2])
        u = np.cross(v, n)
        u = u*(1 if u[1]<0 else -1)       # the face is at +Y, so the back of the ear is at -Y
        axes = np.array([u, v, n])
        c = (q-mid)@axes.T
        mid = mid+((c.max(0)+c.min(0))/2*[1, 1, 0])@axes
        c = (q-mid)@axes.T
        ang = np.arctan2(c[:, 1], c[:, 0])
        bins = np.linspace(-np.pi, np.pi, 72, endpoint=False)
        rad = np.array([np.hypot(*c[np.abs((ang-b+np.pi)%(2*np.pi)-np.pi)<.12, :2].T).max(initial=0) for b in bins])
        f = np.fft.rfft(np.where(rad>0, rad, rad[rad>0].mean()))
        f[7:] = 0
        chart = dict(side=name, sign=s, origin=org+mid@ax, axes=axes@ax, radius=np.fft.irfft(f, 72)+STEP/2)
        over = p[:, 0]*s-sample(base, ys, zs, p[:, 1], p[:, 2])
        rho, d, _, w = place(chart, (p-mid)@axes.T)
        near = (rho<1.6)&(p[:, 0]*s>.25*hi[0])
        full = near&(over>.0012)&(rho<1.12)
        # The outer face is what one sees looking straight at the ear, down to the bottom of the bowl.
        front = np.zeros(len(p), bool)
        look = Vector((-n).tolist())
        for i in np.flatnonzero(near&(rho<1.02)&(nor@n>.12)&(full|(rho<.85))):
            h = tree.ray_cast(Vector((p[i]+n*.05).tolist()), look)[0]
            front[i] = h is not None and (Vector(p[i].tolist())-h).length<.0004
        # Pockets in it, such as under the tragus, belong to it. The back of the ear does not.
        rest = np.flatnonzero(near&~front)
        lab = islands(e, rest, len(p))
        high = (p-mid)@n
        for k in np.unique(lab[rest]):
            i = np.flatnonzero(lab==k)
            if rho[i].max()<.88 and high[i].min()>-.012:
                front[i] = True
        lab = islands(e, np.flatnonzero(front), len(p))
        front = lab==np.bincount(lab[front]).argmax()
        weight = np.where(over>-.004, np.maximum(full*1., ramp(-d, .006, 0)*(over>-.002)), 0)
        weight[front] = 1
        weight[~near] = 0
        chart['ids'] = np.flatnonzero(weight>.02)
        chart['weight'] = weight[chart['ids']]
        chart['outer'] = np.flatnonzero(front)
        ee = e[front[e].all(1)]
        chart['edge_mm'] = float(np.median(np.linalg.norm(p[ee[:, 0]]-p[ee[:, 1]], axis=1))*1000) if len(ee) else 99.
        chart['size_mm'] = [float(np.ptp(c[:, 1])*1000), float(np.ptp(c[:, 0])*1000)]
        out[name] = chart
    return out


def islands(e, ids, n):
    """Label of the connected group for each of the points `ids`, -1 elsewhere."""
    lab = np.full(n, -1)
    lab[ids] = ids
    e = e[(lab[e]>=0).all(1)]
    while len(e):
        old, m = lab.copy(), lab[e].min(1)
        np.minimum.at(lab, e[:, 0], m); np.minimum.at(lab, e[:, 1], m)
        if (lab==old).all():
            break
    return lab


def place(chart, c):
    """Chart coordinates -> share of the radius, distance to the outline (positive inside), angle, radius."""
    r, a = np.hypot(c[:, 0], c[:, 1]), np.arctan2(c[:, 1], c[:, 0])
    t = (a+np.pi)/(2*np.pi)*72
    i = np.floor(t).astype(int)
    w = chart['radius'][i%72]*(1-(t-i))+chart['radius'][(i+1)%72]*(t-i)
    return r/w, w-r, a, w


def on_chart(chart, pts):
    """Disc points -> metres on the chart."""
    pts = np.asarray(pts, float)
    a = np.arctan2(pts[:, 1], pts[:, 0])
    w = place(chart, np.c_[np.cos(a), np.sin(a)])[3]
    return pts/np.maximum(np.hypot(pts[:, 0], pts[:, 1]), 1e-9)[:, None]*(np.hypot(pts[:, 0], pts[:, 1])*w)[:, None]


def curve(c, pts):
    """Distance to a rounded line and the place 0..1 along it."""
    for _ in range(3):
        m = (pts[1:]+pts[:-1])/2
        pts = np.vstack([pts[:1], np.stack([(pts[:-1]+m)/2, (m+pts[1:])/2], 1).reshape(-1, 2), pts[-1:]])
    a, b = pts[:-1], pts[1:]-pts[:-1]
    l = np.linalg.norm(b, axis=1)
    t = np.clip(((c[:, None]-a)*b).sum(2)/np.maximum(l*l, 1e-12), 0, 1)
    d = np.linalg.norm(c[:, None]-a-t[:, :, None]*b, axis=2)
    k = d.argmin(1)
    i = np.arange(len(c))
    return d[i, k], (np.r_[0, np.cumsum(l)][k]+t[i, k]*l[k])/l.sum()


def inside(c, poly):
    """Signed distance to a closed line, positive inside."""
    d, _ = curve(c, np.vstack([poly, poly[:1]]))
    a, b = poly, np.roll(poly, -1, 0)
    x, y = c[:, :1], c[:, 1:]
    hit = ((a[:, 1]>y)!=(b[:, 1]>y))&(x<(b[:, 0]-a[:, 0])*(y-a[:, 1])/np.where(b[:, 1]==a[:, 1], 1e-12, b[:, 1]-a[:, 1])+a[:, 0])
    return np.where(hit.sum(1)%2==1, d, -d)


def relief(chart, c, part):
    """The drawn ear in metres over a plain shell, at chart coordinates c. Sizes grow with the ear; 60 mm is a grown-up's."""
    k = max(chart['size_mm'][0]/60, .5)
    k = max(k, chart['edge_mm']*1.1/1.5)       # what is narrower than the triangles would turn into noise
    rho, d, a, w = place(chart, c)
    mm = .001*k
    bell = lambda x, s: np.exp(-(x/(s*mm))**2/2)
    line = lambda pts: curve(c, on_chart(chart, pts))
    spot = lambda x, y, s: bell(np.linalg.norm(c-on_chart(chart, [(x, y)]), axis=1), s)
    deg = np.degrees(a)
    # The rim runs from the front above the bowl over the top and fades towards the lobe.
    run = ramp(deg, -62, -20)*(1-ramp(deg, 150, 172))
    h = part['rim']*1.5*bell(d-1.7*mm, 1.35)*run
    crus, t = line(CRUS)
    h = np.maximum(h, part['rim']*1.3*bell(crus, 1.5)*(.35+.65*t)) if part['rim'] else h
    h -= part['rim']*1.7*bell(d-5.0*mm, 1.35)*ramp(deg, -40, -5)*(1-ramp(deg, 95, 130))
    main, t = line(RIDGE)
    up, _ = line(UPPER)
    low, _ = line(LOWER)
    r = np.maximum(1.7*bell(main, 1.9)*(.6+.4*t), np.maximum(1.5*bell(up, 1.6), 1.7*bell(low, 1.4)))
    h += part['ridge']*(r-1.7*spot(.0, .58, 2.0))
    deep = ramp(inside(c, on_chart(chart, BOWL)), -1.2*mm, 3.6*mm)
    h -= part['bowl']*(5.6*deep*(1-.45*bell(crus, 1.6)*part['rim'])+1.4*spot(-.34, -.12, 2.2))
    h += part['tragus']*(3.4*np.maximum(spot(-.58, -.10, 2.2), .85*spot(-.60, -.24, 1.9))+1.5*spot(-.04, -.47, 2.0)-1.2*spot(-.36, -.44, 1.6))
    h += part['lobe']*.6*spot(-.12, -.76, 4.5)
    return h*mm


def profile(p, tri, s, zs):
    """How far the surface itself reaches out at some heights, as seen from the front."""
    e = np.unique(np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1), axis=0)
    a, b = p[e[:, 0]], p[e[:, 1]]
    out = []
    for z in zs:
        on = (a[:, 2]>z)!=(b[:, 2]>z)
        k, l = a[on], b[on]
        out.append(((k[:, 0]+(z-k[:, 2])/(l[:, 2]-k[:, 2])*(l[:, 0]-k[:, 0]))*s).max(initial=-1))
    return np.array(out)


def guard(p, q, tri, s, limit):
    """Hold the front silhouette: points on it give back what would shift it by more than `limit`. Returns points and the shift left over."""
    pick = np.abs(q-p).max(1)>1e-9
    if not pick.any():
        return q, 0.
    t = tri[pick[tri].any(1)]
    low, high = p[pick, 2].min()-.002, p[pick, 2].max()+.002
    zs = np.arange(low, high, .0008)
    old = profile(p, t, s, zs)
    share = np.ones(len(p))
    for _ in range(24):
        new = p+(q-p)*share[:, None]
        off = np.abs(profile(new, t, s, zs)-old)
        bad = np.flatnonzero(off>limit*.85)
        if not len(bad):
            break
        for i in bad:
            for x in (p, new):
                on = pick&(np.abs(x[:, 2]-zs[i])<.0022)&(x[:, 0]*s>old[i]-.0022)
                share[on] = np.minimum(share[on], np.maximum(share[on]*.72, 0))
    return p+(q-p)*share[:, None], float(np.abs(profile(p+(q-p)*share[:, None], t, s, zs)-old).max()*1000)


def crossings(p, tri, use):
    """Pairs of triangles near `use` that cut each other without sharing a point."""
    f = tri[use[tri].any(1)]
    t = BVHTree.FromPolygons(p.tolist(), f.tolist())
    return sum(1 for a, b in t.overlap(t) if a<b and not set(f[a])&set(f[b]))


def options(d, default):
    amount = float(d.get('amount', default))
    if not 0<=amount<=1:
        raise ValueError('amount goes from 0 to 1')
    return amount, d.get('protect', 'front')=='front'


def shape_ear(chart, p, tri, e, amount, part, attach, most, org, ax):
    """New head coordinates with one ear drawn. p and the result are in head axes."""
    A = chart['axes']@ax.T
    mid = ax@(chart['origin']-org)
    n = len(p)
    c = (p-mid)@A.T
    rho, dist, ang, _ = place(chart, c)
    face = np.zeros(n, bool)
    face[chart['outer']] = True
    nor = normals(p, tri)@A[2]
    new = c.copy()
    # Even spacing on the face first: creases and folds have no place in the drawing.
    e1 = e[face[e].any(1)]
    count = np.bincount(e1.ravel(), minlength=n)
    border = np.zeros(n, bool)
    m = face[e1[:, 0]]!=face[e1[:, 1]]
    border[e1[m].ravel()] = True
    free = np.flatnonzero(face&~border&(count>0))
    room = .003*ramp(dist[free], .0008, .005)
    for _ in range(40):
        new[free, :2] += .5*(mean(e1, new[:, :2], n)[free]-new[free, :2])
        off = new[free, :2]-c[free, :2]
        l = np.linalg.norm(off, axis=1)
        new[free, :2] = c[free, :2]+off*np.minimum(1, room/np.maximum(l, 1e-9))[:, None]
    f = np.flatnonzero(face)
    q = new[f, :2]
    # A plain shell through the present rim carries the drawing.
    ring = face&(rho>.72)&(rho<.97)&(nor>.35)
    X = lambda a: np.c_[np.ones(len(a)), a*100, (a*100)**2, a[:, :1]*a[:, 1:]*1e4]
    drawn = relief(chart, c[ring, :2], dict.fromkeys(PARTS, 1.))
    k = np.linalg.lstsq(X(c[ring, :2]), c[ring, 2]-drawn, rcond=None)[0]
    goal = X(q)@k+relief(chart, q, part)*(.4+amount)
    soft = ramp(dist[f], .0002, .0026)*ramp(np.maximum(nor[f], (rho[f]<.8)*1.), .1, .5)
    mix = min(1., 1.5*amount)
    want = c[f, 2]+(goal-c[f, 2])*soft*mix
    new[f, :2] = c[f, :2]+(q-c[f, :2])*mix
    # Room: the back of the ear keeps 1.2 mm behind the face. What does not fit is spread, so no dent stays where it stops.
    tree = BVHTree.FromPolygons(c.tolist(), tri.tolist())
    back = np.full(len(f), -1.)
    hand = np.linalg.det(A)       # a mirrored chart turns the triangles over
    for k, i in enumerate(f):
        h = tree.ray_cast(Vector((new[i, 0], new[i, 1], max(c[i, 2], want[k])-.0003)), Vector((0, 0, -1)), .02)
        if h[0] is not None and h[1].z*hand<0:
            back[k] = h[0].z
    fits = np.clip(np.maximum(want, back+.0012), c[f, 2]-most, c[f, 2]+most)
    err = np.zeros((n, 1))
    err[f, 0] = fits-want
    e3 = e[face[e].all(1)]
    for _ in range(6):
        err[f] += .7*(np.where(np.abs(m := mean(e3, err, n)[f])>np.abs(err[f]), m, err[f]*.3+m*.7)-err[f])
    new[f, 2] = want+err[f, 0]
    calm = np.flatnonzero(face&~border&(dist>.003))
    for _ in range(3):
        new[calm] += .35*(mean(e3, new, n)[calm]-new[calm])
    if attach:
        # Cheek and jaw run into the front of the ear and the lobe without a step.
        way = np.degrees(ang)%360
        side = ramp(way, 118, 145)*(1-ramp(way, 222, 262))
        band = side*ramp(dist, -.006, -.001)*(1-ramp(dist, .001, .0045))*(np.abs(c[:, 2])<.02)*(nor>-.6)
        ids = np.flatnonzero(band>.01)
        near = np.zeros(n, bool)
        near[ids] = True
        e2 = e[near[e].any(1)]
        flat = new.copy()
        for _ in range(int(40*mix)):
            flat[ids] += (.6*band[ids])[:, None]*(mean(e2, flat, n)[ids]-flat[ids])
        # Large steps are taken only part of the way, and evenly.
        go = flat-new
        go *= (.0016/(.0016+np.linalg.norm(go, axis=1)))[:, None]
        for _ in range(6):
            go[ids] += .5*(mean(e2, go, n)[ids]-go[ids])
        new += go
    # What may not move that far is evened out with its surroundings, so the limit leaves no pinch.
    pit = calm[inside(new[calm, :2], on_chart(chart, BOWL))>-.0005]
    for _ in range(14):
        off = new-c
        new = c+off*np.minimum(1, most/np.maximum(np.linalg.norm(off, axis=1), 1e-9))[:, None]
        if np.linalg.norm(off, axis=1).max()<=most*1.001:
            break
        new[pit] += .45*(mean(e3, new, n)[pit]-new[pit])
    off = new-c
    new = c+off*np.minimum(1, most/np.maximum(np.linalg.norm(off, axis=1), 1e-9))[:, None]
    moved = np.abs(new-c).max(1)>1e-9
    q = p.copy()
    q[moved] = mid+new[moved]@A
    return q


def thickness(c, p, tri, org, ax):
    """Metres of ear behind each point of the face, 9 where it is grown onto the head."""
    A, mid = c['axes']@ax.T, ax@(c['origin']-org)
    x = (p-mid)@A.T
    f = c['outer']
    rho, dist, _, _ = place(c, x[f])
    f = f[(dist>.0025)&((normals(p, tri)@A[2])[f]>.4)]
    tree = BVHTree.FromPolygons(x.tolist(), tri.tolist())
    out = np.full(len(f), 9.)
    hand = np.linalg.det(A)
    for k, i in enumerate(f):
        h = tree.ray_cast(Vector((x[i]-[0, 0, .0003]).tolist()), Vector((0, 0, -1)), .015)
        if h[0] is not None and h[1].z*hand<0:
            out[k] = x[i, 2]-h[0].z
    return f, out


def fatten(c, p, q, tri, e, org, ax):
    """Lift the face where the ear became thinner than 1.2 mm, or than it was."""
    n = (c['axes']@ax.T)[2]
    f0, t0 = thickness(c, p, tri, org, ax)
    old = np.full(len(p), 9.)
    old[f0] = t0
    face = np.zeros(len(p), bool)
    face[c['outer']] = True
    for _ in range(4):
        f, t = thickness(c, q, tri, org, ax)
        need = np.zeros((len(p), 1))
        need[f, 0] = np.maximum(np.minimum(old[f], .0012)+.0001-t, 0)
        if need.max()<.00012:
            break
        for _ in range(2):
            need = np.maximum(need, .75*mean(e, need, len(p)))*face[:, None]
        q = q+need*n
    f, t = thickness(c, q, tri, org, ax)
    return q, [round(float(min(x.min(), .009))*1000, 2) for x in (t0, t)], [int((x<.0012).sum()) for x in (t0, t)]


def anchor(tree, pts):
    """Where a piece of jewellery touches the ear: its own point, triangle and spot."""
    best = None
    for i, x in enumerate(pts):
        h, _, f, d = tree.find_nearest(x.tolist(), .02)
        if h is not None and (best is None or d<best[0]):
            best = d, i, f, np.array(h)
    return best


def carry(stage, names, head, before, after, tri, charts):
    """Move each earring rigidly with the spot of the lobe it hangs on."""
    out = {}
    was, now = (BVHTree.FromPolygons(x.tolist(), tri.tolist()) for x in (before, after))
    for name in names:
        o = core26.mesh(name, 'earring')
        w = stage.world(o)
        delta = np.zeros_like(w)
        e = edges(o)
        for k, ch in charts.items():
            other = [x for x in charts.values() if x is not ch]
            far = np.linalg.norm(w-ch['origin'], axis=1)
            mine = far<(np.linalg.norm(w-other[0]['origin'], axis=1) if other else .09)
            if not mine.any():
                continue
            ids = np.flatnonzero(mine)
            hit = anchor(was, w[ids])
            if hit is None:
                out[name+' '+k] = 'does not reach the ear'
                continue
            d, i, f, spot = hit
            # The spot keeps its place in its triangle.
            t = tri[f]
            bary = np.linalg.lstsq(np.vstack([before[t].T, np.ones(3)]), np.r_[spot, 1], rcond=None)[0]
            goal = bary@after[t]
            R = np.eye(3)
            long = np.ptp(w[ids], axis=0).max()>.012
            if not long:
                # A stud turns with the skin around it. A hanging piece keeps hanging straight.
                r = np.flatnonzero(np.linalg.norm(before-spot, axis=1)<.005)
                U, _, V = np.linalg.svd((before[r]-before[r].mean(0)).T@(after[r]-after[r].mean(0)))
                R = V.T@np.diag([1, 1, np.sign(np.linalg.det(V.T@U.T))])@U.T
            delta[ids] = (w[ids]-spot)@R.T+goal-w[ids]
            new = w[ids]+delta[ids]
            free = np.linalg.norm(w[ids]-spot, axis=1)>.008
            g0, g1 = core26.gaps(w[ids], was)*1000, core26.gaps(new, now)*1000
            row = dict(moved_mm=float(np.linalg.norm(goal-spot)*1000), gap_mm=[float(d*1000), float(np.linalg.norm(new[i]-np.array(now.find_nearest(new[i].tolist())[0]))*1000)])
            if (~free).any():
                row['pierces_mm'] = [float(max(0, -g[~free].min())) for g in (g0, g1)]
            if free.any():
                row['clearance_mm'] = [float(g[free].min()) for g in (g0, g1)]
            out[k] = {a: [round(y, 2) for y in x] if isinstance(x, list) else round(x, 2) for a, x in row.items()}
        ids = np.flatnonzero(np.abs(delta).max(1)>1e-9)
        if len(ids):
            stage.edit(o, ids, stage.to_own(o, delta)[ids])
    return out


def ear(d, stage):
    """Draw attached ears with a rolled rim, branching ridge, bowl, tragus and lobe."""
    o = core26.mesh(d.get('head'), 'head')
    amount, protect = options(d, .6)
    side = d.get('side', 'both')
    if side not in ('both', 'l', 'r'):
        raise ValueError('side is both, l or r')
    given = d.get('strength') or {}
    if set(given)-set(PARTS):
        raise ValueError('strength knows '+', '.join(PARTS))
    part = {k: float(given.get(k, 1.)) for k in PARTS}
    most = float(d.get('max_mm', 4))/1000
    charts = {k: c for k, c in find(stage, o).items() if side in ('both', k)}
    if not charts:
        raise ValueError('No ear stands out from the side of '+o.name)
    org, ax = core26.frame(o)
    world = stage.world(o)
    p = (world-org)@ax.T
    tri, e = core26.triangles(o), edges(o)
    q, out = p, {}
    for k, c in charts.items():
        s = c['sign']
        new = shape_ear(c, q, tri, e, amount, part, d.get('attach', True), most, org, ax)
        new, back, few = fatten(c, q, new, tri, e, org, ax)
        front = guard(q, new, tri, s, .0005 if protect else 1.)
        new = front[0]
        use = np.zeros(len(p), bool)
        use[c['ids']] = True
        use |= np.abs(new-q).max(1)>1e-9
        n0, n1 = crossings(q, tri, use), crossings(new, tri, use)
        if n1>n0:
            new, n1 = settle(q, new, tri, e, use, n0)
        row = dict(size_mm=[round(x, 1) for x in c['size_mm']], edge_mm=round(c['edge_mm'], 2), points=int(use.sum()), back_mm=back, thin_points=few,
                   moved_mm=round(float(np.linalg.norm(new-q, axis=1).max()*1000), 2), front_mm=round(front[1], 2), crossings=[n0, n1])
        if c['edge_mm']>2.2:
            row['note'] = 'The mesh is too coarse here for a groove'
        out[k] = row
        q = new
    after = org+q@ax
    ids = np.flatnonzero(np.abs(q-p).max(1)>1e-9)
    stage.edit(o, ids, stage.to_own(o, after-world)[ids])
    names = d.get('earrings') or []
    if names:
        out['earrings'] = carry(stage, [names] if isinstance(names, str) else names, o, world, stage.world(o), tri, charts)
    return out


def settle(p, q, tri, e, use, allowed):
    """Take back and even out the few places where triangles would cut each other."""
    n = len(p)
    for _ in range(8):
        f = tri[use[tri].any(1)]
        t = BVHTree.FromPolygons(q.tolist(), f.tolist())
        bad = np.zeros(n)
        pairs = [(a, b) for a, b in t.overlap(t) if a<b and not set(f[a])&set(f[b])]
        if len(pairs)<=allowed:
            break
        bad[f[np.unique(pairs)].ravel()] = 1
        for _ in range(3):
            bad = np.maximum(bad, .8*mean(e, bad[:, None], n)[:, 0])
        bad = np.minimum(bad*1.3, 1)[:, None]
        move = q-p
        q = p+move*(1-bad)+bad*(.55*move+.3*(mean(e, move, n)-move))
    return q, crossings(q, tri, use)


def edge_line(p, tree, s, lobe):
    """The edge of the jaw on one side, from beside the chin to the jaw angle and up to the ear.
    In every slice across the jaw it is the point where the cheek turns under, before the neck begins."""
    chin = p[(np.abs(p[:, 0])<.006)&(p[:, 2]<lobe[2]), 1].max()
    line, last = [], None
    side = Vector((-s, 0, 0))
    for y in np.arange(chin-.012, lobe[1]-.004, -.002):
        zs = np.arange(lobe[2]+.004, p[:, 2].min(), -.0004)
        x = np.full(len(zs), np.nan)
        for i, z in enumerate(zs):
            h = tree.ray_cast(Vector((s*.5, y, z)), side)[0]
            if h is not None and h.x*s>0:
                x[i] = h.x*s
        f = np.where(np.isnan(x), -1, .55*x-.83*(zs-lobe[2]))
        k = 0
        for i in range(len(f)):
            if f[i]>f[k]:
                k = i
            elif f[k]-f[i]>.0018:
                break
        else:
            k = -1
        if k<0 or f[k]<0 and x[k]!=x[k] or x[k]<.3*abs(lobe[0]):
            if line:
                break
            continue
        q = np.array([s*x[k], y, zs[k]])
        if last is not None and abs(q[2]-last[2])>.007:
            if len(line)>7:
                break
            line = []
        line.append(q)
        last = q
    if len(line)<8:
        return None
    line = np.array(line)
    # From the jaw angle the last piece climbs along the skin to the root of the ear.
    top = lobe+[0, .006, .004]
    way = np.linspace(0, 1, 7)[1:, None]
    climb = line[-1]*(1-way)+top*way
    for i, c in enumerate(climb):
        h = tree.ray_cast(Vector((s*.5, c[1], c[2])), side)[0]
        if h is not None:
            climb[i] = h
    return np.vstack([line, climb])


def smooth(a, times):
    """Even out small waves. The second half step gives back what the first takes off a corner."""
    a = a.copy()
    for _ in range(times):
        for k in (.6, -.63):
            a[1:-1] += k*((a[2:]+a[:-2])/2-a[1:-1])
    return a


def bend(line, at):
    """Turn at the jaw angle in degrees, seen from the side, and how uneven the line is in mm."""
    q = line[:, 1:]
    a, b = q[at]-q[max(at-7, 0)], q[-1]-q[at]
    e = (line-smooth(line, 8))[len(line)//6:at-1]
    return math.degrees(math.acos(np.clip(a@b/np.linalg.norm(a)/np.linalg.norm(b), -1, 1))), float(np.sqrt((e**2).sum(1).mean())*1000)


def jaw(d, stage):
    """One continuous jaw line from the rounded chin over the jaw angle up to the ear."""
    o = core26.mesh(d.get('head'), 'head')
    amount, protect = options(d, .5)
    most = float(d.get('max_mm', 2.5))/1000
    charts = find(stage, o)
    if not charts:
        raise ValueError('No ear found, so the end of the jaw line is unknown')
    org, ax = core26.frame(o)
    world = stage.world(o)
    p = (world-org)@ax.T
    tri, e = core26.triangles(o), edges(o)
    nor = normals(p, tri)
    tree = BVHTree.FromPolygons(p.tolist(), tri.tolist())
    q, out = p.copy(), {}
    for k, c in charts.items():
        s = c['sign']
        A, mid = c['axes']@ax.T, ax@(c['origin']-org)
        lobe = mid+on_chart(c, [(-.35, -.9)])[0]@A[:2]
        line = edge_line(p, tree, s, lobe)
        if line is None:
            out[k] = 'No jaw edge stands out from the neck here'
            continue
        turn0, rough0 = bend(line, len(line)-7)
        new, now = q.copy(), line
        for again in range(3):
            at, run = len(now)-7, np.linspace(0, 1, len(now))
            hold = ramp(run, 0, .15)*(1-ramp(run, .82, 1))
            # Even the line out. The first time its edge also gains a little, most at the jaw angle.
            gain = amount*(.0008+.0010*np.exp(-((np.arange(len(now))-at)/6.)**2))*(again==0)
            go = ((smooth(now, 10)-now)*min(1, amount*1.8)+np.array([.45*s, -.1, -.88])*gain[:, None])*hold[:, None]
            near = np.flatnonzero((new[:, 0]*s>-.002)&(nor[:, 0]*s>-.75))
            a, b = now[:-1], np.diff(now, axis=0)
            t = np.clip(((new[near, None]-a)*b).sum(2)/np.maximum((b*b).sum(1), 1e-12), 0, 1)
            dist = np.linalg.norm(new[near, None]-a-t[:, :, None]*b, axis=2)
            i = dist.argmin(1)
            j = np.arange(len(near))
            t = t[j, i][:, None]
            w = np.exp(-(dist[j, i]/.0065)**2)*(dist[j, i]<.018)
            w[np.isin(near, c['ids'][c['weight']>.5])] = 0
            new[near] += (go[i]*(1-t)+go[i+1]*t)*w[:, None]
            off = new-q
            new = q+off*np.minimum(1, most/np.maximum(np.linalg.norm(off, axis=1), 1e-9))[:, None]
            now = edge_line(new, BVHTree.FromPolygons(new.tolist(), tri.tolist()), s, lobe)
            if now is None:
                break
        new, front = guard(q, new, tri, s, .0004 if protect else 1.)
        use = np.abs(new-q).max(1)>1e-7
        n0, n1 = crossings(q, tri, use), crossings(new, tri, use)
        if n1>n0:
            new, n1 = settle(q, new, tri, e, use, n0)
        after = edge_line(new, BVHTree.FromPolygons(new.tolist(), tri.tolist()), s, lobe)
        turn1, rough1 = bend(after, len(after)-7) if after is not None else (0., 0.)
        out[k] = dict(length_mm=round(float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum()*1000), 1), angle_deg=[round(turn0, 1), round(turn1, 1)], uneven_mm=[round(rough0, 3), round(rough1, 3)], points=int(use.sum()),
                      moved_mm=round(float(np.linalg.norm(new-q, axis=1).max()*1000), 2), front_mm=round(front, 2), crossings=[n0, n1])
        q = new
    ids = np.flatnonzero(np.abs(q-p).max(1)>1e-9)
    if len(ids):
        stage.edit(o, ids, stage.to_own(o, (q-p)@ax)[ids])
    return out


OPS = {'ear': ear, 'jaw': jaw}
READS = set()
