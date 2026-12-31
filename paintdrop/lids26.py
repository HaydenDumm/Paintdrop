"""Portrait Studio: eyelids on real eyeballs, blink that closes, and a read-only check of the eyes.

The inner edge of each lid slides onto the ball along the view from the front, so the drawn outline stays where it is."""
import heapq

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from . import core26

MM = 1000.
REACH = .018        # how far around an opening the lids are looked at


def above(shape, faces, points):
    """Signed distance of points in front of a skin, and its direction there."""
    tree = BVHTree.FromPolygons(shape.tolist(), faces)
    d, n = np.zeros(len(points)), np.zeros((len(points), 3))
    for i, p in enumerate(points):
        q, nn, _, dist = tree.find_nearest(p.tolist())
        n[i] = nn
        d[i] = dist if (p-np.array(q))@n[i]>=0 else -dist
    return d, n


def hidden(shape, faces, points, f, reach=.003):
    """How deep points lie behind a skin seen from the front, 0 when they are free."""
    tree = BVHTree.FromPolygons(shape.tolist(), faces)
    out = np.zeros(len(points))
    for i, p in enumerate(points):
        hit = tree.ray_cast((p+f*reach).tolist(), (-f).tolist(), reach-1e-6)
        out[i] = reach-hit[3] if hit[0] is not None else 0
    return out


def smooth(x):
    x = np.clip(x, 0, 1)
    return x*x*(3-2*x)


def unit(v):
    return v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def r3(x):
    return float('%.3g'%x)


class Ball:
    """An eyeball: its real surface, and the ellipsoid fitted to it for the centre and the radii."""
    def __init__(self, stage, o):
        self.o = o
        if any(m.show_viewport and m.type!='ARMATURE' for m in o.modifiers) and not any(k[0]==o.name for k in stage.new):
            e = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
            m = e.to_mesh()
            m.calc_loop_triangles()
            self.w = np.array([e.matrix_world@v.co for v in m.vertices])
            tri = [tuple(t.vertices) for t in m.loop_triangles]
            e.to_mesh_clear()
        else:
            self.w, tri = stage.world(o), core26.triangles(o).tolist()
        self.tree = BVHTree.FromPolygons(self.w.tolist(), tri)
        mid = (self.w.min(0)+self.w.max(0))/2
        p = (self.w-mid)*MM
        x = np.linalg.lstsq(np.c_[p**2, p], np.ones(len(p)), rcond=None)[0]
        c = -x[3:]/(2*x[:3]) if (x[:3]>1e-9).all() else np.zeros(3)
        size = np.sqrt((1+(x[:3]*c*c).sum())/x[:3]) if (x[:3]>1e-9).all() else np.ptp(p, axis=0)/2
        if np.linalg.norm(c)>.5*size.min():
            c, size = np.zeros(3), np.ptp(p, axis=0)/2
        self.centre, self.size = mid+c/MM, size/MM

    def gap(self, points):
        """Signed distance to the surface (negative is inside) and the outward direction there."""
        d, n = np.empty(len(points)), np.empty((len(points), 3))
        for i, p in enumerate(np.asarray(points, float)):
            q, nn, _, dist = self.tree.find_nearest(p.tolist())
            q, nn = np.array(q), np.array(nn)
            nn = nn if nn@(q-self.centre)>0 else -nn
            d[i], n[i] = (dist if (p-q)@nn>=0 else -dist), nn
        return d, n


def round_mesh(o):
    w = np.array([o.matrix_world@v.co for v in o.data.vertices])
    size = np.ptp(w, axis=0)
    return len(w)>50 and size.max()<1.35*size.min()


def find_eyes(head, names, stage):
    if names:
        return [core26.mesh(n, 'eyeball') for n in ([names] if isinstance(names, str) else names)]
    w = stage.world(head)
    low, high = w.min(0), w.max(0)
    near = []
    for o in bpy.data.objects:
        if o.type=='MESH' and o!=head and o.visible_get() and 50<len(o.data.vertices)<40000:
            b = np.array([o.matrix_world@v.co for v in o.data.vertices[:1]])
            if ((b>low-.1)&(b<high+.1)).all():
                e = stage.world(o)
                m = (e.min(0)+e.max(0))/2
                if ((m>low)&(m<high)).all() and np.ptp(e, axis=0).max()<.45*(high-low).max():
                    near.append(o)
    named = [o for o in near if 'eye' in o.name.lower() and not any(x in o.name.lower() for x in ('brow', 'lash', 'lid', 'shadow', 'liner'))]
    out = named or [o for o in near if round_mesh(o)]
    if not out:
        raise ValueError('No eyeballs found next to %s. Name them with "eyes"'%head.name)
    return out


def axes_of(head, eyes, stage):
    """Rows: the character's left, forward, up. The eyes lie in the front half, so they tell which way the face looks."""
    w = stage.world(head)
    _, a = core26.frame(head, '-Y')
    c = np.mean([(e.min(0)+e.max(0))/2 for e in (stage.world(o) for o in eyes)], 0)
    f = a[1] if (c-(w.min(0)+w.max(0))/2)@a[1]>0 else -a[1]
    return np.array([np.cross(a[2], f)*1., f, a[2]])


def lash_faces(o):
    slots = [i for i, m in enumerate(o.data.materials) if m and 'lash' in m.name.lower()]
    return np.array([p.material_index in slots for p in o.data.polygons], bool)


class Opening:
    """The lids around one ball: ordered inner edge, the skin and lashes that follow it."""
    def __init__(self, lids, ball):
        self.ball, self.lids = ball, lids
        w, ax = lids.w, lids.axes
        self.side = 'left' if (ball.centre-lids.middle)@ax[0]>0 else 'right'
        self.rim = self.border() or self.seen()
        if len(self.rim)<8:
            raise ValueError('No eye opening found in front of '+ball.o.name)
        self.rim = np.array(self.rim)
        p = w[self.rim]@ax.T
        a, b = int(p[:, 0].argmin()), int(p[:, 0].argmax())
        ring = np.roll(np.arange(len(p)), -a)
        cut = int(np.flatnonzero(ring==b)[0])
        one, two = ring[:cut+1], np.r_[ring[cut:], ring[0]][::-1]
        self.upper, self.lower = (one, two) if p[one, 2].mean()>p[two, 2].mean() else (two, one)
        self.reach()

    def border(self):
        """The open border of the skin that lies on the front of the ball."""
        l, best = self.lids, None
        for loop in l.loops:
            d, _ = self.ball.gap(l.w[loop])
            front = ((l.w[loop]-self.ball.centre)@l.axes[1]).mean()
            size = np.ptp(l.w[loop]@l.axes.T, axis=0)[0]
            if np.abs(d).mean()<.004 and front>0 and size>.3*self.ball.size[0] and (best is None or np.abs(d).mean()<best[0]):
                best = np.abs(d).mean(), loop
        return best and best[1]

    def seen(self):
        """No open border: the skin seen from the front that lies nearest around the visible part of the ball."""
        l, f = self.lids, self.lids.axes[1]
        skin = BVHTree.FromPolygons(l.w.tolist(), l.faces.tolist())
        free = lambda p: skin.ray_cast((p+f*.0002).tolist(), f.tolist(), .3)[0] is None
        open_ = np.array([p for p in self.ball.w if (p-self.ball.centre)@f>0 and free(p)])
        if len(open_)<3:
            return []
        c = open_.mean(0)
        near = np.flatnonzero(np.linalg.norm(l.w-c, axis=1)<1.3*self.ball.size.max())
        near = near[~l.lash[near]]
        d, _ = self.ball.gap(l.w[near])
        near = np.array([i for i, g in zip(near, d) if abs(g)<.004 and free(l.w[i])], int)
        if not len(near):
            return []
        q = (l.w[near]-c)@l.axes.T
        turn, far = np.arctan2(q[:, 2], q[:, 0]), np.hypot(q[:, 0], q[:, 2])
        out = []
        for a in np.linspace(-np.pi, np.pi, 49)[:-1]:
            on = np.flatnonzero((turn>=a)&(turn<a+np.pi/24))
            if len(on):
                out.append(int(near[on[far[on].argmin()]]))
        return out

    def reach(self):
        """Distance over the skin from the edge, and the edge point each lid point belongs to."""
        l, w = self.lids, self.lids.w
        dist, own = np.full(len(w), np.inf), np.full(len(w), -1)
        heap = []
        for i, v in enumerate(self.rim):
            dist[v], own[v] = 0, i
            heap.append((0., int(v)))
        while heap:
            d, v = heapq.heappop(heap)
            if d>dist[v]:
                continue
            for n in l.next.get(v, ()):
                e = d+np.linalg.norm(w[n]-w[v])
                if e<dist[n] and e<REACH:
                    dist[n], own[n] = e, own[v]
                    heapq.heappush(heap, (e, n))
        lash = np.flatnonzero(l.lash)
        if len(lash):
            x = np.linalg.norm(w[lash][:, None]-w[self.rim][None], axis=2)
            lash = lash[x.min(1)<.03]
            other = (w[lash]-l.middle)@l.axes[0]*(1 if self.side=='left' else -1)>0
            lash = lash[other]
            own[lash] = np.linalg.norm(w[lash][:, None]-w[self.rim][None], axis=2).argmin(1)
        self.lash = lash
        self.dist, self.own = dist, own
        self.skin = np.flatnonzero(np.isfinite(dist))
        self.step = np.linalg.norm(w[self.rim]-w[np.roll(self.rim, 1)], axis=1)
        self.arc = np.cumsum(self.step)

    def spread(self, move, wide):
        """Carry a movement of the edge into the lid, fading over `wide`."""
        out, ids = np.zeros((len(self.lids.w), 3)), self.skin
        d = np.abs(self.arc[self.own[ids]][:, None]-self.arc[None])
        k = np.exp(-(np.minimum(d, self.step.sum()-d)/(.0004+.35*self.dist[ids])[:, None])**2)
        out[ids] = (1-smooth((self.dist[ids]-.0008)/wide))[:, None]*(k@move/k.sum(1)[:, None])
        out[self.rim] = move
        return out

    def carry(self, field, shape):
        """Lashes ride on the skin below them, each section as one piece, and stay in front of it. Changes `field`."""
        if not len(self.lash):
            return
        w, l = self.lids.w, self.lids
        near = np.flatnonzero(~l.lash&(np.linalg.norm(w-w[self.rim].mean(0), axis=1)<.045))
        far = np.linalg.norm(w[self.lash][:, None]-w[near][None], axis=2)
        root = far.min(1)
        k = np.exp(-(far/(root+.0008)[:, None])**2*1.5)
        ride = k@field[near]/k.sum(1)[:, None]
        across = np.exp(-(np.linalg.norm(w[self.lash][:, None]-w[self.lash][None], axis=2)/.0009)**2)
        field[self.lash] = across@ride/across.sum(1)[:, None]
        # Compare with the place in front of the skin the lashes had, and bring them back there.
        was, _ = above(w, l.skin_faces, w[self.lash])
        for _ in range(3):
            now, n = above(shape+field, l.skin_faces, (shape+field)[self.lash])
            field[self.lash] += np.clip(was-now, 0, .002)[:, None]*n
        # What was seen from the front stays seen: the closing lower lid must not cover a lash.
        f, free = l.axes[1], hidden(w, l.skin_faces, w[self.lash], l.axes[1])==0
        for _ in range(2):
            deep = hidden(shape+field, l.skin_faces, (shape+field)[self.lash], f)*free
            deep = np.where(deep>0, deep+.00012, 0)
            field[self.lash] += np.maximum(deep, across@deep/across.sum(1))[:, None]*f


class Lids:
    def __init__(self, d, stage):
        self.stage, self.head = stage, core26.mesh(d.get('head'), 'head')
        self.eyes = find_eyes(self.head, d.get('eyes'), stage)
        self.axes = axes_of(self.head, self.eyes, stage)
        self.w = stage.world(self.head, {})
        self.middle = (self.w.min(0)+self.w.max(0))/2
        m = self.head.data
        lash, polygons = lash_faces(self.head), [tuple(p.vertices) for p in m.polygons]
        self.lash = np.zeros(len(self.w), bool)
        for p, on in zip(polygons, lash):
            if on:
                self.lash[list(p)] = True
        use, self.next = {}, {}
        for p, on in zip(polygons, lash):
            if not on:
                for a, b in zip(p, p[1:]+p[:1]):
                    use[(min(a, b), max(a, b))] = use.get((min(a, b), max(a, b)), 0)+1
                    self.next.setdefault(a, set()).add(b); self.next.setdefault(b, set()).add(a)
                    self.lash[a] = False
        self.faces = core26.triangles(self.head)
        self.skin_faces = self.faces[~self.lash[self.faces].any(1)].tolist()
        self.loops = self.borders([e for e, n in use.items() if n==1])
        self.next = {k: tuple(v) for k, v in self.next.items()}
        self.openings = [Opening(self, Ball(stage, o)) for o in self.eyes]
        self.blink = next((b for b in stage.blocks(self.head) if b.lower()==str(d.get('blink_key', 'blink')).lower()), None) \
            or next((b for b in stage.blocks(self.head) if 'blink' in b.lower()), None)

    @staticmethod
    def borders(edges):
        links, out = {}, []
        for a, b in edges:
            links.setdefault(a, []).append(b); links.setdefault(b, []).append(a)
        left = set(links)
        while left:
            start = left.pop()
            loop, now = [start], start
            while True:
                now = next((n for n in links[now] if n in left), None)
                if now is None:
                    break
                left.discard(now); loop.append(now)
            if len(loop)>7 and loop[0] in links[loop[-1]]:
                out.append(loop)
        return out

    def world(self, values):
        return self.stage.world(self.head, values)

    def edit(self, move, block=None):
        ids = np.flatnonzero(np.linalg.norm(move, axis=1)>1e-8)
        if len(ids):
            self.stage.edit(self.head, ids, self.stage.to_own(self.head, move)[ids], block)

    def calm(self, o, field):
        """Blur a movement over the lids, less and less towards the edge, whatever the density of the mesh."""
        w = self.w
        near = np.flatnonzero(~self.lash&(np.linalg.norm(w-w[o.rim].mean(0), axis=1)<.048))
        ids = o.skin[o.dist[o.skin]>.0008]
        far = np.linalg.norm(w[ids][:, None]-w[near][None], axis=2)
        k = np.exp(-(far/np.clip(.45*o.dist[ids], .0002, .0024)[:, None])**2)
        out = field.copy()
        out[ids] = k@field[near]/k.sum(1)[:, None]
        return out

    def even(self, field, ids, fixed, rounds, rate=.6):
        """Take the jitter out of a field over the skin; `fixed` points hold."""
        out, ids = field.copy(), np.array([i for i in ids if not fixed[i] and i in self.next], int)
        near = [np.array(self.next[i]) for i in ids]
        for _ in range(rounds):
            mean = np.array([out[n].mean(0) for n in near]) if len(ids) else out[ids]
            out[ids] += rate*(mean-out[ids])
        return out


def on_line(points, line):
    """Nearest points of a polyline."""
    a, b = line[:-1], line[1:]
    s = b-a
    t = np.clip(((points[:, None]-a[None])*s[None]).sum(2)/np.maximum((s*s).sum(1), 1e-18), 0, 1)
    q = a[None]+t[:, :, None]*s[None]
    k = np.linalg.norm(q-points[:, None], axis=2).argmin(1)
    return q[np.arange(len(points)), k]


def along(line, n=65):
    """The same line with n points at even distances."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    return np.stack([np.interp(np.linspace(0, s[-1], n), s, line[:, k]) for k in range(3)], 1)


def onto(ball, points, target, way=None, rounds=5):
    """Slide points to a given distance from the ball: along `way`, or straight out."""
    p = points.copy()
    for _ in range(rounds):
        g, n = ball.gap(p)
        if way is None:
            p += (target-g)[:, None]*n
        else:
            p += ((target-g)/np.maximum(n@way, .35))[:, None]*way
    return p


def closure(o, w):
    """Distance from each upper edge point to the lower edge, corners left out."""
    up, low = w[o.rim[o.upper]], w[o.rim[o.lower]]
    return np.linalg.norm(on_line(up, low)-up, axis=1)[1:-1]


def cover(o, shape, need):
    """How far lid points must come out so that the ball stays behind them."""
    g, n = o.ball.gap(shape[o.skin])
    front = (shape[o.skin]-o.ball.centre)@o.lids.axes[1]>0
    push = np.zeros((len(shape), 3))
    push[o.skin] = np.where(front, np.maximum(need-g, 0), 0)[:, None]*n
    return push


def lids(d, stage):
    amount, gap, wet, limit = (float(d.get(k, v)) for k, v in (('amount', .7), ('gap_mm', .15), ('wet_mm', .5), ('max_mm', 1.5)))
    if not 0<=amount<=1 or not 0<=gap<=2 or not 0<=wet<=3 or limit<=0:
        raise ValueError('amount is 0 to 1, gap_mm 0 to 2, wet_mm 0 to 3, max_mm above 0')
    gap, wet, limit = gap/MM, wet/MM, limit/MM
    l = Lids(d, stage)
    f = l.axes[1]
    report = {}
    held = np.zeros(len(l.w), bool)
    for o in l.openings:
        held[o.rim] = True
    for o in l.openings:
        rim, row = l.w[o.rim], {}
        before, _ = o.ball.gap(rim)
        want = np.where(before<.00003, gap, before+amount*(gap-before))
        move = onto(o.ball, rim, want, f if d.get('protect', 'front')=='front' else None)-rim
        move *= np.minimum(1, limit/np.maximum(np.linalg.norm(move, axis=1), 1e-9))[:, None]
        out = o.spread(move, .005)
        if d.get('smooth_crease', True) and amount:
            out += crease(l, o, held)*amount
        thick = gap+wet*smooth(o.dist[o.skin]/max(2*wet, 1e-6))
        if amount:
            now, _ = o.ball.gap(l.w[o.skin])
            need = np.where(now<.00005, thick, np.minimum(thick, now))
            need[o.dist[o.skin]==0] = -1
            for _ in range(3):
                out += cover(o, l.w+out, need)
        o.carry(out, l.w)
        l.edit(out)
        after, _ = o.ball.gap((l.w+out)[o.rim])
        flat = (out[o.rim]-(out[o.rim]@f)[:, None]*f)
        row['gap_mm'] = [r3(before.min()*MM), r3(before.max()*MM), r3(after.min()*MM), r3(after.max()*MM)]
        short = int((np.abs(after-want)>.0001).sum())
        if short:
            row['held_by_max'] = short
        row['outline_mm'] = r3(np.linalg.norm(flat, axis=1).max()*MM)
        report[o.side] = row
    if d.get('blink', True) and amount:
        if l.blink:
            for o in l.openings:
                report[o.side].update(close(l, o, gap, wet, held, d.get('smooth_crease', True)))
        else:
            report['blink'] = 'no blink expression'
    others = [b for b in stage.blocks(l.head) if b!=l.blink]
    bad = pokes(l, others)
    report['poke_mm'] = bad or 'none'
    report['gap_is'] = 'min,max before, min,max after'
    return report


def crease(l, o, held):
    """Only the zigzag in the fold line of the upper lid: small steps, no change of the fold itself."""
    w, up = l.w, l.axes[2]
    line = w[o.rim[o.upper]]
    ids = o.skin[(o.dist[o.skin]>.002)&(o.dist[o.skin]<REACH*.9)]
    ids = ids[np.isin(o.own[ids], o.upper)&(((w[ids]-on_line(w[ids], line))@up)>0)]
    out = np.zeros_like(w)
    if len(ids)<12:
        return out
    c = o.ball.centre
    lap = np.array([(w[list(l.next[i])]-w[i]).mean(0) for i in ids])
    size = np.array([np.linalg.norm(w[list(l.next[i])]-w[i], axis=1).mean() for i in ids])
    fold = (lap*unit(w[ids]-c)).sum(1)/np.maximum(size, 1e-9)
    on = ids[fold>.08]
    fixed = np.ones(len(w), bool)
    fixed[on] = False
    fixed |= held
    soft = l.even(w, on, fixed, 2, .5)
    soft = l.even(soft, on, fixed, 2, -.53)
    out[on] = soft[on]-w[on]
    return out*np.minimum(1, .0003/np.maximum(np.linalg.norm(out, axis=1), 1e-9))[:, None]


def close(l, o, gap, wet, held, soften):
    """Make the blink meet on one line in front of the ball, and keep the way there outside of it."""
    a, b = l.world({}), l.world({l.blink: 1.})
    first = closure(o, b).max()
    ru, rl = o.rim[o.upper], o.rim[o.lower]
    up, low = along(b[ru]), along(b[rl])
    mu, ml = np.linalg.norm(b[ru]-a[ru], axis=1).max(), np.linalg.norm(b[rl]-a[rl], axis=1).max()
    if mu+ml<.0005:
        return dict(blink='the blink does not move this lid')
    line = (up*ml+low*mu)/(mu+ml)
    for _ in range(3):
        line[1:-1] = line[1:-1]*.5+(line[:-2]+line[2:])*.25
    rim = b[o.rim]
    spot = on_line(rim, line)
    at = np.linalg.norm(spot[:, None]-line[None], axis=2).argmin(1)
    lift = np.full(len(rim), gap)
    for _ in range(4):
        # A straight way between two points of a ball cuts through it. Landing a little higher keeps the middle outside.
        end = onto(o.ball, spot, lift)
        low_ = np.min([o.ball.gap(a[o.rim]+(end-a[o.rim])*v)[0] for v in (.35, .5, .65)], 0)
        lift += np.maximum(.00004-low_, 0)*1.8
    # Both edges land at the same height, else one lid stands in front of the other.
    lift = np.array([(lift*(np.abs(at-i)<4)).max() for i in at])
    end = onto(o.ball, spot, lift)
    fix = o.spread(end-rim, .007)
    delta = b-a
    new = delta+fix
    if soften:
        new = l.calm(o, l.calm(o, new))
    for _ in range(6):
        thick = gap+wet*smooth(o.dist[o.skin]/max(2*wet, 1e-6))
        thick[o.dist[o.skin]==0] = -1
        new += cover(o, a+new, np.minimum(thick, np.maximum(o.ball.gap(a[o.skin])[0], .0001)))
        half = cover(o, a+new*.5, np.where(o.dist[o.skin]==0, .00001, .00005))
        new += 2*half
    # Bring both edges together once more: covering the ball may have parted them.
    for _ in range(3):
        c = a+new
        add = (on_line(c[ru], c[rl])-c[ru])/2, (on_line(c[rl], c[ru])-c[rl])/2
        new[ru] += add[0]
        new[rl] += add[1]
    o.carry(new, a)
    l.edit(new-delta, l.blink)
    c = a+new
    mid = min(o.ball.gap((a+new*v)[o.skin])[0].min() for v in (.25, .5, .75))
    return dict(closure_mm=[r3(first*MM), r3(closure(o, c).max()*MM)], lift_mm=r3((lift.max()-gap)*MM), half_gap_mm=r3(mid*MM))


def pokes(l, names, values=(.5, 1.)):
    """The deepest place of a ball in front of a lid, per expression and strength. Only what is above 0.02 mm."""
    out = {}
    for n in names:
        for v in values:
            w = l.world({n: v})
            worst = 0.
            for o in l.openings:
                g, _ = o.ball.gap(w[o.skin])
                worst = max(worst, -g[(w[o.skin]-o.ball.centre)@l.axes[1]>0].min())
            if worst>.00002:
                out['%s %g'%(n, v)] = r3(worst*MM)
    return out


# ---------------------------------------------------------------- check

def paint(o, stage, ball, f):
    """Points on the front of the ball with their colour, and a slot mark when iris or pupil are own materials."""
    tri = core26.triangles(o)
    m = o.data
    w = stage.world(o)
    slot = np.array([m.polygons[t.polygon_index].material_index for t in m.loop_triangles])
    names = [(x.name.lower() if x else '') for x in m.materials]
    c = w[tri].mean(1)
    front = ((c-ball.centre)@f)>.45*np.linalg.norm(c-ball.centre, axis=1)
    g = np.array([(i, j, 6-i-j) for i in range(7) for j in range(7-i)])/6.
    p = np.einsum('kc,tcx->tkx', g, w[tri[front]]).reshape(-1, 3)
    marks = {k: [i for i, n in enumerate(names) if k in n] for k in ('iris', 'pupil')}
    if marks['iris'] or marks['pupil']:
        s = np.repeat(slot[front], len(g))
        return p, None, np.isin(s, marks['iris']+marks['pupil']), np.isin(s, marks['pupil'])
    image = next((n.image for x in m.materials if x and x.node_tree for n in x.node_tree.nodes if n.type=='TEX_IMAGE' and n.image and n.image.size[0]), None)
    if not image or not m.uv_layers.active:
        return p, None, None, None
    px = np.empty(image.size[0]*image.size[1]*image.channels, np.float32)
    image.pixels.foreach_get(px)
    px = px.reshape(image.size[1], image.size[0], -1)[:, :, :3]
    uv = core26.read(m.uv_layers.active.data, 'uv', 2)
    loops = np.array([t.loops for t in m.loop_triangles])[front]
    q = np.einsum('kc,tcx->tkx', g, uv[loops]).reshape(-1, 2)%1.
    return p, px[(q[:, 1]*(image.size[1]-1)).astype(int), (q[:, 0]*(image.size[0]-1)).astype(int)], None, None


def painted(p, light, ball, axes):
    """Iris and pupil from the picture on the ball: the outermost clear step from dark to light around the darkest place."""
    view, size = np.stack([axes[0], axes[2]], 1), ball.size.max()
    flat = (p-ball.centre)@view
    tree = KDTree(len(p))
    for i, q in enumerate(flat):
        tree.insert((q[0], q[1], 0), i)
    tree.balance()
    n, half = 128, size*.85
    line = np.linspace(-half, half, n)
    pick = np.array([[tree.find((x, y, 0))[1] for x in line] for y in line])
    turn = np.linspace(0, 2*np.pi, 73)[:-1]
    way = np.stack([np.cos(turn), np.sin(turn)], 1)
    r = np.arange(2, 80)*size*.01

    def look(c):
        q = np.clip(np.rint((c+way[:, None]*r[None, :, None]+half)/(2*half)*(n-1)).astype(int), 0, n-1)
        ids = pick[q[..., 1], q[..., 0]]
        on, step = light[ids], np.zeros((len(way), len(r)))
        step[:, 2:-2] = on[:, 4:]-on[:, :-4]
        step[:, r<size*.15] = 0
        return ids, on, step
    # The iris is the circle that most directions agree on: dark inside, lighter outside.
    c, best = np.zeros(2), (-1., 0)
    for reach, grid in ((.32, 17), (.04, 9)):
        start = c
        for x in np.linspace(-reach, reach, grid)*size:
            for y in np.linspace(-reach, reach, grid)*size:
                fit = np.clip(look(start+[x, y])[2], 0, .15).mean(0)
                if fit.max()>best[0]:
                    best, c = (fit.max(), int(fit.argmax())), start+[x, y]
    if best[0]<.03:
        return None
    ids, on, step = look(c)
    far = np.full(len(way), r[best[1]])
    rim = p[ids[:, best[1]]]
    mid = rim.mean(0)
    big = np.linalg.norm(rim-mid, axis=1).mean()
    inside = on[:, r<np.median(far)*.9]
    lit = inside>max(.06, .3*np.percentile(inside, 90))
    first = np.array([r[x.argmax()] if x.any() else np.nan for x in lit])
    return mid, 2*big, 2*float(np.nanpercentile(first, 35)) if np.isfinite(first).any() else 0.


def iris(o, stage, ball, axes):
    """Iris centre and the diameters of iris and pupil. None when nothing marks them."""
    f = axes[1]
    p, colour, inside, dark = paint(o, stage, ball, f)
    if inside is None:
        return None if colour is None else painted(p, colour.mean(1), ball, axes)
    if not inside.any():
        return None
    c = p[dark].mean(0) if dark.any() else p[inside].mean(0)

    def ring(mask, c):
        """Radius of the disk around c that holds the most marked and the fewest other points."""
        d = unit(c-ball.centre)
        r = np.linalg.norm((p-c)-((p-c)@d)[:, None]*d, axis=1)
        order = np.argsort(r)
        score = np.cumsum(np.where(mask[order], 1, -1))
        best = 0
        for i in range(0, len(score), max(1, len(score)//400)):
            if score[i]>score[best]:
                best = i
            elif score[i]<.8*score[best] and score[best]>20:
                break
        return (r[order[best]] if score[best]>5 else 0.), r
    for _ in range(4):
        size, r = ring(inside, c)
        near = inside&(r<size*1.1)
        if not size or not near.any():
            return None
        c = p[near].mean(0)
    core = dark&(r<size*.75)
    hole = ring(core, p[core].mean(0))[0] if core.any() else 0.
    return c, 2*size, 2*hole


def eyes_check(d, stage):
    l = Lids(d, stage)
    ax = l.axes
    height = np.ptp(l.w@ax[2])
    px = 1024/height
    out, yaws = {}, {}
    shut = l.world({l.blink: 1.}) if l.blink else None
    for o in l.openings:
        row = {}
        p = l.w[o.rim]@ax.T
        x = np.linspace(p[:, 0].min(), p[:, 0].max(), 42)[2:-2]
        def level(k):
            q = p[k][np.argsort(p[k][:, 0])]
            return np.interp(x, q[:, 0], q[:, 2])
        tall = (level(o.upper)-level(o.lower)).max()
        row['opening_mm'] = r3(tall*MM)
        found = iris(o.ball.o, stage, o.ball, ax)
        if found:
            c, big, hole = found
            g = ax@unit(c-o.ball.centre)
            yaws[o.side] = float(np.degrees(np.arctan2(g[0], g[1])))
            row.update(yaw=round(yaws[o.side], 1), pitch=round(float(np.degrees(np.arcsin(g[2]))), 1), iris_mm=r3(big*MM), pupil_mm=r3(hole*MM), iris_of_opening=r3(big/tall))
        else:
            row['iris'] = 'not found'
        rim_gap = o.ball.gap(l.w[o.rim])[0]
        row['rim_gap_mm'] = [r3(rim_gap.min()*MM), r3(rim_gap.max()*MM)]
        if shut is not None:
            row['blink_gap_mm'] = r3(closure(o, shut).max()*MM)
        if len(o.lash):
            row['lash_px'] = [r3(v) for v in lash_line(o, px)]
            row['stray'] = stray(l, o, shut)
        out[o.side] = row
    if len(yaws)==2:
        out['vergence'] = round(yaws['right']-yaws['left'], 1)
        a, b = out['left'], out['right']
        out['differs'] = {k: r3(a[k]-b[k]) for k in ('opening_mm', 'iris_mm', 'pupil_mm', 'pitch')}
    out['poke_mm'] = pokes(l, l.stage.blocks(l.head)) or 'none'
    out['lash_views'] = 'front, 35, 90 degrees'
    return out


def lash_line(o, px):
    """Largest distance from the upper edge to the lashes in three views, in pixels of a head 1024 px tall."""
    l, a = o.lids, o.lids.axes
    w, out = l.w, []
    out_side = 1 if o.side=='left' else -1
    rim = w[o.rim[o.upper[1:-1]]]
    for deg in (0, 35, 90):
        t = np.radians(deg)*out_side
        x = a[0]*np.cos(t)-a[1]*np.sin(t)
        view = np.stack([x, a[2]], 1)
        dist = np.linalg.norm((rim@view)[:, None]-(w[o.lash]@view)[None], axis=2).min(1)
        out.append(dist.max()*px)
    return out


def stray(l, o, shut):
    """Lash points behind the front of the ball, on far too long an edge, or torn from their neighbours by the blink."""
    links = {}
    m, on = l.head.data, set(o.lash.tolist())
    for e in m.edges:
        a, b = e.vertices
        if a in on and b in on:
            links.setdefault(a, []).append(b); links.setdefault(b, []).append(a)
    if not links:
        return 0
    long_ = {i: min(np.linalg.norm(l.w[n]-l.w[i]) for n in v) for i, v in links.items()}
    usual = np.median(list(long_.values()))
    bad = {i for i, v in long_.items() if v>5*usual}
    g, n = o.ball.gap(l.w[o.lash])
    bad |= set(o.lash[(g<0)&((l.w[o.lash]-o.ball.centre)@l.axes[1]>0)].tolist())
    if shut is not None:
        move = shut-l.w
        bad |= {i for i, v in links.items() if np.linalg.norm(move[v].mean(0)-move[i])>.002}
    return len(bad)


OPS = {'lids': lids, 'eyes_check': eyes_check}
READS = {'eyes_check'}
