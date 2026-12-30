"""Hair on the scalp. hair_fit seats existing locks, hair_root grows new ones.

Works in world space on separate lock islands of any topology. A lock moves as
a chain of rigid sections along its centreline, so its edges stay smooth.
"""
import heapq
import math
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

FIT = ('fringe', 'roots', 'clear')


def ramp(a, b, x):
    t = np.clip((np.asarray(x, float)-a)/(b-a), 0, 1)
    return t*t*(3-2*t)


def unit(v):
    return v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def smooth(a, n=1):
    a = np.array(a, float)
    for _ in range(n):
        a[1:-1] = .25*a[:-2]+.5*a[1:-1]+.25*a[2:]
    return a


def mesh(name, what='mesh'):
    o = bpy.data.objects.get(name) if isinstance(name, str) else None
    if not o or o.type != 'MESH':
        raise ValueError('Name the '+what)
    return o


def names(value):
    return [] if not value else [value] if isinstance(value, str) else list(value)


def world(o):
    v = np.empty(len(o.data.vertices)*3)
    o.data.vertices.foreach_get('co', v)
    m = np.array(o.matrix_world)
    return v.reshape(-1, 3)@m[:3, :3].T+m[:3, 3]


def faces(o):
    return [tuple(p.vertices) for p in o.data.polygons]


def write(o, delta):
    """Add one world delta to the mesh and to every shape key."""
    d = delta@np.linalg.inv(np.array(o.matrix_world)[:3, :3]).T
    keys = o.data.shape_keys
    for data in [o.data.vertices]+([k.data for k in keys.key_blocks] if keys else []):
        a = np.empty(len(data)*3)
        data.foreach_get('co', a)
        data.foreach_set('co', a+d.ravel())
    o.data.update()


class Head:
    """Skin of the head without its ears, and sizes that scale with it."""
    def __init__(self, design):
        self.o = o = mesh(design.get('head'), 'head mesh')
        way = design.get('forward') or bpy.context.scene.get('pd21_forward') or '-Y'
        if way not in ('+Y', '-Y'):
            raise ValueError('Use +Y or -Y for the face direction')
        self.f = 1. if way == '+Y' else -1.
        v, F = world(o), faces(o)
        top = v[:, 2].max()
        wide = np.ptp(v[:, 0])
        up = v[v[:, 2] > top-.6*wide]
        self.x = (up[:, 0].min()+up[:, 0].max())/2
        self.y = (up[:, 1].min()+up[:, 1].max())/2
        fw = (v[:, 1]-self.y)*self.f
        # Chin: the lowest place on the middle line that still stands forward.
        mid = np.abs(v[:, 0]-self.x) < .12*wide
        nose = fw[mid].max()
        chin = v[mid & (fw > .6*nose), 2].min()
        self.top, self.chin = top, chin
        self.h = h = top-chin
        self.s = h/.24
        self.v, self.F = v, F
        c = np.array([v[list(p)].mean(0) for p in F])
        n = np.array([np.cross(v[p[1]]-v[p[0]], v[p[2]]-v[p[0]]) for p in F])
        if (n*(c-v.mean(0))).sum() < 0:
            F = self.F = [p[::-1] for p in F]
        u, w, q = self.local(c)
        ear = (np.abs(u) > .30*h) & (w > -.27*h) & (w < .08*h) & (q > .08) & (q < .64)
        V, faces_ = [self.earless(v, sorted({i for p, e in zip(F, ear) if e for i in p}), F)], list(F)
        self.earfaces = [p for p, e in zip(F, ear) if e]
        n = len(v)
        for name in names(design.get('eyes')):
            e = mesh(name, 'eye meshes')
            V.append(world(e))
            faces_ += [tuple(i+n for i in p) for p in faces(e)]
            n += len(V[-1])
        self.tree = BVHTree.FromPolygons(np.vstack(V).tolist(), faces_)
        self.full = BVHTree.FromPolygons(v.tolist(), F)

    def earless(self, v, ids, F):
        """Skin with a taut membrane where the ears grow out."""
        out = v.copy()
        if not ids:
            return out
        edges = np.array([(p[i-1], p[i]) for p in F for i in range(len(p))])
        edges = np.vstack([edges, edges[:, ::-1]])
        hold = np.ones(len(v), bool)
        hold[ids] = False
        for turn in range(2):
            use = edges[~hold[edges[:, 0]]]
            free = np.nonzero(~hold)[0]
            if not len(free) or len(free) > 4000:
                break
            place = np.full(len(v), -1)
            place[free] = np.arange(len(free))
            a, b = place[use[:, 0]], place[use[:, 1]]
            A, B = np.eye(len(free))*1e-6, v[free]*1e-6
            np.add.at(A, (a, a), 1.)
            np.add.at(A, (a[b >= 0], b[b >= 0]), -1.)
            np.add.at(B, a[b < 0], out[use[b < 0, 1]])
            out[free] = np.linalg.solve(A, B)
            if turn == 0:
                # Plain skull keeps its place, only the ear itself is bridged.
                plain = np.linalg.norm(out-v, axis=1) < .02*self.h
                hold |= plain
                out[plain] = v[plain]
        return out

    def local(self, p):
        """Side, forward and height (0 chin, 1 crown)."""
        return p[..., 0]-self.x, (p[..., 1]-self.y)*self.f, (p[..., 2]-self.chin)/self.h

    def near(self, p):
        """Nearest skin, outward direction and signed distance."""
        p = np.asarray(p, float)
        G, N, d = np.empty_like(p), np.empty_like(p), np.empty(len(p))
        find = self.tree.find_nearest
        for i, q in enumerate(p.tolist()):
            G[i], N[i], _, d[i] = find(q)
        w = p-G
        sign = np.where((w*N).sum(1) >= 0, 1., -1.)
        close = d < .0008*self.s
        return G, np.where(close[:, None], N, w*(sign/np.maximum(d, 1e-9))[:, None]), d*sign

    def front(self, g):
        """1 on forehead and temples, 0 on crown, sides and back."""
        u, w, q = self.local(g)
        a = ramp(0, .22*self.h, w)*ramp(.13, .28, q)
        b = .55*ramp(-.14*self.h, .01*self.h, w)*ramp(.25*self.h, .31*self.h, np.abs(u))*ramp(.13, .33, q)
        return np.maximum(a, b)

    def face(self, g):
        u, w, q = self.local(g)
        return (w > .1*self.h) & (q < .8) & (q > -.02)


def islands(o, v):
    """Lock label per vertex. Vertices split at the same place stay together."""
    n = len(v)
    e = np.empty(len(o.data.edges)*2, int)
    o.data.edges.foreach_get('vertices', e)
    e = e.reshape(-1, 2)
    _, same = np.unique(np.round(v, 6), axis=0, return_inverse=True)
    first = np.full(same.max()+1, n)
    np.minimum.at(first, same.ravel(), np.arange(n))
    par = first[same.ravel()].tolist()

    def root(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for a, b in e.tolist():
        a, b = root(a), root(b)
        if a != b:
            par[a] = b
    return np.array([root(i) for i in range(n)]), e, first[same.ravel()]


def distance(near, start):
    d = dict.fromkeys(start, 0.)
    heap = [(0., i) for i in start]
    while heap:
        x, a = heapq.heappop(heap)
        if x > d[a]:
            continue
        for b, l in near[a]:
            y = x+l
            if y < d.get(b, 1e9):
                d[b] = y
                heapq.heappush(heap, (y, b))
    return d


class Lock:
    """One island with a centreline c, root first, and a place t per vertex."""
    def __init__(self, ids, v, near, first, head, F):
        self.ids, self.F, self.ok = ids, F, False
        q = self.q = v[ids]
        self.moved = q
        if len(ids) < 8:
            return
        a0 = int(first[ids[0]])
        d = distance(near, [a0])
        a = max(d, key=d.get)
        d = distance(near, [a])
        b = max(d, key=d.get)
        long = d[b]
        if long < 1e-6:
            return
        pa, pb = v[[a, b]]
        sd = head.near(np.array([pa, pb]))[2]
        # The root is the end near the scalp and higher up.
        if sd[1]-.6*pb[2] < sd[0]-.6*pa[2]:
            a, b = b, a
            d = distance(near, [a])
        band = [i for i, x in d.items() if x < .03*long] or [a]
        d = distance(near, band)
        g = np.array([d.get(int(first[i]), 0.) for i in ids])
        t = g/max(g.max(), 1e-9)
        self.n = n = int(np.clip(len(ids)//5, 8, 28))
        x = np.linspace(0, 1, n+1)
        for step in range(3):
            w = np.clip(1.3-np.abs(t[:, None]-x)*n, 0, None)+1e-7*np.exp(-np.abs(t[:, None]-x)*30)
            c = smooth((w.T@q)/w.sum(0)[:, None], 1)
            seg = np.diff(c, axis=0)
            r = q[:, None]-c[None, :-1]
            k = np.clip((r*seg).sum(2)/np.maximum((seg*seg).sum(1), 1e-14), 0, 1)
            far = np.linalg.norm(r-k[..., None]*seg, axis=2)
            place = (np.arange(n)+k)/n
            far = far+np.where(np.abs(place-t[:, None]) > .16, 1., 0)
            j = far.argmin(1)
            t = place[np.arange(len(q)), j]
        self.t, self.x, self.c = t, x, c
        length = np.linalg.norm(np.diff(c, axis=0), axis=1).sum()
        self.length = length
        off = np.linalg.norm(q-self.at(c), axis=1)
        self.width = 2*np.percentile(off, 80)
        self.ok = length > 1.5*self.width
        self.G, dr, self.d = head.near(c)
        self.dr = unit(smooth(dr, 3))
        self.fl = np.ones(n+1)
        self.shift = np.zeros((n+1, 3))

    def at(self, a):
        """Node values at the vertices."""
        p = self.t*self.n
        i = np.minimum(p.astype(int), self.n-1)
        k = (p-i).reshape((-1,)+(1,)*(a.ndim-1))
        return a[i]*(1-k)+a[i+1]*k

    def low(self, values, worst=np.minimum):
        """Least vertex value of every section."""
        out = np.full(self.n+1, np.inf if worst is np.minimum else -np.inf)
        p = self.t*self.n
        for i in (np.floor(p), np.ceil(p)):
            worst.at(out, i.astype(int), values)
        good = np.isfinite(out)
        return np.interp(self.x, self.x[good], out[good])

    def build(self):
        """Rigid sections carried by the moved centreline."""
        c2 = self.c+self.shift
        a, b = unit(np.gradient(self.c, axis=0)), unit(np.gradient(c2, axis=0))
        R = np.array([np.array(Vector(p).rotation_difference(Vector(q)).to_matrix()) for p, q in zip(a, b)])
        o = np.einsum('nij,nj->ni', self.at(R), self.q-self.at(self.c))
        dr = self.at(self.dr)
        o -= dr*((o*dr).sum(1)*(1-self.at(self.fl)))[:, None]
        self.moved = self.at(c2)+o
        return self.moved

    def crossings(self, tree, p):
        return len(self.tree(p).overlap(tree)) if tree else 0

    def tree(self, p):
        return BVHTree.FromPolygons(p.tolist(), self.F)


def locks_of(o, v, head):
    label, e, first = islands(o, v)
    near = {}
    l = np.linalg.norm(v[e[:, 0]]-v[e[:, 1]], axis=1)
    for a, b, x in zip(first[e[:, 0]].tolist(), first[e[:, 1]].tolist(), l.tolist()):
        near.setdefault(a, []).append((b, x))
        near.setdefault(b, []).append((a, x))
    order = np.argsort(label, kind='stable')
    cut = np.nonzero(np.diff(label[order]))[0]+1
    groups = np.split(order, cut)
    where = np.empty(len(v), int)
    own = np.empty(len(v), int)
    for i, g in enumerate(groups):
        where[g], own[g] = np.arange(len(g)), i
    F = [[] for _ in groups]
    W, O = where.tolist(), own.tolist()
    for p in faces(o):
        F[O[p[0]]].append(tuple(W[i] for i in p))
    return [Lock(g, v, near, first, head, f) for g, f in zip(groups, F) if len(g) and f], e


def jagged(L, v, e):
    """95th percentile, in degrees, of the turn between lengthwise edges."""
    T = np.zeros_like(v)
    for l in L:
        if l.ok:
            T[l.ids] = l.at(unit(np.gradient(l.c, axis=0)))
    n = len(v)
    a, b = np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]]
    w = unit(v[b]-v[a])
    s = (w*T[a]).sum(1)
    turns = []
    order = np.lexsort((s, a))
    ends = np.nonzero(np.diff(np.r_[-1, a[order], n]))[0]
    lo, hi = order[ends[:-1]], order[ends[1:]-1]
    good = (s[lo] < -.6) & (s[hi] > .6)
    turns = np.degrees(np.arccos(np.clip(-(w[lo[good]]*w[hi[good]]).sum(1), -1, 1)))
    return round(float(np.percentile(turns, 95)), 2) if len(turns) else 0.


def gap(head, trees):
    """Distance from the forehead skin out to the first hair, in mm."""
    out = []
    v = head.v
    for p in head.F:
        c = v[list(p)].mean(0)
        u, w, q = head.local(c)
        if w < .12*head.h or not .62 < q < .93:
            continue
        n = np.cross(v[p[1]]-v[p[0]], v[p[2]]-v[p[0]])
        n = n/max(np.linalg.norm(n), 1e-12)
        if n[1]*head.f < -.2:
            continue
        hits = [t.ray_cast(Vector(c+n*1e-5), Vector(n), .3*head.h)[3] for t in trees]
        hits = [h for h in hits if h is not None]
        if hits:
            out.append(min(hits)*1000)
    return out


def stats(a):
    return {'median': round(float(np.median(a)), 2), 'p90': round(float(np.percentile(a, 90)), 2)} if len(a) else None


def lift(l, head, active, margin, rounds=4):
    """Raise sections until nothing in the active part lies under the skin."""
    start = l.shift.copy()
    for _ in range(rounds):
        G, _, sd = head.near(l.build())
        need = l.low(np.where(active(l, G), np.clip(margin-sd, 0, .012*head.s), 0), np.maximum)
        if need.max() < .05*margin+1e-7:
            return
        wide = np.maximum.reduce([need, np.r_[need[1:], 0]*.75, np.r_[0, need[:-1]]*.75])
        l.shift += l.dr*(np.maximum(smooth(wide, 2), need)*1.08)[:, None]
    if np.linalg.norm(l.shift-start, axis=1).max() > .020*head.s:
        # That deep is a lock meant to pass through, not a slip.
        l.shift = start
    l.build()


def is_fringe(l, head):
    z = head.local(l.c)[2]
    fr = smooth(head.front(l.G), 4)
    return fr[l.x > .3].mean() >= .62 and z.max() <= 1.55 and l.d.max() <= .45*head.h


def below(l, still):
    """Height above the skin of resting hair under every section."""
    out = np.zeros(l.n+1)
    for i, (g, dr, d) in enumerate(zip(l.G, l.dr, l.d)):
        if still and d > 0:
            hit = still.ray_cast(Vector(l.c[i]), Vector(-dr), d)[3]
            out[i] = d-hit if hit is not None else 0
    return out


def seat_fringe(l, head, seat, rank, still):
    s = head.s
    fr = smooth(head.front(l.G), 4)
    sd = l.low(head.near(l.q)[2])
    a, b = .0015*s, .0022*s
    # A growing curve: what lay over another lock still lies over it.
    goal = np.where(sd > a, a+b*np.log1p(np.maximum(sd-a, 0)/b), sd)
    goal = np.minimum(np.maximum(goal+.0001*s*rank, np.minimum(below(l, still)+.0004*s, .007*s)), np.maximum(sd, 0))
    goal = np.where(l.x > .75, np.minimum(sd, goal+.003*s*ramp(.75, 1, l.x)), goal)
    # Curls and flicks far off the skin are style, not a gap.
    fr = fr*(1-smooth(ramp(.030*s, .052*s, sd), 2))
    zone = head.front(l.G) > .6
    if not zone.any():
        return None
    before = sd[zone]*1000
    if seat:
        l.fl = smooth(1-.42*fr*ramp(.004*s, .012*s, sd), 2)
        for _ in range(3):
            now = l.low(head.near(l.build())[2])
            l.shift += l.dr*(smooth((goal-now)*fr*(sd > a), 5))[:, None]
    lift(l, head, lambda l, G: (l.t > .10) & (head.front(G) > .3), .0008*s)
    return before, l.low(head.near(l.build())[2])[zone]*1000


def rooted(L, head):
    """Locks whose root is on the scalp or rests in a lock that is."""
    base, limit = [], .004*head.s
    for l in L:
        k = l.t < .08 if l.ok else np.ones(len(l.q), bool)
        l.base = float(np.min(head.near(l.q[k])[2])) if k.any() else 0.
        base.append(l.base < limit)
    V, F, own, root, n = [], [], [], [], 0
    for i, l in enumerate(L):
        V.append(l.q)
        r = l.t < .2 if l.ok else np.zeros(len(l.q), bool)
        for f in l.F:
            F.append(tuple(j+n for j in f))
            own.append(i)
            root.append(bool(r[list(f)].any()))
        n += len(l.q)
    tree = BVHTree.FromPolygons(np.vstack(V).tolist(), F)
    links = {(own[a], own[b]) for a, b in tree.overlap(tree) if root[a] and own[a] != own[b]}
    # A shell that wraps the head is a foundation, not a floating lock.
    base = [b or not l.ok for b, l in zip(base, L)]
    while True:
        new = {a for a, b in links if base[b] and not base[a]}
        if not new:
            return base
        for a in new:
            base[a] = True


def seat_root(l, head):
    if l.base > .3*head.h:
        return False
    fall = 1-ramp(0, .45, l.x)
    l.shift = -l.dr[0]*((l.base+.0005*head.s)*fall)[:, None]
    for _ in range(2):
        k = l.t < .08
        left = float(np.min(head.near(l.build()[k])[2]))+.0005*head.s
        l.shift -= l.dr[0]*(left*fall)[:, None]
    lift(l, head, lambda l, G: l.t > .15, .0005*head.s)
    return True


def part_of(o):
    return BVHTree.FromPolygons(world(o).tolist(), faces(o))


def avoid(l, tree, others, head):
    """Bend the crossing stretch aside, keep the best of a few small moves."""
    p = l.moved
    hit = l.tree(p).overlap(tree)
    if not hit:
        return False
    keep, best = l.shift.copy(), len(hit)
    start = best
    rest = sum(l.crossings(t, p) for t in others)
    skin = l.crossings(head.tree, p)
    spots = sorted({i for a, _ in hit for i in l.F[a]})
    t = l.t[spots]
    lo, hi = t.min(), t.max()
    # Free tips swing whole, a middle stretch bows out.
    side = ramp(lo-.3, max(lo-.02, .02), l.x)*(1-(ramp(hi+.02, hi+.32, l.x) if hi < .8 else 0))
    side = side*ramp(0, .15, l.x)
    c = p[spots].mean(0)
    n = np.array(tree.find_nearest(Vector(c))[1])
    out = l.dr[int(round((lo+hi)/2*l.n))]
    choices = [out, n, -n, np.array([0, 0, 1.])]
    chosen = keep
    for mm in (2, 4, 7, 11):
        for d in choices:
            l.shift = keep+np.outer(side, d)*mm*.001*head.s
            y = l.build()
            k = l.crossings(tree, y)
            if k < best and sum(l.crossings(q, y) for q in others) <= rest and l.crossings(head.tree, y) <= skin:
                best, chosen = k, l.shift
        if not best:
            break
    l.shift = chosen
    l.build()
    return best < start


def seat_follow(o, v0, v1, F, head):
    """Carry a small accessory with the hair below it and lay it on again."""
    q = world(o)
    c = q.mean(0)
    k = np.argsort(np.linalg.norm(v0-c, axis=1))[:60]
    move = (v1-v0)[k].mean(0)
    if np.linalg.norm((v1-v0)[k], axis=1).max() < .0003*head.s:
        return {'name': o.name, 'moved_mm': 0., 'tilt': 0., 'gap_mm': None}
    out = unit(np.array([c[0]-head.x, c[1]-head.y, 0.]))
    old, new = (BVHTree.FromPolygons(v.tolist(), F) for v in (v0, v1))
    p = q+move
    reach = .06*head.s

    def cast(p, tree=new):
        rows = [tree.ray_cast(Vector(a+out*reach), Vector(-out), 2.4*reach)[0] for a in p]
        ok = np.array([r is not None for r in rows])
        return ok, np.array([tuple(r) for r in rows if r is not None]).reshape(-1, 3)

    def plane(a):
        n = np.linalg.svd(a-a.mean(0), full_matrices=False)[2][2]
        return n*(np.sign(n@out) or 1)
    ok0, hit0 = cast(q, old)
    ok, hit = cast(p)
    turn = 0.
    if ok.sum() >= 8 and ok0.sum() >= 8:
        # As deep in the hair as the artist had it, never floating above it.
        deep = min(np.percentile((q[ok0]-hit0)@out, 25), .0002*head.s)
        rot = Vector(plane(hit0)).rotation_difference(Vector(plane(hit)))
        turn = math.degrees(rot.angle)
        if turn > 40:
            rot, turn = Vector(out).rotation_difference(Vector(out)), 0.
        p = p.mean(0)+(p-p.mean(0))@np.array(rot.to_matrix()).T
        ok, hit = cast(p)
        if ok.any():
            p = p-out*(np.percentile((p[ok]-hit)@out, 25)-deep)
    write(o, p-q)
    ok, hit = cast(p)
    return {'name': o.name, 'moved_mm': round(float(np.linalg.norm((p-q).mean(0)))*1000, 2), 'tilt': round(turn, 1),
            'gap_mm': round(float(np.median((p[ok]-hit)@out))*1000, 2) if ok.any() else None}


def hair_fit(design):
    mode = design.get('mode', 'fringe')
    if mode not in FIT:
        raise ValueError('Use fringe, roots or clear')
    head = Head(design)
    hairs = [mesh(n, 'hair mesh') for n in names(design.get('hair'))]
    if not hairs:
        raise ValueError('Name the hair mesh')
    follow = [mesh(n, 'accessory') for n in names(design.get('follow'))]
    solid = {n: part_of(mesh(n, 'parts to avoid')) for n in names(design.get('eyes'))+names(design.get('parts'))
             if n not in names(design.get('follow'))}
    trees = list(solid.values())+([BVHTree.FromPolygons(head.v.tolist(), head.earfaces)] if head.earfaces else [])
    data = []
    for o in hairs:
        v = world(o)
        L, e = locks_of(o, v, head)
        data.append((o, v, L, e))
    skin0 = gap(head, [BVHTree.FromPolygons(v.tolist(), faces(o)) for o, v, L, e in data])
    # One pass seats the whole fringe. A seated fringe is only kept out of the skin.
    old = stats(skin0)
    # Below this a swept fringe has volume by design. Set force to flatten it anyway.
    seat = bool(old and (old['median'] > 11*head.s or design.get('force')))
    under0, under1, jag0, jag1 = [], [], [], []
    count = dict(locks=0, changed=0, kept_back=0, cross0=0, cross1=0, float0=0, float1=0)
    most, V0, V1, F1, n, skipped = 0., [], [], [], 0, []
    for o, v, L, e in data:
        ok = [l for l in L if l.ok]
        count['locks'] += len(ok)
        base = rooted(L, head) if mode == 'roots' else None
        fringe = [l for l in ok if is_fringe(l, head)] if mode == 'fringe' else []
        fringe.sort(key=lambda l: np.median(l.d[l.x > .3]))
        rank = {id(l): i for i, l in enumerate(fringe)}
        rest = [(l.q, l.F) for l in L if id(l) not in rank]
        at = np.cumsum([0]+[len(q) for q, _ in rest])
        still = BVHTree.FromPolygons(np.vstack([q for q, _ in rest]).tolist(),
                                     [tuple(j+int(k) for j in f) for (_, g), k in zip(rest, at) for f in g]) if fringe and rest else None
        for i, l in enumerate(L):
            before = [l.crossings(t, l.q) for t in trees]
            count['cross0'] += sum(before)
            count['cross1'] += sum(before)
            if not l.ok:
                continue
            if mode == 'fringe':
                r = seat_fringe(l, head, seat, rank[id(l)], still) if id(l) in rank else None
                if r:
                    under0 += list(r[0])
                    under1 += list(r[1])
            elif mode == 'roots':
                if not base[i]:
                    count['float0'] += 1
                    if not seat_root(l, head):
                        count['float1'] += 1
                        skipped.append([round(float(x), 4) for x in l.c[0]])
            else:
                lift(l, head, lambda l, G: (l.t > .12) & head.face(G) & (head.near(l.moved)[2] < 0), .0004*head.s)
                for t in trees:
                    avoid(l, t, [q for q in trees if q is not t], head)
            if not np.any(l.moved != l.q) or np.abs(l.moved-l.q).max() < 1e-6:
                l.moved = l.q
                continue
            # Never trade a gap for a new crossing: go back as far as needed.
            full = l.moved
            for back in (0, .2, .4, .6, .8, 1.):
                l.moved = full*(1-back)+l.q*back
                after = [l.crossings(t, l.moved) for t in trees]
                if all(a <= b for a, b in zip(after, before)):
                    break
            if back == 1:
                l.moved = l.q
            count['kept_back'] += back > 0
            count['cross1'] += sum(after)-sum(before)
            count['changed'] += back < 1
        w = v.copy()
        for l in ok:
            w[l.ids] = l.moved
        # Judge the moved locks alone, still ones would hide a kink.
        some = [l for l in ok if l.moved is not l.q] or ok
        jag0.append(jagged(some, v, e))
        jag1.append(jagged(some, w, e))
        most = max(most, float(np.linalg.norm(w-v, axis=1).max()))
        if np.any(w != v):
            write(o, w-v)
        V0.append(v)
        V1.append(w)
        F1 += [tuple(i+n for i in p) for p in faces(o)]
        n += len(v)
    V0, V1 = np.vstack(V0), np.vstack(V1)
    report = {'mode': mode, 'created': [], 'locks': count['locks'], 'changed': int(count['changed']),
              'held_back': int(count['kept_back']), 'max_move_mm': round(most*1000, 2),
              'forehead_mm': {'before': stats(skin0), 'after': stats(gap(head, [BVHTree.FromPolygons(V1.tolist(), F1)]))},
              'jagged_deg': {'before': max(jag0), 'after': max(jag1)},
              'crossings': {'before': count['cross0'], 'after': count['cross1']}}
    if mode == 'fringe':
        report['seated'] = seat
        if not seat:
            report['note'] = 'Fringe kept: its height reads as volume. Use force to lay it down.' if old else 'No hair in front of the forehead.'
        report['fringe_mm'] = {'before': stats(under0), 'after': stats(under1)}
    if mode == 'roots':
        report['floating'] = {'before': count['float0'], 'after': count['float1']}
        report['too_far'] = skipped[:12]
    report['follow'] = [seat_follow(o, V0, V1, F1, head) for o in follow] if most > 1e-6 else []
    return report


# New hair

def polyline(points, n):
    p = np.asarray(points, float)
    if len(p) == 1:
        return np.repeat(p, n, 0)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    x = np.linspace(0, s[-1], n)
    return np.stack([np.interp(x, s, p[:, i]) for i in range(3)], 1)


def points(head, rows, what):
    """World XYZ, or [turn, height]: 0 is the front, 1 the back; 1 crown, 0 chin."""
    a = np.asarray(rows, float)
    if a.ndim != 2 or a.shape[1] not in (2, 3) or not len(a) or not np.isfinite(a).all():
        raise ValueError('Give '+what+' as XYZ or [turn, height] points')
    if a.shape[1] == 3:
        return a
    mid = np.array([head.x, head.y, head.chin+.55*head.h])
    out = []
    for u, q in a:
        r = u*math.pi
        z = np.clip((q-.55)/.45, -1.2, 1)
        flat = math.sqrt(max(0, 1-z*z)) if z > 0 else 1.
        d = Vector((math.sin(r)*flat, math.cos(r)*flat*head.f, z*.95))
        hit = head.tree.ray_cast(Vector(mid)+d.normalized()*head.h*2, -d.normalized(), head.h*2)[0]
        out.append(hit if hit else Vector(mid)+d*.45*head.h)
    return np.array([tuple(p) for p in out])


def value(d, key, default, lo, hi):
    x = d.get(key, default)
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or not lo <= x <= hi:
        raise ValueError(f'Use {lo} to {hi} for {key}')
    return float(x)


def grown_guides(head, design):
    """Rows of roots between hairline and parting, combed from one to the other."""
    line = design.get('hairline')
    part = design.get('parting')
    if not line:
        line = [[u, .50+.36*math.cos(u*math.pi/2)**2-.38*ramp(.5, .8, abs(u))] for u in np.linspace(-1, 1, 25)]
    line = points(head, line, 'hairline')
    part = points(head, part or [[0, .97], [0, 1.], [1, .97]], 'parting')
    count = int(value(design, 'locks', 48, 6, 200))
    rows = int(value(design, 'rows', 3, 1, 6))
    length = value(design, 'length_mm', 90, 15, 500)*.001*head.s
    depth = value(design, 'depth_mm', 5, .5, 20)
    lift_mm = value(design, 'lift_mm', 2, 0, 30)
    fine = polyline(part, 60)
    out = []
    share = np.linspace(1.25, .75, rows)
    share = np.maximum(3, np.round(count*share/share.sum())).astype(int)
    for r in range(rows):
        n = share[r]
        rim = polyline(line, 2*n+1)[1::2] if r % 2 == 0 else polyline(line, n)
        wide = np.linalg.norm(np.diff(polyline(line, 40), axis=0), axis=1).sum()/n
        for i, p in enumerate(rim):
            # Comb sideways off the parting, not all to its nearest end.
            top = fine[(np.abs(fine[:, 1]-p[1])+.15*np.linalg.norm(fine-p, axis=1)).argmin()]
            # The first row stands on the hairline, the last beside the parting.
            root = p+(top-p)*(1.02*r/max(rows-1, 1))
            path = comb(head, root, p, top, length*(1+.4*r/rows+.12*math.sin(i*2.4+r)))
            out.append({'points': path, 'width_mm': wide/head.s*1000*1.35*(1-.2*r/rows),
                        'depth_mm': depth, 'lift_mm': lift_mm+r*depth*.45, 'tip': 0.})
    return out


def comb(head, root, rim, top, length, n=16):
    p = np.array(head.tree.find_nearest(Vector(root))[0])
    way = unit(rim-top)
    out, step = [p], length/n
    for i in range(n):
        g, no, _, d = head.tree.find_nearest(Vector(p))
        no = np.array(no)
        way = way+np.array([0, 0, -1.])*(.06+.5*i/n)
        q = unit(way)
        q = unit(q-no*min(0., q@no)) if (np.array(p)-np.array(g))@no < .02*head.h else q
        p = p+q*step
        g, no, _, d = head.tree.find_nearest(Vector(p))
        # Stay on the skin over the skull, hang free below the cheekbones.
        if head.local(np.array(g))[2] > .35 or (p-np.array(g))@np.array(no) < 0:
            p = np.array(g)
        way = .75*way+.25*q
        out.append(p)
    a = np.array(out)
    a[1:] = smooth(a, 2)[1:]
    return a


SECTION = {4: [(-1, 0), (0, 1), (1, 0), (0, -.12)],
           6: [(-1, .05), (-.55, .62), (0, 1), (.55, .62), (1, .05), (0, -.1)],
           8: [(-1, .05), (-.7, .5), (-.3, .8), (0, 1), (.3, .8), (.7, .5), (1, .05), (0, -.1)]}


def grow(head, guide, rows, sides):
    """Vertices of one closed lock: root ring inside the skin, rings, tip."""
    s = head.s*.001
    path = points(head, guide.get('points'), 'lock points')
    if len(path) < 2:
        raise ValueError('Trace every lock with two or more points')
    width = value(guide, 'width_mm', 16, 1, 90)*s
    depth = value(guide, 'depth_mm', 5, .3, 40)*s
    raise_ = value(guide, 'lift_mm', 2, 0, 60)*s
    tip = value(guide, 'tip', 0, 0, 1)
    given = len(guide['points'][0]) == 3 and not guide.get('on_skin', False)
    c = smooth(polyline(path, 4*rows+1), 3)[::4]
    t = np.linspace(0, 1, rows+1)
    root = np.array(head.tree.find_nearest(Vector(c[0]))[0])
    c = c+(root-c[0])*((1-ramp(0, .35, t))[:, None])
    G, N, d = head.near(c)
    N = unit(smooth(N, 2))
    T = unit(np.gradient(c, axis=0))
    N = unit(N-T*(N*T).sum(1)[:, None])
    B = np.cross(T, N)
    sec = np.array(SECTION[sides], float)
    wide = width/2*(.55+.45*ramp(0, .22, t))*(1-(1-tip)*ramp(.45, 1.02, t)*.97)
    deep = depth*(.35+.65*ramp(0, .25, t))*(1-(1-tip)*.9*ramp(.55, 1, t))
    rise = np.maximum(raise_*ramp(0, .3, t), .0006*head.s*ramp(0, .12, t))
    on = 1-ramp(.03*head.h, .12*head.h, d) if given else ramp(.25, .5, head.local(c)[2])*(1-ramp(.02*head.h, .08*head.h, d))
    flat = c[:, None]+B[:, None]*(sec[None, :, 0]*wide[:, None])[..., None]
    q = flat.reshape(-1, 3)
    g, no, sd = head.near(q)
    # The section bends around the skull instead of cutting through it.
    k = np.repeat(np.maximum(on, (on > 0) & (sd.reshape(rows+1, sides).min(1) < 0)), sides)[:, None]
    level = np.repeat(np.clip(d, 0, None) if given else np.zeros(rows+1), sides)[:, None]
    q = q*(1-k)+(g+np.repeat(N, sides, 0)*level)*k
    q = (q.reshape(rows+1, sides, 3)+N[:, None]*(rise[:, None]+sec[None, :, 1]*deep[:, None])[..., None])
    q = smooth(q, 2)
    # Root cap: the whole first ring lies half a millimetre inside the skin.
    g, no, sd = head.near(q[0])
    q[0] = g-unit(no)*.0005*head.s*(1+.4*sec[:, 1:2])
    for _ in range(4):
        g, no, sd = head.near(q[1:].reshape(-1, 3))
        need = np.clip(.0004*head.s-sd, 0, .003*head.s).reshape(rows, sides).max(1)
        if need.max() <= 0:
            break
        q[1:] += N[1:, None]*(need*1.1)[:, None, None]
    return q, wide


def head_bone(o):
    groups = {g.index: g.name for g in o.vertex_groups}
    sums = {}
    for v in o.data.vertices:
        for g in v.groups:
            sums[g.group] = sums.get(g.group, 0)+g.weight
    named = [i for i in sums if i in groups and 'head' in groups[i].lower()]
    pick = max(named or [i for i in sums if i in groups], key=sums.get, default=None)
    return groups.get(pick)


def hair_root(design):
    head = Head(design)
    guides = design.get('guides')
    grown = guides is None
    if grown:
        if not design.get('hairline') and not design.get('parting'):
            raise ValueError('Give guides, a hairline or a parting')
        guides = grown_guides(head, design)
    if not isinstance(guides, list) or not 1 <= len(guides) <= 300 or not all(isinstance(g, dict) and g.get('points') is not None for g in guides):
        raise ValueError('Give 1 to 300 guides, each with points')
    budget = int(value(design, 'triangles', 9000, 40, 200000))
    plan = None
    for rows, sides in [(r, n) for low, n in ((13, 8), (8, 6), (4, 4)) for r in range(16, low-1, -1)]:
        # Side quads, a root cap and a pointed end.
        if not plan and len(guides)*((rows-1)*sides*2+sides+sides-2) <= budget:
            plan = rows, sides
    if not plan:
        raise ValueError('Raise the triangle budget or trace fewer locks')
    rows, sides = plan
    material = design.get('material')
    old = names(design.get('hair'))
    if material:
        material = bpy.data.materials.get(material)
        if not material:
            raise ValueError('Name an existing material')
    elif old and mesh(old[0], 'hair mesh').data.materials:
        material = bpy.data.objects[old[0]].data.materials[0]
    if not material:
        material = bpy.data.materials.new('Hair | rooted')
        material.diffuse_color = (.12, .06, .04, 1)
    avoid_ = [part_of(mesh(n, 'parts to avoid')) for n in names(design.get('eyes'))+names(design.get('parts'))]
    side = [(i*sides+j, i*sides+(j+1) % sides, (i+1)*sides+(j+1) % sides, (i+1)*sides+j) for i in range(rows) for j in range(sides)]

    def shell(q):
        return BVHTree.FromPolygons(q.reshape(-1, 3).tolist(), side)
    V, F, UV, n, short = [], [], [], 0, 0
    for g in guides:
        q, wide = grow(head, g, rows, sides)
        for keep in (13, 10, 8, 6) if grown and avoid_ else ():
            # A combed lock ends above whatever it would run into.
            if not any(shell(q).overlap(t) for t in avoid_):
                break
            g = dict(g, points=np.asarray(g['points'])[:keep])
            q, wide = grow(head, g, rows, sides)
            short += 1
        body = q[:-1].reshape(-1, 3)
        V.append(np.vstack([body, q[-1].mean(0)]))
        end = n+len(body)
        cut = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q.mean(1), axis=0), axis=1))]
        y = cut/max(cut[-1], 1e-9)
        for i in range(rows-1):
            for j in range(sides):
                k = (j+1) % sides
                a, b = n+i*sides, n+(i+1)*sides
                F.append((a+j, a+k, b+k, b+j))
                UV += [(j/sides, y[i]), ((j+1)/sides, y[i]), ((j+1)/sides, y[i+1]), (j/sides, y[i+1])]
        a = n+(rows-1)*sides
        for j in range(sides):
            F.append((a+j, a+(j+1) % sides, end))
            UV += [(j/sides, y[-2]), ((j+1)/sides, y[-2]), ((j+.5)/sides, 1)]
        F.append(tuple(n+j for j in range(sides))[::-1])
        ring = [(.5+.4*x, .02*max(z, 0)) for x, z in SECTION[sides]]
        UV += ring[::-1]
        n = end+1
    V = np.vstack(V)
    M = np.linalg.inv(np.array(head.o.matrix_world))
    # Ring order and head side decide the winding once for all locks.

    centre = V[:rows*sides].mean(0)
    vol = sum(np.dot(V[f[0]]-centre, np.cross(V[f[1]]-centre, V[f[2]]-centre)) for f in tris(F[:(rows-1)*sides+sides+1]))
    if vol < 0:
        flip, at = [], 0
        for f in F:
            flip += UV[at:at+len(f)][::-1]
            at += len(f)
        F, UV = [f[::-1] for f in F], flip
    name = design.get('name') or 'Hair | rooted'
    me = bpy.data.meshes.new(name)
    me.from_pydata((V@M[:3, :3].T+M[:3, 3]).tolist(), [], F)
    me.polygons.foreach_set('use_smooth', np.ones(len(F), bool))
    me.uv_layers.new(name='Hair flow').data.foreach_set('uv', np.asarray(UV, 'f').ravel())
    me.materials.append(material)
    me.update()
    o = bpy.data.objects.new(name, me)
    for c in head.o.users_collection or [bpy.context.scene.collection]:
        c.objects.link(o)
    o.parent, o.parent_type, o.parent_bone = head.o.parent, head.o.parent_type, head.o.parent_bone
    o.matrix_parent_inverse = head.o.matrix_parent_inverse.copy()
    o.matrix_basis = head.o.matrix_basis.copy()
    rig = next((m.object for m in head.o.modifiers if m.type == 'ARMATURE' and m.object), None)
    bone = design.get('bone') or head_bone(head.o)
    if bone:
        o.vertex_groups.new(name=bone).add(list(range(len(V))), 1., 'REPLACE')
    if rig:
        o.modifiers.new('Armature', 'ARMATURE').object = rig
    bpy.context.view_layer.update()
    size = rows*sides+1
    roots = head.near(np.vstack([V[i*size:i*size+sides] for i in range(len(guides))]))[2]*1000
    rest = np.concatenate([V[i*size+sides:(i+1)*size] for i in range(len(guides))])
    low = head.near(rest)[2]*1000
    tree = BVHTree.FromPolygons(V.tolist(), F)
    crossing = {n: len(tree.overlap(part_of(mesh(n, 'parts to avoid')))) for n in names(design.get('eyes'))+names(design.get('parts'))}
    return {'created': [o.name], 'locks': len(guides), 'triangles': sum(len(f)-2 for f in F), 'rows': rows, 'sides': sides,
            'root_mm': {'highest': round(float(roots.max()), 2), 'lowest': round(float(roots.min()), 2)},
            'under_skin': int((low < -.3).sum()), 'shortened': short, 'crossings': crossing, 'bone': bone, 'material': material.name}


def tris(F):
    return [(f[0], f[i], f[i+1]) for f in F for i in range(1, len(f)-1)]


def run(action, design):
    if action == 'hair_fit':
        return hair_fit(design)
    if action == 'hair_root':
        return hair_root(design)
    raise ValueError('Use hair_fit or hair_root')
