"""One identity on several personas: carry a change of the shared face from one head to another and keep what is personal.

The two heads are compared at rest, in head axes. Points are matched on the surface, never by number alone.
Where the match is uncertain nothing moves. `clearance` looks for clipping in several poses without touching the scene."""
import numpy as np
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from . import core26

SHARED = 'pd26_shared'
NONE = 1000.       # stored where a point was never synced
FACE = dict(nose=['nose'], sockets=['eye_l', 'eye_r'], mouth=['mouth'], cheeks=['cheeks'], jaw=['jaw'], chin=['chin'],
            forehead=['forehead', 'brows'], ears=['ear_l', 'ear_r'])
FEATURES = ('anatomy', *FACE, 'eyes', 'teeth', 'gaze', 'complexion')
PERSONAL = ['expressions', 'scars', 'paint', 'hair', 'accessories', 'materials']


# ---------------------------------------------------------------- space and regions

def size(o):
    return np.array(o.matrix_world.to_scale(), float)


def rig_of(o):
    m = next((m for m in o.modifiers if m.type=='ARMATURE' and m.object), None)
    return m.object if m else o.parent if o.parent and o.parent.type=='ARMATURE' else None


def middle(points):
    return (points.min(0)+points.max(0))/2


def parts(head, word, given=None):
    """Eyes or teeth of this head: named, or found by rig, name and nearness."""
    if given:
        return [core26.mesh(n) for n in ([given] if isinstance(given, str) else given)]
    rig, tail = rig_of(head), head.name.partition(' | ')[2]
    inv = np.linalg.inv(np.array(head.matrix_world))
    a = core26.read(core26.block_of(head))
    low, high = a.min(0), a.max(0)
    out = []
    for o in bpy.context.scene.objects:
        if o.type!='MESH' or o==head or not o.data.vertices or word not in o.name.lower() or any(w in o.name.lower() for w in ('lash', 'brow', 'lid', 'patch')):
            continue
        same = tail and o.name.partition(' | ')[2]==tail
        if tail and not same and ' | ' in o.name or rig and rig_of(o) not in (rig, None):
            continue
        c = middle(core26.read(core26.block_of(o)))
        c = (inv@np.array(o.matrix_world)@np.append(c, 1))[:3]
        if o.visible_get() and (c>low).all() and (c<high).all():
            out.append(o)
    return sorted(out, key=lambda o: o.matrix_world.translation.x)


def rest(o):
    """World matrix of a part without the pose, also when it hangs on a bone."""
    if o.parent and o.parent_type=='BONE' and o.parent_bone in o.parent.pose.bones:
        rw, b = o.parent.matrix_world, o.parent.pose.bones[o.parent_bone]
        return rw@b.bone.matrix_local@b.matrix.inverted()@rw.inverted()@o.matrix_world
    return o.matrix_world


def centre(stage, o, head):
    """Middle of a part at rest, in the head's own space."""
    m = np.linalg.inv(np.array(head.matrix_world))@np.array(rest(o))
    return (m@np.append(middle(stage.coords(o)), 1))[:3]


def marks(a, eyes):
    """Nose tip, chin, ears and eyes of own-space points, from the eyes and the form alone. The eyes tell where forward is."""
    f = 1. if bpy.context.scene.get('pd21_forward')=='+Y' else -1.
    if len(eyes)==2:
        f = 1. if np.mean([e[1] for e in eyes])>(a[:, 1].min()+a[:, 1].max())/2 else -1.
    if len(eyes)==2:
        l, r = sorted(eyes, key=lambda e: e[0])
    else:
        tip = a[np.argmax(a[:, 1]*f)]
        w = .21*np.ptp(a[:, 0])
        mid = tip+[0, -f*1.2*w, 1.2*w]
        l, r = mid-[w, 0, 0], mid+[w, 0, 0]
    e, u = (l+r)/2, np.linalg.norm(r-l)
    q = (a-e)/u
    q[:, 1] *= f
    near = np.flatnonzero((abs(q[:, 0])<.25) & (q[:, 2]<-.1) & (q[:, 2]>-1.1))
    nose = near[np.argmax(q[near, 1])] if len(near) else np.argmax(q[:, 1])
    low = np.flatnonzero((abs(q[:, 0])<.15) & (q[:, 2]<q[nose, 2]-.3))
    chin = low[np.argmax(.65*q[low, 1]-.35*q[low, 2])] if len(low) else nose
    beside = np.flatnonzero((q[:, 2]<.5) & (q[:, 2]>-1.) & (q[:, 1]<-.3))
    wide = beside[np.argsort(-abs(q[beside, 0]))[:max(len(beside)//50, 4)]] if len(beside) else [nose]
    return dict(eye_l=l, eye_r=r, nose=a[nose], chin=a[chin], unit=u, forward=f, q=q, nq=q[nose], cq=q[chin],
                ear=np.median(abs(q[wide])*[1, 0, 0]+q[wide]*[0, 1, 1], 0))


def regions(m):
    """The region every point belongs to, as an index into core26.REGIONS: the nearest of a few anchors placed by the marks."""
    n, c, q, (ex, ey, ez) = m['nq'], m['cq'], m['q'], m['ear']
    lip = n[2]+.45*(c[2]-n[2])
    side = lambda x, y, z: [(x, y, z), (-x, y, z)]
    at = dict(nose=[tuple(n), (0, n[1]*.6, -.15), *side(.22, n[1]*.65, n[2])], mouth=[(0, n[1]*.8, lip), *side(.35, n[1]*.55, lip)],
              chin=[tuple(c), *side(.2, c[1]*.9, c[2])], cheeks=[*side(.8, .1, n[2]), *side(.65, .3, n[2]*1.2)],
              jaw=[*side(.65, -.1, c[2]+.2), *side(.95, -.8, c[2]+.55)], eye_l=[(-.5, .2, 0), (-.7, .1, 0)], eye_r=[(.5, .2, 0), (.7, .1, 0)],
              brows=[*side(.25, .4, .33), *side(.6, .35, .38), *side(.9, .1, .33)], forehead=[(0, .3, .95), *side(.6, .1, .95), (0, 0, 1.4)],
              ear_l=[(-ex, ey, ez+.15), (-ex, ey, ez-.25)], ear_r=[(ex, ey, ez+.15), (ex, ey, ez-.25)],
              neck=[(0, -.7, c[2]-.35), *side(.7, -1.2, c[2]-.4), (0, -2.2, c[2]+.1)], back=[(0, -1.2, 1.9), *side(1.2, -1.2, .9), (0, -2.8, .4), *side(.9, -2.4, 0)])
    best, out = np.full(len(q), np.inf), np.zeros(len(q), int)
    for i, name in enumerate(core26.REGIONS):
        for p in at[name]:
            d = ((q-p)**2).sum(1)
            near = d<best
            best[near], out[near] = d[near], i
    return out


def normals(a, tri):
    n = np.cross(a[tri[:, 1]]-a[tri[:, 0]], a[tri[:, 2]]-a[tri[:, 0]])
    out = np.stack([sum(np.bincount(tri[:, k], n[:, j], len(a)) for k in range(3)) for j in range(3)], 1)
    return out/np.maximum(np.linalg.norm(out, axis=1), 1e-20)[:, None]


# ---------------------------------------------------------------- matching

def fit(a, b, weight=None, scale=True):
    """Turn, size and shift that lay `a` on `b`."""
    w = np.ones(len(a)) if weight is None else weight
    w = w/w.sum()
    ca, cb = w@a, w@b
    x, y = a-ca, b-cb
    u, s, vt = np.linalg.svd((x*w[:, None]).T@y)
    flip = np.diag([1, 1, np.sign(np.linalg.det(vt.T@u.T))])
    r = vt.T@flip@u.T
    k = (s*np.diag(flip)).sum()/(w@(x**2).sum(1)) if scale else 1.
    if abs(k-1)<.002:
        k = 1.
    return k, r, cb-k*r@ca


def move(t, a):
    return t[0]*a@t[1].T+t[2]


def hits(tree, tn, points, pn, reach):
    """Nearest surface points and how well their direction agrees."""
    q, ok, d = np.array(points), np.zeros(len(points)), np.full(len(points), reach)
    for i, p in enumerate(points.tolist()):
        h, n, f, far = tree.find_nearest(p, reach)
        if h is not None:
            q[i], ok[i], d[i] = h, np.dot(pn[i], tn[f]), far
    return q, ok, d


def spread(points, value, weight, at, sigma):
    """Gaussian average of values, cube by cube with only the points in reach. Returns the average and the support."""
    out, has = np.zeros((len(at), 3)), np.zeros(len(at))
    on = weight>0
    if not on.any() or not len(at):
        return out, has
    p, v, w = points[on].astype(np.float32), value[on].astype(np.float32), weight[on].astype(np.float32)
    at = at.astype(np.float32)
    cell = np.floor((at-at.min(0))/max(3*sigma, np.ptp(at, 0).max()/10)).astype(int)
    _, cube = np.unique(cell@[1, 1 << 20, 1 << 40], return_inverse=True)
    order = np.argsort(cube, kind='stable')
    for ids in np.split(order, np.flatnonzero(np.diff(cube[order]))+1):
        x = at[ids]
        near = ((p>x.min(0)-4*sigma)&(p<x.max(0)+4*sigma)).all(1)
        q = p[near]
        if len(q):
            c = x.mean(0)
            a, b = x-c, q-c
            k = np.exp(-np.maximum((a*a).sum(1)[:, None]+(b*b).sum(1)-2*a@b.T, 0)/(2*sigma**2))*w[near]
            has[ids] = k.sum(1)
            out[ids] = k@v[near]
    return out/np.maximum(has, 1e-12)[:, None], has


def match(src, stri, dst, dtri, same, unit, starts):
    """For every target point its place on the source surface, the confidence, and whether the points correspond one to one."""
    sn, dn = normals(src, stri), normals(dst, dtri)
    if same:
        w = np.ones(len(src))
        for _ in range(12):
            t = fit(src, dst, w)
            off = np.linalg.norm(move(t, src)-dst, axis=1)
            w = 1/(off+2e-6)
        s = move(t, src)
        good = (off<.12*unit) & ((sn@t[1].T*dn).sum(1)>.6)
        if np.median(off)<.02*unit and good.mean()>.9:
            return s, good.astype(float), 1, t
    # the numbers say nothing here: rigid first, trimmed, then a field that gets finer
    pick = np.random.default_rng(0).permutation(len(dst))[:2500]

    def look(cur):
        tree = BVHTree.FromPolygons(cur.tolist(), stri.tolist())
        fn = np.cross(cur[stri[:, 1]]-cur[stri[:, 0]], cur[stri[:, 2]]-cur[stri[:, 0]])
        fn /= np.maximum(np.linalg.norm(fn, axis=1), 1e-20)[:, None]
        q, ok, far = hits(tree, fn, dst[pick], dn[pick], .5*unit)
        return tree, fn, q, (ok>.6) & (far<=np.quantile(far, .75)), far
    # personas mostly keep one common rest place: when the heads already lie together, nothing is fitted
    found = [(np.median(look(move(x, src))[4]), i, x) for i, x in enumerate(starts)]
    error, _, t = min(found, key=lambda x: x[:2])
    for turn in range(0 if error<.006*unit else 20):
        _, _, q, keep, far = look(move(t, src))
        p, n = q[keep], dn[pick][keep]
        w = 1/(far[keep]+.002*unit)
        c = p.mean(0)
        rows = np.c_[np.cross(p-c, n), n, ((p-c)*n).sum(1)]
        x = np.linalg.lstsq(rows*w[:, None], ((dst[pick][keep]-p)*n).sum(1)*w, rcond=None)[0]
        angle = np.linalg.norm(x[:3])
        r = np.array(Matrix.Rotation(angle, 3, Vector(x[:3]))) if angle>1e-9 else np.eye(3)
        k = 1+(x[6] if turn>3 else 0)
        t = k*t[0], r@t[1], k*r@(t[2]-c)+c+x[3:6]
    cur = move(t, src)
    tree, fn = look(cur)[:2]
    field = np.zeros_like(dst)
    for sigma in (.35, .18, .1, .07, .05, .05):
        q, ok, far = hits(tree, fn, dst+field, dn, .3*unit)
        w = np.where(ok>.5, ok, 0)*np.exp(-(far/(.12*unit))**2)
        smooth, has = spread(dst, q-dst-field, w, dst, sigma*unit)
        field += smooth*(has>.5)[:, None]
    q, ok, far = hits(tree, fn, dst+field, dn, .3*unit)
    warped = dst+field
    wt = BVHTree.FromPolygons(warped.tolist(), dtri.tolist())
    wn = np.cross(warped[dtri[:, 1]]-warped[dtri[:, 0]], warped[dtri[:, 2]]-warped[dtri[:, 0]])
    wn /= np.maximum(np.linalg.norm(wn, axis=1), 1e-20)[:, None]
    _, back_ok, back = hits(wt, wn, q, dn, .3*unit)
    before = np.cross(dst[dtri[:, 1]]-dst[dtri[:, 0]], dst[dtri[:, 2]]-dst[dtri[:, 0]])
    after = np.cross(q[dtri[:, 1]]-q[dtri[:, 0]], q[dtri[:, 2]]-q[dtri[:, 0]])
    fold = (before*after).sum(1)<0
    conf = np.clip((ok-.5)/.4, 0, 1)*np.exp(-(far/(.035*unit))**2)*np.exp(-(back/(.035*unit))**2)
    conf[np.unique(dtri[fold])] *= .4
    return q, conf, 0, t


def islands(n, tri):
    """Part number of each point."""
    lab = np.arange(n)
    e = np.concatenate([tri[:, :2], tri[:, 1:], tri[:, ::2]])
    while True:
        low = np.minimum(lab[e[:, 0]], lab[e[:, 1]])
        new = lab.copy()
        np.minimum.at(new, e[:, 0], low); np.minimum.at(new, e[:, 1], low)
        new = new[new]
        if (new==lab).all():
            return lab
        lab = new


def personal(p, d, ok, unit, noise=0.):
    """Split a displacement into the shared, soft change and narrow local forms that exist on one head only.
    A narrow form (a scar) stays: its points move as their surroundings do."""
    s = .04*unit
    busy = ok & (np.linalg.norm(d, axis=1)>1e-6)
    if not busy.any():
        return d, np.zeros(len(p), bool)
    near = spread(p, d, busy.astype(float), p, s)[1]>1e-4
    at = np.flatnonzero(near)
    x, y, own = p[at], d[at], ok[at]
    out = np.zeros(len(at), bool)
    for turn in range(4):
        w = (own & ~out).astype(float)
        soft, has = spread(x, y, w, x, s)
        soft += spread(x, y-soft, w, x, s)[0]
        if turn:     # a point must not vouch for itself
            has = has-w
            soft = (spread(x, y, w, x, s)[0]*(has+w)[:, None]-w[:, None]*y)/np.maximum(has, 1e-9)[:, None]
        thin = has<.5
        if turn and thin.any():
            soft[thin] = spread(x, y, w, x[thin], 3*s)[0]
        gap = np.linalg.norm(y-soft, axis=1)*(has>1e-3 if not turn else 1)
        if turn==0:
            seed = own & (gap>.0028*unit+2*noise)
            out = seed
            if not seed.any():
                return d, np.zeros(len(p), bool)
        else:
            close = spread(x, y, seed.astype(float), x, .05*unit)[1]>.2
            out = own & close & (gap>.0012*unit) | seed
    kept = np.zeros(len(p), bool)
    kept[at[out]] = True
    clean = d.copy()
    w = (own & ~out).astype(float)
    fill, has = spread(x, y, w, x[out], s)
    wide = spread(x, y, w, x[out], 3*s)[0]
    clean[at[out]] = np.where((has>1)[:, None], fill, wide)
    return clean, kept


def ramp(allowed, tri, a, width):
    """1 inside, falling softly to 0 at the border of what may move, along the surface."""
    e = np.concatenate([tri[:, :2], tri[:, 1:], tri[:, ::2]])
    step = np.median(np.linalg.norm(a[e[:, 0]]-a[e[:, 1]], axis=1))
    far = np.where(allowed, np.inf, 0.)
    length = np.linalg.norm(a[e[:, 0]]-a[e[:, 1]], axis=1)
    for _ in range(int(3*width/step)+2):
        np.minimum.at(far, e[:, 0], far[e[:, 1]]+length); np.minimum.at(far, e[:, 1], far[e[:, 0]]+length)
    t = np.clip(far/width, 0, 1)
    return t*t*(3-2*t)


def locked_names(target, extra):
    out = set()
    for l in (core26.settings(target).get('locks'), extra):
        if isinstance(l, dict):
            out |= {k for k, v in l.items() if v}
        elif isinstance(l, str):
            out.add(l)
        elif l:
            out |= {x if isinstance(x, str) else x.get('region') or x.get('name') for x in l}
    return {x for x in out if x}


def stored(o, points=None):
    """Read or write the shared surface of the last sync on the head."""
    at = o.data.attributes.get(SHARED)
    if points is None:
        if not at or at.domain!='POINT' or len(at.data)!=len(o.data.vertices):
            return None
        return core26.read(at.data, 'vector').astype(float)
    if not at:
        at = o.data.attributes.new(SHARED, 'FLOAT_VECTOR', 'POINT')
    at.data.foreach_set('vector', points.astype(np.float32).ravel())


def sync(d, stage):
    """Bring the shared face of `source` to `target`. Personal things stay."""
    src, dst = core26.mesh(d.get('source'), 'head'), core26.mesh(d.get('target'), 'head')
    if src==dst:
        raise ValueError('Source and target are the same head')
    if src.data==dst.data:
        raise ValueError('Both heads use one mesh, so they are always alike')
    if dst.data.users>1:
        raise ValueError('%s shares its mesh with another object. Give it its own mesh first'%dst.name)
    wanted = d.get('features') or [f for f in FEATURES if f!='complexion']
    wanted = [wanted] if isinstance(wanted, str) else list(wanted)
    wrong = [f for f in wanted if f not in FEATURES]
    if wrong:
        raise ValueError('Unknown feature %s. There are %s'%(wrong[0], ', '.join(FEATURES)))
    amount, least = float(d.get('amount', 1)), float(d.get('min_confidence', .6))
    if not 0<amount<=1:
        raise ValueError('amount goes from 0 to 1')
    given, locks = d.get('parts') or {}, locked_names(dst, d.get('locks'))
    names = core26.REGIONS
    shut = {r for l in locks for r in (names if l=='anatomy' else FACE.get(l, [l]))}
    on = {r for f in wanted for r in ([n for n in names if n!='neck'] if f=='anatomy' else FACE.get(f, []))}
    # the eyes decide how big a face is and where its regions lie
    se, te = parts(src, 'eye', given.get('source_eyes')), parts(dst, 'eye', given.get('eyes'))
    ks, kt = size(src), size(dst)
    a, b = stage.coords(src)*ks, stage.coords(dst).astype(float)*kt
    ec = [centre(stage, o, dst)*kt for o in te]
    m = marks(b, ec)
    unit, lab = m['unit'], regions(m)
    ms = marks(a, [centre(stage, o, src)*ks for o in se])
    base = stored(dst)
    known = base[:, 0]<NONE/2 if base is not None else np.zeros(len(b), bool)
    ground = np.where(known[:, None], base*kt if base is not None else b, b)
    stri, dtri = core26.triangles(src), core26.triangles(dst)
    first = fit(np.array([ms[k] for k in ('eye_l', 'eye_r', 'nose', 'chin')]), np.array([m[k] for k in ('eye_l', 'eye_r', 'nose', 'chin')]))
    if not .3<first[0]<3 or np.trace(first[1])<2:
        raise ValueError('The two heads do not lie alike. Check that both look forward and that their eyes are named')
    same = len(a)==len(b) and core26.topology(src)==core26.topology(dst)
    place, conf, exact, t = match(a, stri, ground, dtri, same, unit, [(1., np.eye(3), np.zeros(3)), first])
    change = place-ground
    sure = conf>=least
    if not exact:
        # what the match itself cannot tell apart from noise does not move anything
        length = np.linalg.norm(change, axis=1)
        noise = np.median(length[sure & (lab!=names.index('neck'))]) if sure.any() else 0
        change *= np.clip(1-(noise/np.maximum(length, 1e-12))**2, 0, 1)[:, None]
        # single doubtful points between sure ones are bridged, doubtful areas are not
        share = spread(ground, np.repeat(sure[:, None], 3, 1).astype(float), np.ones(len(b)), ground, .05*unit)[0][:, 0]
        bridged = ~sure & (share>.7)
        sure = sure | bridged
        change = np.where(sure[:, None], spread(ground, change, (sure & ~bridged).astype(float), ground, .02*unit)[0], 0)
    else:
        noise = 0.
        change[np.linalg.norm(change, axis=1)<2e-6] = 0
    clean, kept = personal(ground, change, sure & ~known, unit, noise)
    in_region = np.isin(lab, [names.index(r) for r in on])
    shut_here = np.isin(lab, [names.index(r) for r in shut if r in names])
    soft = ramp(in_region & ~shut_here, dtri, b, .08*unit)*ramp(sure, dtri, b, .05*unit)
    move_by = clean*soft[:, None]*amount
    # loose small parts such as lashes go with the skin beside them when they have no match of their own
    piece = islands(len(b), dtri)
    big = piece==np.bincount(piece).argmax()
    lost = ~big & ~sure & ~shut_here
    if lost.any() and big.any():
        move_by[lost] = spread(b, move_by, big.astype(float), b[lost], .03*unit)[0]
    far = np.linalg.norm(move_by, axis=1)
    moving = far>1e-6
    rows = {}
    for f in [f for f in FACE if f in wanted or 'anatomy' in wanted]:
        here = np.isin(lab, [names.index(r) for r in FACE[f]])
        if f in locks or all(r in shut for r in FACE[f]):
            rows[f] = 'locked'
        elif (here & moving).any():
            rows[f] = dict(points=int((here & moving).sum()), max_mm=mm(far[here].max()), mean_mm=mm(far[here & moving].mean()))
    out = dict(match='same mesh, checked' if exact else 'by surface', confidence=round(float(conf[in_region].mean()) if in_region.any() else 0., 2), features=rows)
    if not exact:
        out['noise_mm'] = mm(noise)
        out['warning'] = 'The meshes differ, so only a part of a small change may arrive. Compare before you accept'
    if moving.any():
        ids = np.flatnonzero(moving)
        stage.edit(dst, ids, move_by[ids]/kt)
    doubt = {names[i]: [round(float((~sure[lab==i]).mean()), 2), round(float(conf[lab==i].mean()), 2)]
             for i in range(len(names)) if names[i] in on-shut and (lab==i).any() and (~sure[lab==i]).mean()>.03}
    if doubt:
        out['uncertain_untouched'] = dict(share_and_confidence=doubt)
    used = kept & in_region & ~shut_here
    if used.any():
        out['kept_detail'] = {names[i]: dict(points=int((used & (lab==i)).sum()), max_mm=mm(np.linalg.norm((change-clean)[used & (lab==i)], axis=1).max()))
                              for i in np.unique(lab[used])}
    if known.any():
        own = np.linalg.norm(b-ground, axis=1)[known]
        out['kept_since_last_sync'] = dict(points=int((own>5e-5).sum()), max_mm=mm(own.max()))
    done = in_region & ~shut_here & (conf>=least)
    left = np.where(known[:, None], ground, NONE*kt)
    left[done] = (place-clean*(1-amount*soft[:, None]))[done]
    remember(stage, dst, left/kt)
    out.update(attached(stage, src, dst, se, te, given, wanted, locks, amount, lambda p: move(t, p*ks)/kt))
    if 'complexion' in wanted:
        out['complexion'] = 'not copied, materials are personal'
    out['never_copied'] = PERSONAL
    if d.get('clearance'):
        out['clearance'] = clearance(dict(head=dst.name, against=d['clearance']), stage)['clipping']
    return out


def mm(x):
    return float('%.3g'%(float(x)*1000))


def remember(stage, o, points):
    """Store the shared surface together with the change, and take it back with it."""
    name, before = o.name, stored(o)
    mark = core26.settings(o).get('synced')
    def do():
        h = core26.mesh(name)
        stored(h, points)
        core26.settings(h, dict(synced=dict(topology=core26.topology(h), points=int((points[:, 0]<NONE/2).sum()))))
    def undo():
        h = core26.mesh(name)
        if before is not None:
            stored(h, before)
        elif h.data.attributes.get(SHARED):
            h.data.attributes.remove(h.data.attributes[SHARED])
        core26.settings(h, dict(synced=mark))
    stage.also(do, undo)


def attached(stage, src, dst, se, te, given, wanted, locks, amount, across):
    """Eyes and teeth follow as rigid parts. A mesh shared by several objects is left alone: the object moves instead."""
    out = {}
    pairs = [('eyes', se, te), ('teeth', parts(src, 'teeth', given.get('source_teeth')), parts(dst, 'teeth', given.get('teeth')))]
    for what, a, b in pairs:
        if what not in wanted:
            continue
        if what in locks:
            out[what] = 'locked'; continue
        if not a or len(a)!=len(b):
            out[what] = 'not found on both'; continue
        most, how = 0., set()
        for x, y in zip(a, b):
            step = (across(centre(stage, x, src))-centre(stage, y, dst))*amount
            world = np.array(dst.matrix_world)[:3, :3]@step
            far = np.linalg.norm(world)
            if far<2e-5:
                continue
            most = max(most, far)
            if y.data.users>1:
                shift(stage, y, world); how.add('object moved, its mesh is shared')
            else:
                own = np.linalg.solve(np.array(y.matrix_world)[:3, :3], world)
                stage.edit(y, np.arange(len(y.data.vertices)), np.tile(own, (len(y.data.vertices), 1))); how.add('mesh moved')
        out[what] = dict(max_mm=mm(most), how=', '.join(sorted(how))) if most else 'already alike'
    if 'gaze' in wanted and 'gaze' not in locks and len(se)==len(te)==2:
        turns = []
        for x, y in zip(se, te):
            rel = lambda o, h: h.matrix_world.to_quaternion().inverted()@o.matrix_world.to_quaternion()
            turns.append(np.degrees(rel(x, src).rotation_difference(rel(y, dst)).angle))
        out['gaze'] = 'already alike' if max(turns)<.05 else '%.1f degrees apart, not changed'%max(turns)
    return out


def shift(stage, o, world):
    up = (rest(o)@o.matrix_basis.inverted()).to_3x3()
    step, name = up.inverted()@Vector(world), o.name
    def go(sign):
        def f():
            bpy.data.objects[name].location += sign*step
        return f
    stage.also(go(1), go(-1))


# ---------------------------------------------------------------- clearance

def weights(o):
    at, who, how = [], [], []
    for v in o.data.vertices:
        for g in v.groups:
            if g.weight>0:
                at.append(v.index); who.append(g.group); how.append(g.weight)
    return np.array(at, int), np.array(who, int), np.array(how, float)


def posed(stage, o, values, bones, cache):
    """World points with changed bones. `bones` maps a bone name to its matrix in the rig; None is the rest pose."""
    if o.name not in cache:
        cache[o.name] = weights(o)
    a = np.c_[stage.shape(o, values), np.ones(len(o.data.vertices))]
    base = np.array(o.matrix_world)
    mod = next((m for m in o.modifiers if m.type=='ARMATURE' and m.object and m.show_viewport), None)
    if not mod or bones is None or not mod.use_vertex_groups:
        return (a@base.T)[:, :3]
    rig = mod.object
    rw = np.array(rig.matrix_world)
    to = np.linalg.inv(rw)@base
    at, who, how = cache[o.name]
    out, total = np.zeros((len(a), 3)), np.zeros(len(a))
    for g in o.vertex_groups:
        b = rig.data.bones.get(g.name)
        on = who==g.index
        if not b or not b.use_deform or not on.any():
            continue
        m = rw@bones.get((rig.name, g.name), np.array(rig.pose.bones[g.name].matrix))@np.linalg.inv(np.array(b.matrix_local))@to
        out += np.stack([np.bincount(at[on], how[on]*(a[at[on]]@m[k]), len(a)) for k in range(3)], 1)
        total += np.bincount(at[on], how[on], len(a))
    loose = total<1e-6
    out[~loose] /= total[~loose][:, None]
    out[loose] = (a[loose]@base.T)[:, :3]
    return out


def head_bone(o):
    rig = rig_of(o)
    if not rig:
        return None, None
    at, who, how = weights(o)
    names = {g.index: g.name for g in o.vertex_groups if g.name in rig.data.bones}
    load = {names[g]: how[who==g].sum() for g in np.unique(who) if g in names}
    return rig, max(load, key=load.get) if load else None


def turned(rig, name, turn, axes):
    """Bone matrices with one bone turned about its own head, in head axes: x nods, y tilts, z looks sideways. Its children follow."""
    if name not in rig.pose.bones:
        raise ValueError('There is no bone named '+str(name))
    inv = np.linalg.inv(np.array(rig.matrix_world.to_3x3()))
    r = Matrix.Identity(3)
    for k, deg in enumerate(turn):
        r = Matrix.Rotation(np.radians(deg), 3, Vector((inv@axes[k]).tolist()).normalized())@r
    bone = rig.pose.bones[name]
    p = bone.matrix.translation
    m = np.array(Matrix.Translation(p)@r.to_4x4()@Matrix.Translation(-p))
    return {(rig.name, b.name): m@np.array(b.matrix) for b in (bone, *bone.children_recursive)}


def kind(o):
    n = o.name.lower()
    return next((k for w, k in (('earring', 'jewel'), ('stud', 'jewel'), ('hair pin', 'other'), ('hair', 'hair'), ('teeth', 'teeth'), ('eye', 'eye')) if w in n), 'other')


def clearance(d, stage):
    """Where things cut into this head, in several poses. Contacts that belong there are counted apart."""
    head = core26.mesh(d.get('head'), 'head')
    rig, bone = head_bone(head)
    a = stage.coords(head).astype(float)*size(head)
    m = marks(a, [centre(stage, o, head)*size(head) for o in parts(head, 'eye')])
    axes = core26.frame(head, '+Y' if m['forward']>0 else '-Y')[1]
    axes = np.array([np.cross(axes[1], axes[2]), axes[1], axes[2]])
    poses = [('rest', None), ('now', {})]
    if d.get('poses'):
        poses = [('%s %s'%(p.get('bone', bone), p.get('turn')), turned(rig, p.get('bone', bone), p.get('turn', [0, 0, 0]), axes)) for p in d['poses']]
    elif bone:
        poses += [(n, turned(rig, bone, t, axes)) for n, t in (('left 30', (0, 0, 30)), ('right 30', (0, 0, -30)), ('nod 20', (-20, 0, 0)))]
    values = d.get('expressions')
    against = [core26.mesh(n) for n in d.get('against') or []]
    if not against:
        against = parts(head, 'eye')+[o for o in bpy.context.scene.objects if o.type=='MESH' and o.visible_get() and rig and rig_of(o)==rig
                                     and o!=head and kind(o) in ('jewel', 'hair') and o.name.partition(' | ')[2]==head.name.partition(' | ')[2]]
    lab, unit, tri = regions(m), m['unit'], core26.triangles(head)
    names, cache = core26.REGIONS, {}
    clip, meant = {}, {}
    for title, bones in poses:
        skin = posed(stage, head, values, bones, cache)
        tree = BVHTree.FromPolygons(skin.tolist(), tri.tolist())
        low, high = skin.min(0), skin.max(0)
        for o in against:
            p, what = posed(stage, o, values if o.data.shape_keys else None, bones, cache), kind(o)
            deep, where = np.zeros(len(p)), np.zeros(len(p), int)
            if what=='eye':
                c, out = middle(p), axes[1]
                for i in np.flatnonzero((p-c)@out>.3*np.ptp(p[:, 0])/2):
                    ray = p[i]-c
                    far = np.linalg.norm(ray)
                    h, n, f, at = tree.ray_cast(c.tolist(), (ray/far).tolist(), far)
                    if h is not None and np.dot(n, ray)>0:
                        deep[i], where[i] = far-at, lab[tri[f, 0]]
                intended = np.zeros(len(p), bool)
            else:
                for i in np.flatnonzero(((p>low) & (p<high)).all(1)):
                    h, n, f, at = tree.find_nearest(p[i].tolist(), .03)
                    if h is not None and (p[i]-np.array(h))@np.array(n)<0:
                        deep[i], where[i] = at, lab[tri[f, 0]]
                region = np.array(names)[where]
                if what=='jewel' and (deep>0).any():     # a stud at the edge of the lobe may touch the jaw region: near the ear it still belongs there
                    ears = skin[np.isin(np.array(names)[lab], ['ear_l', 'ear_r'])]
                    close = [i for i in np.flatnonzero(deep>0) if len(ears) and np.linalg.norm(ears-p[i], axis=1).min()<.12*unit]
                    region[close] = 'ear_l'
                intended = dict(jewel=np.isin(region, ['ear_l', 'ear_r']) & (deep<.08*unit), teeth=region=='mouth',
                                hair=np.isin(region, ['back', 'forehead', 'neck', 'ear_l', 'ear_r', 'brows']) & (deep<.2*unit)).get(what, np.zeros(len(p), bool))
            for into, on in ((meant, (deep>5e-5) & intended), (clip, (deep>5e-5) & ~intended)):
                if on.any():
                    worst = into.get(o.name)
                    if not worst or deep[on].max()*1000>worst['deepest_mm']*1.02:
                        i = np.flatnonzero(on)[deep[on].argmax()]
                        into[o.name] = dict(points=int(on.sum()), deepest_mm=mm(deep[i]), region=names[where[i]], pose=title)
            if what=='eye':
                meant.setdefault(o.name, 'in its socket')
    return dict(poses=[t for t, _ in poses], checked=len(against), clipping=clip, intended=meant)


OPS = {'sync': sync, 'clearance': clearance}
READS = {'clearance'}
