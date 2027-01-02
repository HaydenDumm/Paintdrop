"""Broad crown guides, contiguous child tips and bounded multi-view outline fitting.

A silhouette gives an outer constraint, never the hairstyle inside it. The
artist still directs the part, the sweep, face framing and where to split.
"""
import numpy as np
from mathutils.bvhtree import BVHTree
from . import check27, hair26, strand26

smooth = strand26.smooth


def value(d, name, default, low=0., high=1.):
    try:
        x = float(d.get(name, default))
    except (TypeError, ValueError):
        raise ValueError('Expected a number for '+name) from None
    if not low <= x <= high:
        raise ValueError('%s must be between %g and %g' % (name, low, high))
    return x


def integer(d, name, default, low, high):
    x = value(d, name, default, low, high)
    if x != int(x):
        raise ValueError(name+' must be a whole number')
    return int(x)


def tuck(s, lock, amount):
    """Ease a temple guide over the upper rim and behind the measured ear."""
    if not amount:
        return
    axes = np.array([s.right, s.face, s.up])
    x, y, z = ((lock.x-s.centre)@axes.T/s.radius).T
    t = np.linspace(0., 1., len(x))
    delta = np.zeros_like(lock.x)
    for sign, points in check27.ear_points(s).items():
        ex, ey, ez = ((points-s.centre)@axes.T/s.radius).T
        x0, y0, z0 = np.median(ex), np.median(ey), np.percentile(ez, 95)
        margin = min(.27, .45*lock.settings['width']/s.radius)
        lo = np.percentile(ey, 5)-margin
        flank = smooth((sign*(x-x0)+.42)/.35)
        beside = smooth((.62-np.abs(y-y0))/.30)
        height = smooth((z0+.55-z)/.46)*smooth((z-ez.min()+.74)/.60)
        gate = flank*beside*height*smooth(t/.35)*amount
        pull = np.clip(y-lo, 0., .52)
        lift = np.exp(-((z-z0)/.35)**2)*.12
        delta += (lift[:, None]*s.up-pull[:, None]*s.face)*gate[:, None]
    if np.any(delta):
        for _ in range(3):
            delta[1:-1] = .5*delta[1:-1]+.25*(delta[:-2]+delta[2:])
        check27.bend(lock, delta*s.radius, s.solid)


def mass(s, i, count, part, fall, volume, forks):
    """A swept, overlapping sheet rooted on the actual skull, in its posed frame."""
    angle = (i+.5)*2*np.pi/count
    phase = (i+1)*2.399963
    density = 2*np.pi/count
    fringe = smooth((np.cos(angle)-.50)/.27)
    long = (1-fringe)*fall
    # Shorter fringe, an offset part and an irregular hem, without mirrored pairs.
    drop = long*(.94+.12*np.cos(phase)) - fringe*(.28+.13*np.sin(phase))
    n = int(np.clip(round(15+long*4), 15, 32))
    t = np.linspace(0., 1., n)
    arc = t*(np.pi*.5+drop)
    side = angle+.13*(1-t)+.085*np.sin(t*np.pi*1.4+phase)*t
    side += .20*fringe*smooth(t)
    horizon = np.minimum(arc, np.pi*.5)
    radial = np.sin(side)[:, None]*s.right+np.cos(side)[:, None]*s.face
    distance = np.sin(horizon)
    height = np.cos(horizon)-np.maximum(arc-np.pi*.5, 0.)
    lift = smooth(t/.25)*(.11+volume*.26+.02*np.cos(phase))
    lift += .04*np.sin(t*np.pi)*np.cos(phase)
    distance = distance*(1+lift)+.06*smooth((t-.78)/.22)
    height *= 1+lift*smooth(height)
    path = radial*distance[:, None]+s.up*height[:, None]
    path += s.right*(part*(1-smooth(t/.85)))[:, None]
    path += s.face*(.04*(1-t))[:, None]
    ray = strand26.unit(path[0]+.085*radial[0])
    hit = s.hit(s.centre+3*s.radius*ray, -ray)
    if not hit:
        raise ValueError('No scalp under the proposed part. Choose the head mesh')
    root, normal = hit
    x = s.centre+path*s.radius
    x += (root-x[0])*(1-smooth(t/.44))[:, None]
    settings = hair26.options('layered mass', dict(
        length=s.radius*(np.pi*.5+drop), points=n,
        width=s.radius*density*(1.63+.1*np.cos(phase)), thickness=s.radius*.09,
        bulb=.18, taper=.23, tip=.24+.05*np.sin(phase), gap=.014*s.radius,
        forks=forks, split=.58+.075*np.sin(phase), sweep=.56*np.sign(np.sin(phase))))
    x = s.solid.push(x, strand26.clearance(settings, n))
    for _ in range(2):
        x[1:-1] = .5*x[1:-1]+.25*(x[:-2]+x[2:])
    x = s.solid.push(x, strand26.clearance(settings, n))
    x[0] = root
    settings['length'] = float(np.linalg.norm(np.diff(x, axis=0), axis=1).sum())
    return strand26.Lock(root, normal, x, settings=settings)


def lining(s, phi, fall):
    """Shallow meridian sheets under the visible fan, from hairline to nape."""
    t = np.linspace(0., 1., 16)
    # Azimuth relative to the crown, pitched from the brow to the neck.
    width = np.cos(phi)
    beta = .91-t*2.66
    axis = np.sin(phi)*s.right + width*(np.sin(beta)[:,None]*s.face+np.cos(beta)[:,None]*s.up)
    hit = s.hit(s.centre+3*s.radius*axis[0], -axis[0])
    if not hit:
        raise ValueError('The mesh is missing a scalp under the hairline')
    root, normal = hit
    path = axis*1.048
    extension = smooth((t-.62)/.38)
    extension *= .94+.072*np.sin(phi*10+.64)+.048*np.sin(phi*4.3)
    path -= extension[:, None]*s.up*min(.76, fall*.78)
    path -= extension[:, None]*s.face*(.12*abs(np.sin(phi)))
    x = s.centre+s.radius*path
    x += (root-x[0])*(1-smooth(t/.30))[:, None]
    settings = hair26.options('back sheet', dict(
        length=s.radius*(width*2.66+min(.76, fall*.78)), points=len(x),
        width=s.radius*(.46-.06*abs(phi/1.18)**4), thickness=s.radius*.046, sides=6, clump=0.,
        rounded=1.,
        gap=.008*s.radius, bulb=.32, taper=.10, tip=.19))
    distance = strand26.clearance(settings, len(t))
    for _ in range(3):
        x = s.solid.push(x, distance)
        x[1:-1] = .5*x[1:-1]+.25*(x[:-2]+x[2:])
    x = s.solid.push(x, distance)
    x[0] = root
    settings['length'] = float(np.linalg.norm(np.diff(x, axis=0), axis=1).sum())
    return strand26.Lock(root, normal, x, settings=settings)


def masks(s, d, stage):
    if d.get('fit') == 0:
        return {}
    views = check27.references(s, d, stage)
    skin = views['front'].skin if 'front' in views else []
    result = {}
    for name, view in views.items():
        mask, step = check27.mask_of(view, d, skin)
        if mask.sum()<16 or mask.mean()>.85:
            raise ValueError('Cannot isolate the hair in '+name+'. Check alignment or give hair and avoid swatches')
        result[name] = (view, mask, step)
    return result


def overlap(hair, targets):
    geom = check27.geometry(hair, {k: hair.lock(k) for k in hair.rows})
    scores = {}
    for key, (view, mask, step) in targets.items():
        visible = check27.render(hair.scalp, geom, view, step)[0] > 0
        scores[key] = round(100.*float((visible & mask).sum())/max(1, (visible | mask).sum()), 2)
    return scores


def outline(s, lock, targets):
    """Probe the edge of each drawing on rays through the guide, in pixels.

    A guide visible against the face is an interior detail. Only near-tangent
    rays may pull. Ignore distant islands such as highlights and jewellery.
    """
    delta = np.zeros_like(lock.x)
    weight = np.zeros(len(delta))
    t = np.linspace(0, 1, len(delta))
    rel = (lock.x-s.centre)/s.radius
    probes = np.linspace(-.34, .48, 59)
    for view, mask, step in targets.values():
        depth = rel@view.to
        normal = strand26.unit(rel-depth[:, None]*view.to)
        ray = lock.x[:, None]+normal[:, None]*s.radius*probes[None,:,None]
        xy = np.floor(view.project(ray.reshape(-1, 3))/step).astype(int)
        x, y = xy.T
        inside = (x>=0)&(x<mask.shape[1])&(y>=0)&(y<mask.shape[0])
        on = np.zeros_like(inside)
        on[inside] = mask[y[inside], x[inside]]
        on = on.reshape(len(t), -1)
        run = on[:, :-2]&on[:, 1:-1]&on[:, 2:]
        outer = len(probes)-2-run[:, ::-1].argmax(axis=1)
        move = probes[outer]-.05
        trust = (run.any(1)&~on[:, -1])*smooth((.67-abs(depth))/.48)
        delta += normal*(trust*move)[:, None]
        weight += trust
    delta /= np.maximum(1., weight)[:, None]
    for _ in range(3):
        delta[1:-1] = .5*delta[1:-1]+.25*(delta[:-2]+delta[2:])
    cap = np.maximum(1., np.linalg.norm(delta, axis=1)/.24)
    return s.radius*delta*(smooth(t/.28)/cap)[:, None]


def fit(hair, names, targets, amount):
    """Keep a fit only when projected overlap improves without sacrificing a view."""
    if not targets or not amount:
        return {}
    before = overlap(hair, targets)
    saved = {name: hair.rows[name] for name in names}
    risks = {name: faults(hair.scalp, hair.lock(name)) for name in names}
    shifts = {name: outline(hair.scalp, hair.lock(name), targets) for name in names}
    for factor in (amount, amount*.45):
        for name in names:
            lock = hair.lock(name)
            check27.bend(lock, shifts[name]*factor, hair.scalp.solid)
            crossed, cut = faults(hair.scalp, lock)
            if crossed <= risks[name][0] and cut <= max(.05, risks[name][1]):
                hair.keep(name, lock)
        after = overlap(hair, targets)
        if sum(after.values()) > sum(before.values()) and all(after[k]>=before[k] for k in before):
            return dict(before=before, after=after, fit=factor)
        hair.rows.update(saved)
    return dict(before=before, after=before, fit=0., note='Kept original outline')


def inspect(vertices, faces, owners):
    """Non-adjacent crossings within each lock. Ignore neighbouring sheet overlaps."""
    owner = owners[faces[:, 0]]
    ids = np.flatnonzero(owner>0)
    if not len(ids):
        return []
    order = ids[np.argsort(owner[ids])]
    problems = []
    for group in np.split(order, np.flatnonzero(np.diff(owner[order]))+1):
        group_faces = faces[group]
        verts, local = np.unique(group_faces, return_inverse=True)
        tri = local.reshape(-1, 3)
        tree = BVHTree.FromPolygons(vertices[verts].tolist(), tri.tolist(), all_triangles=True)
        pairs = np.asarray(tree.overlap(tree), dtype=int).reshape(-1, 2)
        a, b = pairs[pairs[:,0]<pairs[:,1]].T
        adjacent = (tri[a,:,None]==tri[b,None,:]).any(axis=(1,2))
        if not adjacent.all():
            problems.append(int(owner[group[0]]))
    return problems


def faults(s, lock):
    b = strand26.build(lock, s.solid)
    ids = np.ones(len(b['verts']), dtype=int)
    cuts = check27.cuts(s, b['verts'], b['tris'], ids, b['along'], {})[0]
    return bool(inspect(b['verts'], b['tris'], ids)), cuts.get(1, 0.)


def clear(s, lock):
    """Try short detours around the ear. Keep the first genuinely clean pass.

    The voxel field used during combing can miss a thin ear between vertices.
    Check this lock's actual triangles against the scalp before accepting it.
    """
    crossed, cut = faults(s, lock)
    if not crossed and cut <= .05:
        return lock
    x, _, z = ((lock.x-s.centre)@np.array([s.right, s.face, s.up]).T/s.radius).T
    side = np.sign(x[-1])*s.right
    near = smooth((.95-z)/.86)*smooth((abs(x)-.32)/.49)
    original = lock.to_dict()
    for width, lateral, back in ((1., .04, .12), (1., .12, 0.), (.9, .07, .18), (.84, .16, 0.), (.76, 0., 0.)):
        candidate = strand26.Lock.from_dict(original)
        candidate.settings['width'] *= width
        motion = (lateral*side-back*s.face)*s.radius
        check27.bend(candidate, near[:, None]*motion, s.solid)
        crossed, cut = faults(s, candidate)
        if not crossed and cut <= .05:
            return candidate
    return lock


def finish(d, stage, hair, names, targets):
    result = fit(hair, names, targets, value(d, 'fit', .75))
    s = hair.scalp
    geometry = check27.geometry(hair, {k: hair.lock(k) for k in hair.rows})
    v, f, ids, along = geometry
    cuts = check27.cuts(s, v, f, ids, along, {})[0]
    result.update(locks=[hair.rows[n]['n'] for n in names], triangles=int((ids[f[:,0]]>0).sum()),
                  deepest_mm=round(max(cuts.values(), default=0.), 2), crossings=inspect(v, f, ids))
    hair.commit(stage)
    return result


def hair_crown(d, stage):
    hair = hair26.studio(d, stage)
    if hair.rows:
        raise ValueError('This head already has guides. Use hair_layers to keep the existing style')
    count = integer(d, 'count', 15, 10, 32)
    forks = integer(d, 'forks', 1, 0, 2)
    part = value(d, 'part', -.12, -.38, .38)
    fall = value(d, 'fall', 1., .2, 3.)
    volume = value(d, 'volume', .38)
    tuck_amount = value(d, 'tuck', .8)
    targets = masks(hair.scalp, d, stage)
    names = []
    for i in range(count):
        lock = mass(hair.scalp, i, count, part, fall, volume, forks)
        tuck(hair.scalp, lock, tuck_amount)
        lock = clear(hair.scalp, lock)
        name, number = hair.new_name()
        region = ('bangs' if np.cos((i+.5)*2*np.pi/count)>.52 else
                  'back' if np.cos((i+.5)*2*np.pi/count)<-.48 else 'sides')
        hair.keep(name, lock, n=number, preset='layered mass', keep_clear=[], material=d.get('material'),
                  crown=True, region=region)
        names.append(name)
    support = []
    for phi in np.linspace(-1.18, 1.18, 9):
        lock = clear(hair.scalp, lining(hair.scalp, phi, fall))
        name, number = hair.new_name()
        hair.keep(name, lock, n=number, preset='back sheet', keep_clear=[], material=d.get('material'),
                  lining=True, cover=True)
        support.append(number)
    return dict(finish(d, stage, hair, names, targets), lining=support)


def hair_layers(d, stage):
    hair = hair26.studio(d, stage)
    chosen = list(dict.fromkeys(hair.pick(d.get('locks'))))
    names = []
    forks = integer(d, 'forks', 1, 0, 2)
    thin = value(d, 'flatten', .64)
    tuck_amount = value(d, 'tuck', .55)
    targets = masks(hair.scalp, d, stage)
    for name in chosen:
        lock = hair.lock(name)
        s = lock.settings
        if lock.frozen or s['braid']>.5 or hair.rows[name].get('cover'):
            continue
        s['forks'] = forks
        s['split'] = value(d, 'split', s['split'], .35, .76)
        s['sweep'] = value(d, 'sweep', s['sweep'], -1., 1.)
        if forks:
            s['sides'] = max(8, s['sides'])
            s['points'] = max(9, s['points'])
        s['thickness'] -= thin*max(0., s['thickness']-.145*s['width'])
        s['clump'] *= 1.-thin
        tuck(hair.scalp, lock, tuck_amount)
        if tuck_amount and not lock.pins:
            lock = clear(hair.scalp, lock)
        hair.keep(name, lock)
        names.append(name)
    if not names:
        raise ValueError('Select at least one unfrozen guide without a braid or scalp filler')
    result = finish(d, stage, hair, names, targets)
    return dict(result, skipped=len(chosen)-len(names))


OPS = dict(hair_crown=hair_crown, hair_layers=hair_layers)
READS = set()
