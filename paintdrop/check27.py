"""Hair Studio accuracy. Work in the posed head's frame. Left and right as seen from the front."""
import bpy
import numpy as np

from . import core26, hair26, hair27, marks26, projection, strand26

SIDES = {-1: 'left', 1: 'right'}
smooth = strand26.smooth


class EarMeasurements(marks26.Face):
    """Skip the jaw, lip, pupil and nose searches during a hair check."""
    def measure(self):
        self.ears = {}
        self.ear('l', -1)
        self.ear('r', 1)


def ear_points(s):
    """World vertices of protruding ears. A missing ear has no measurement."""
    if not hasattr(s, '_ear_points'):
        try:
            ears = EarMeasurements(s.stage, s.head).ears
        except ValueError:
            ears = {}
        s._ear_points = {}
        for ids in ears.values():
            p = s.v[ids]
            sign = 1 if (p.mean(0)-s.centre)@s.right>0 else -1
            s._ear_points[sign] = p
    return s._ear_points


def bend(lock, delta, collider):
    """A guide edit keeps its root, pinned points and the difference between rest and fall."""
    delta[0] = 0
    for i in lock.pins:
        delta[i] = 0
    x = collider.push(lock.x+delta, strand26.clearance(lock.settings, len(lock.x)))
    x[0] = lock.root
    for i in lock.pins:
        x[i] = lock.x[i]
    lock.guide += x-lock.x
    lock.x = x
    lock.settings['length'] = float(np.linalg.norm(np.diff(lock.guide, axis=0), axis=1).sum())


def vary_twin(hair, name, other, variation=None):
    """Stagger the fall and sweep the outline back. Stable per pair, including later slider edits."""
    row, s = hair.rows[name], hair.scalp
    if variation is None:
        variation = row.get('variation', 0.)
    if not 0<=float(variation)<=1:
        raise ValueError('Mirror variation goes from 0 (exact) to 1')
    variation = float(variation)
    if variation:
        twin = hair.rows.get(row.get('twin'), {})
        number = min(row['n'], twin.get('n', row['n']))
        phase = number*2.399963
        sign = -1 if number!=row['n'] else 1
        t = np.linspace(0, 1, len(other.x))
        side = np.sign((other.root-s.centre)@s.right)
        later = s.up*np.sin(phase)*.10-s.face*(.08+.035*np.cos(phase))
        inward = s.right*side*(.06+.035*np.sin(phase*2))
        size = float(variation)*min(s.radius, other.settings['length']*.5)
        delta = smooth((t-.08)/.92)[:, None]*later-np.sin(t*np.pi)[:, None]*inward
        bend(other, delta*(size*sign), s.solid)
    return variation


def mirror_faults(s, paths, ids):
    """Recognise repeated mirrored paths even on older locks without linked twin names."""
    middle = s.middle()
    opposite = paths-2*((paths-middle)@s.right)[..., None]*s.right
    r = s.radius
    left = np.flatnonzero((paths[:, 0]-middle)@s.right<-.12*r)
    right = np.flatnonzero((paths[:, 0]-middle)@s.right>.12*r)
    found = dict(mirror=[], fishbone=[], horns=[])
    for i in left:
        near = right[np.linalg.norm(paths[right, 0]-opposite[i, 0], axis=1)<.045*r]
        if not len(near):
            continue
        miss = np.linalg.norm(paths[near, 4:]-opposite[i, 4:], axis=2).mean(1)
        if miss.min()>.035*r:
            continue
        j = near[miss.argmin()]
        pair = [int(ids[i]), int(ids[j])]
        found['mirror'] += pair
        x = paths[i]-s.centre
        if ((np.abs(x@s.right)<.20*r)&(x@s.face<-.65*r)).any():
            found['fishbone'] += pair
        if (np.abs(x@s.right)>1.14*r).any() and np.ptp(x@s.face)<.55*r:
            found['horns'] += pair
    return [dict(kind=k, locks=sorted(set(v))) for k, v in found.items() if len(v)>=4 or (k=='horns' and v)]


def references(s, d, stage):
    """Only registered pictures can give a scale. Loading a file into Blender would change a read-only scene."""
    refs = d.get('pictures') or d.get('picture') or []
    refs = [refs] if isinstance(refs, str) else list(refs)
    known = marks26.known(stage, s.head)
    if not refs and not known:
        return {}
    for key, mark in known.items():
        if (not refs or key in refs or mark['image'] in refs) and mark['image'] not in bpy.data.images:
            raise ValueError('Missing fitted picture: '+mark['image'])
    for name in refs:
        if name not in known and name not in bpy.data.objects and name not in bpy.data.images:
            raise ValueError('Use a picture empty or a drawing fitted by marks: '+str(name))
    views = {}
    for v in hair27.views_of(s, dict(pictures=refs), stage):
        if v.to is None:
            raise ValueError('Fit the picture with marks or hang it on an empty: '+v.name)
        axes = dict(front=s.face, back=-s.face, left=-s.right, right=s.right)
        key = max(axes, key=lambda k: axes[k]@v.to)
        if axes[key]@v.to<.7:
            raise ValueError('Use a front, side or back picture: '+v.name)
        if key not in views or axes[key]@v.to>axes[key]@views[key].to:
            views[key] = v
    return views


def mask_of(v, d, skin=()):
    """Hair outline at check resolution. Keep its boundary pixels, unlike a strip cut for painting."""
    step = max(1, -(-max(v.w, v.h)//256))
    a = v.a[::step, ::step]
    palette = [hair27.colour(k) for k in d.get('hair') or ()]
    avoid = [hair27.colour(k) for k in d.get('avoid') or ()]+v.ground
    if not palette:
        avoid += v.skin or list(skin)
    far = hair27.away(a, avoid)
    mask = (a[..., 3]>.5)&(far>.04)
    if palette:
        close = hair27.away(a, palette)
        mask &= (close<far)&(close<.20)
    return mask, step


def round_depth(s, lock):
    """On a front tracing, distance to the mid-plane falls off towards the temples."""
    q = lock.x-s.centre
    x, y, z = q@s.right, q@s.face, q@s.up
    r = s.radius
    side = np.clip(abs(x)/r, 0, 1)
    direction = 1 if np.mean(y[:4])>=0 else -1
    # Below the cheeks the hair hangs loose instead of turning in under the chin.
    depth = direction*np.sqrt(np.maximum(0, (r*1.06)**2-x*x-np.maximum(z, 0)**2))
    depth = .65*depth+.35*y
    flick = smooth((side-.78)/.22)*smooth(np.linspace(0, 1, len(y)))
    return depth-.18*r*flick


def side_depth(s, x, view, mask, trace, rounded):
    """Intersect the front point's depth line with a drawn profile stroke or visible strip of hair."""
    y = (x-s.centre)@s.face
    q = view.project(x)
    slope = (view.project(x+s.face*.001)-q)*1000
    horizontal = slope[:, 0]
    if (np.abs(horizontal)<view.scale*.4).any():
        raise ValueError('The profile picture must show the side of the head')
    if trace is not None:
        # Along the stroke, use the crossing at this height closest to the expected arc position.
        line = np.asarray(trace, float)
        if line.ndim!=2 or line.shape[1]!=2 or len(line)<2 or not np.isfinite(line).all() or line.min()<0 or line.max()>1:
            raise ValueError('A profile line needs at least two normalized [u, v] points')
        curve = hair27.even(line*[view.w, view.h], 300)
        distance = q[:, None]-curve
        cross = distance[..., 1]-distance[..., 0]*(slope[:, 1]/horizontal)[:, None]
        arc = np.linspace(0, 1, len(x))[:, None]-np.linspace(0, 1, len(curve))
        match = (np.abs(cross)+abs(arc)*view.scale*s.radius*.08).argmin(1)
        return y+(curve[match, 0]-q[:, 0])/horizontal, np.ones(len(y), bool)
    # Search the profile at fixed front X and height. Narrow strips locate a lock.
    # Broad masses only constrain the near and far edges, never pull everything to their middle.
    good, step = mask
    offsets = np.linspace(-s.radius*1.75, s.radius*1.75, 201)
    p = x[:, None]+(offsets[None]-y[:, None])[..., None]*s.face
    u, v = np.floor(view.project(p.reshape(-1, 3))/step).astype(int).T
    inside = (u>=0)&(u<good.shape[1])&(v>=0)&(v<len(good))
    inside[inside] = good[v[inside], u[inside]]
    result = y.copy()
    seen = np.zeros(len(y), bool)
    for i, row in enumerate(inside.reshape(len(x), -1)):
        if not row.any():
            continue
        a, b = np.flatnonzero(np.diff(np.r_[False, row, False])).reshape(-1, 2).T
        low, high = offsets[a], offsets[b-1]
        nearest = np.maximum(low, np.minimum(high, y[i]))
        j = np.abs(nearest-y[i]).argmin()
        if abs(nearest[j]-y[i])<.65*s.radius:
            if high[j]-low[j]<.42*s.radius:
                result[i] = (low[j]+high[j])/2
            else:
                pad = .05*s.radius
                result[i] = np.clip(rounded[i], low[j]+pad, high[j]-pad)
            seen[i] = True
    return result, seen


def hair_depth(d, stage):
    """Depth only. Use the already drawn front contours, plus optional explicit profile lines."""
    hair = hair26.studio(d, stage)
    s, chosen = hair.scalp, hair.pick(d.get('locks'))
    amount = float(d.get('amount', 1))
    if not 0<=amount<=1:
        raise ValueError('Depth amount goes from 0 to 1')
    lines = {}
    for one in d.get('lines') or []:
        if not isinstance(one, dict) or 'lock' not in one or 'outline' not in one:
            raise ValueError('Each line needs a lock and an outline')
        lines[hair.pick([one['lock']])[0]] = one
    if not chosen or not set(lines).issubset(chosen):
        raise ValueError('Select the locks to fit, including every lock with a line')
    refs = d.get('pictures') or []
    refs = [refs] if isinstance(refs, str) else list(refs)
    for line in lines.values():
        if line.get('picture') and line['picture'] not in refs:
            refs.append(line['picture'])
    views = references(s, dict(d, pictures=refs), stage)
    skin = views['front'].skin if 'front' in views else []
    masks = {k: mask_of(v, d, skin) for k, v in views.items() if k in SIDES.values()}
    visible = {}
    if masks and set(chosen)-set(lines):
        geom = geometry(hair, {n: hair.lock(n) for n in hair.rows})
        for key in ['front', *masks]:
            view = views.get(key)
            step = max(1, -(-max(view.w, view.h)//256)) if view else 1
            visible[key] = set(np.unique(render(s, geom, view, step)[0]))
    profiled, rounded, frozen = [], [], []
    for name in chosen:
        lock, number = hair.lock(name), hair.rows[name]['n']
        if lock.frozen:
            frozen.append(number)
            continue
        y = (lock.x-s.centre)@s.face
        desired = round_depth(s, lock)
        side = 'left' if (lock.x.mean(0)-s.centre)@s.right<0 else 'right'
        line = lines.get(name)
        if line:
            ref = line.get('picture')
            if ref:
                side = next((k for k in masks if ref in (k, 'profile', views[k].name, getattr(views[k].empty, 'name', None))), None)
            elif side not in masks and len(masks)==1:
                side = next(iter(masks))
            if side not in masks or 'outline' not in line:
                raise ValueError('Give a profile drawing and outline for lock %s'%number)
        used = False
        if not line:
            # A silhouette on the far side sometimes remains visible past the edge of the head.
            side = next((k for k in [side, *masks] if k in masks and number in visible[k] and number in visible['front']), None)
        if side in masks:
            depths, seen = side_depth(s, lock.x, views[side], masks[side], line['outline'] if line else None, desired)
            used = bool(seen[1:].any())
            desired[seen] = depths[seen]
        (profiled if used else rounded).append(number)
        for _ in range(3):
            desired[1:-1] = .25*(desired[:-2]+2*desired[1:-1]+desired[2:])
        ramp = smooth(np.linspace(0, 1, len(y))/.32)
        if amount:
            collider = hair.collider(but=[name], clear=hair.rows[name].get('keep_clear'))
            bend(lock, ((desired-y)*ramp*amount)[:, None]*s.face, collider)
            hair.keep(name, lock, dirty=True)
    hair.commit(stage)
    return dict(profile=profiled, rounded=rounded, frozen=frozen)


def geometry(hair, locks):
    """Read the actual meshes. Rebuild from guides only for pending edits in a multi-step preview."""
    s = hair.scalp
    points, faces, owner, along = [s.v], [s.t], [np.zeros(len(s.v), int)], [np.zeros(len(s.v))]
    offset = len(s.v)
    for name, lock in locks.items():
        o = bpy.data.objects.get(name)
        if o and 'root_to_tip' in o.data.color_attributes and hair26.row_of(o)==hair.rows[name]:
            v = hair26.turn(np.array(o.matrix_world), core26.read(o.data.vertices))
            f = core26.triangles(o)
            a = core26.read(o.data.color_attributes['root_to_tip'].data, 'color', 4)[:, 0]
        else:
            b = strand26.build(lock, s.solid)
            v, f, a = b['verts'], b['tris'], b['along']
        points.append(v)
        faces.append(f+offset)
        owner.append(np.full(len(v), hair.rows[name]['n'], int))
        along.append(a*lock.settings['length'])
        offset += len(v)
    return tuple(np.concatenate(k) for k in (points, faces, owner, along))


def cuts(s, vertices, tris, owner, along, ears):
    """Exact BVH depth on the exposed shaft, including triangle centres. The buried root is intentional."""
    free = along>1e-6   # only the anchor ring itself is deliberately pushed into the scalp
    t = tris[free[tris].all(1)]
    samples = np.concatenate([vertices[free], vertices[t].mean(1)])
    ids = np.r_[owner[free], owner[t[:, 0]]]
    depths, by_ear = {}, {sign: {} for sign in ears}
    if not len(samples):
        return depths, by_ear
    # Only points near or inside the collision grid's surface need the (slower) exact test.
    near = s.solid.distance(samples)[0]<.003
    for number, p in zip(ids[near], samples[near]):
        q, n, _, d = s.tree.find_nearest(p.tolist())
        if d<=.00001 or (p-q)@n>=0:
            continue
        ray = hair26.unit(p-s.centre)
        exit_normal = s.tree.ray_cast(p.tolist(), ray.tolist())[1]
        if exit_normal is None or np.dot(exit_normal, ray)<=0:
            continue
        depths[int(number)] = max(depths.get(number, 0), 1000*d)
        for sign, points in ears.items():
            if np.linalg.norm(points-q, axis=1).min()<s.radius*.075:
                row = by_ear[sign]
                row[int(number)] = max(row.get(number, 0), 1000*d)
    return depths, by_ear


def ears_of(s, ears, paths, ids, cuts_by_ear, faults):
    out = dict(left=None, right=None)
    for sign, e in ears.items():
        side = SIDES[sign]
        axes = np.array([s.right*sign, s.face, s.up])
        a = (e-s.centre)@axes.T
        x, y, z = ((paths-s.centre)@axes.T).transpose(2, 0, 1)
        low, high = a.min(0), a.max(0)
        r = s.radius
        beside = (x>low[0]-.15*r)&(x<high[0]+.4*r)
        over = beside&(z>=high[2]-.04*r)&(z<high[2]+.28*r)&(y>low[1]-.15*r)&(y<high[1]+.15*r)
        behind = beside&(z<high[2]-.12*r)&(z>low[2])&(y<low[1])&(y>low[1]-.48*r)
        # A crown lock above and an unrelated lock behind are not a tuck.
        tucked = (behind & np.maximum.accumulate(over, axis=1)).any(1)
        cut = cuts_by_ear[sign]
        out[side] = dict(over=bool(over.any()), behind=bool(tucked.any()), cut_mm=round(max(cut.values(), default=0.), 2))
        if not tucked.any():
            target = [(high[0]+low[0])/2, low[1], high[2]]
            near = np.linalg.norm((paths-s.centre)@axes.T-target, axis=2).min(1)
            faults.append(dict(kind='ear_'+side+('_behind' if over.any() else '_over'), locks=ids[near.argsort()[:3]].tolist()))
        if cut:
            faults.append(dict(kind='ear_'+side+'_cut', locks=sorted(cut, key=cut.get, reverse=True)))
    return out


def render(s, geometry, v=None, step=1):
    """Nearest surface id for each pixel. -1 background, 0 skin, positive lock number."""
    verts, faces, owner, _ = geometry
    if v is None:
        size = 256
        xy = (verts-s.centre)@np.array([s.right, -s.up]).T
        extent = np.ptp(xy, axis=0)
        scale = (size-8)/extent.max()
        centre = (size-extent*scale)*.5-xy.min(0)*scale
        pixels, shape, to = xy*scale+centre, (size, size), s.face
    else:
        shape = (-(-v.h//step), -(-v.w//step))
        to, scale = v.to, v.scale/step
        pixels = v.project(verts)/step
        centre = v.project(s.centre[None])[0]/step
    depth = (verts-s.centre)@to
    z = np.full(shape, -np.inf)
    visible = np.full(shape, -1, int)
    skin = np.zeros(shape, bool)
    tri = (pixels[faces]-.5).astype(np.float32)
    # Closed locks and the outside of the head face the camera clockwise in y-down pixels.
    a, b, c = tri.transpose(1, 0, 2)
    toward = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1]) < (b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])
    faces = faces[toward]
    for j, x, y, w in projection._samples(tri[toward], shape[1], 0, shape[0]):
        d = (depth[faces[j]]*w).sum(1)
        ids = owner[faces[j, 0]]
        scalp = ids==0
        skin[y[scalp], x[scalp]] = True
        np.maximum.at(z, (y, x), d)
        near = d>=z[y, x]
        visible[y[near], x[near]] = ids[near]
    return visible, skin, centre, scale


def width(mask):
    """Median span in the lower fifth relative to the widest scan line, insensitive to a single long tip."""
    rows = np.flatnonzero(mask.any(1))
    if not len(rows):
        return None, None
    w = mask.shape[1]-mask.argmax(1)-mask[:, ::-1].argmax(1)
    bottom = rows[int(.8*len(rows)):]
    row = bottom[np.argsort(w[bottom])[len(bottom)//2]]
    return round(float(100*w[row]/w[rows].max()), 1), int(row)


def gaps(mask, skin, centre, scale, radius):
    """Largest horizontal span of uncovered temple skin in the band above the brow."""
    x = (np.arange(mask.shape[1])+.5-centre[0])/(scale*radius)
    y = (centre[1]-np.arange(len(mask))-.5)/(scale*radius)
    result, places = {}, {}
    for sign, side in SIDES.items():
        band = (x*sign>.35)&(x*sign<.95)
        worst = 0
        for row in np.flatnonzero((y>.06)&(y<.46)):
            bare = (~mask[row])&skin[row]&band
            runs = np.flatnonzero(np.diff(np.r_[False, bare, False])).reshape(-1, 2)
            for a, b in runs:
                if b-a>worst:
                    worst, places[side] = b-a, (row, (a+b)//2)
        result[side] = round(float(1000*worst/scale), 2)
    return result, places


def nearest(visible, y, x, count=3):
    """Lock ids on both sides of a gap, weighted by distance to the missing pixels."""
    i, j = np.nonzero(visible>0)
    order = ((i-y)**2+(j-x)**2).argsort()
    numbers = visible[i[order], j[order]]
    return numbers[np.sort(np.unique(numbers, return_index=True)[1])[:count]].tolist()


def compare(s, geom, views, d, faults):
    overlap = dict(front=None, left=None, right=None, back=None)
    report = dict(overlap_percent=overlap, drawing_gap_mm=dict(left=None, right=None), drawing_bottom_percent=None)
    tones = views['front'].skin if 'front' in views else []
    for key in overlap:
        v = views.get(key)
        if v is None and key!='front':
            continue
        ref, step = mask_of(v, d, tones) if v else (None, 1)
        visible, skin, centre, scale = render(s, geom, v, step)
        mask = visible>0
        if ref is not None:
            union = int((ref|mask).sum())
            overlap[key] = round(float(100*(ref&mask).sum()/max(union, 1)), 1)
            if overlap[key]<90:
                extra, n = np.unique(visible[mask&~ref], return_counts=True)
                locks = extra[n.argsort()[::-1][:6]].tolist()
                if (ref&~mask).any():
                    y, x = np.nonzero(ref&~mask)
                    locks += nearest(visible, y.mean(), x.mean())
                faults.append(dict(kind='outline_'+key, locks=list(dict.fromkeys(locks)) or np.unique(geom[2][geom[2]>0]).tolist()))
        if key!='front':
            continue
        report['forehead_gap_mm'], where = gaps(mask, skin, centre, scale, s.radius)
        report['bottom_width_percent'], row = width(mask)
        if ref is not None:
            report['drawing_gap_mm'] = gaps(ref, skin, centre, scale, s.radius)[0]
            report['drawing_bottom_percent'] = width(ref)[0]
            for side, (y, x) in where.items():
                if report['forehead_gap_mm'][side]>report['drawing_gap_mm'][side]:
                    candidates = nearest(visible, y, x) or np.unique(geom[2][geom[2]>0]).tolist()
                    faults.append(dict(kind='forehead_'+side, locks=candidates))
        if row is not None and report['bottom_width_percent']>(report['drawing_bottom_percent'] or 87)+8:
            columns = np.flatnonzero(mask[row])
            faults.append(dict(kind='bottom_flare', locks=np.unique(visible[row, columns[[0, -1]]]).tolist()))
    return report


def hair_check(d, stage):
    """One read-only report for a posed or staged hairstyle. Unmeasurable values stay null."""
    hair = hair26.studio(d, stage)
    if not hair.rows:
        raise ValueError('Place locks before checking hair')
    s = hair.scalp
    views = references(s, d, stage)
    locks = {n: hair.lock(n) for n in hair.rows}
    ids = np.array([hair.rows[n]['n'] for n in locks])
    paths = np.stack([strand26.resample(l.x, 32) for l in locks.values()])
    geom = geometry(hair, locks)
    ears = ear_points(s)
    depths, ear_cuts = cuts(s, *geom, ears)
    faults = []
    if depths:
        faults.append(dict(kind='head_cut', locks=sorted(depths, key=depths.get, reverse=True)))
    covered = None
    try:
        points, _, hit = hair27.scalp_state(hair)
    except ValueError as exc:
        if 'four locks' not in str(exc) and 'surround any scalp' not in str(exc):
            raise
    else:
        bare = hair27.bare(hit)
        covered = round(float(100*(1-bare.mean())), 1)
        if bare.any():
            p = points[bare]
            worst = p[hair27.crowd(p, s.radius*.20).argmax()]
            close = np.linalg.norm(paths[:, 0]-worst, axis=1).argsort()[:4]
            faults.append(dict(kind='scalp', locks=ids[close].tolist()))
    report = dict(covered_percent=covered, deepest_mm=round(max(depths.values(), default=0.), 2))
    from .hair29 import inspect
    crossings = inspect(*geom[:3])
    if crossings:
        faults.append(dict(kind='self_intersection', locks=crossings))
    report['ears'] = ears_of(s, ears, paths, ids, ear_cuts, faults)
    visible = np.array([not hair.rows[n].get('lining') for n in locks])
    faults.extend(mirror_faults(s, paths[visible], ids[visible]))
    report.update(compare(s, geom, views, d, faults))
    report['faults'] = faults
    return report


OPS = dict(hair_check=hair_check, hair_depth=hair_depth)
READS = {'hair_check'}
