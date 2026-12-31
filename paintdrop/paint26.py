"""Mirror for face painting. It works on the surface of the head at rest, so UV islands, a turned head or a second persona do not matter."""
import time
import zlib

import bpy
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import EnumProperty
from mathutils import kdtree
from mathutils.bvhtree import BVHTree

from . import core26, facepaint as fp

STEP = 1/255
KEEP = 24
_maps = {}
_live = {}
_try = {}


# ---------------------------------------------------------------- surface

def surface(o, mat):
    """Triangles of the painted material: corner vertices, paint UVs, rest coordinates."""
    m = o.data
    m.calc_loop_triangles()
    n = len(m.loop_triangles)
    loops, slots = np.empty(n*3, np.int32), np.empty(n, np.int32)
    m.loop_triangles.foreach_get('loops', loops)
    m.loop_triangles.foreach_get('material_index', slots)
    uv = np.empty(len(m.loops)*2, np.float32)
    m.uv_layers[mat[fp.TAG]].data.foreach_get('uv', uv)
    of = np.empty(len(m.loops), np.int32)
    m.loops.foreach_get('vertex_index', of)
    on = np.isin(slots, [i for i, s in enumerate(o.material_slots) if s.material==mat])
    loops = loops.reshape(-1, 3)[on]
    return of[loops], uv.reshape(-1, 2)[loops], core26.read(core26.block_of(o)).astype(np.float64)


def plane(co, used):
    """Middle plane (unit normal, offset) in own space: the plane that lays the surface best onto itself."""
    p = co[np.unique(used)]
    p = p[::max(1, len(p)//2500)]
    tree = kdtree.KDTree(len(p))
    for i, q in enumerate(p):
        tree.insert(q, i)
    tree.balance()
    n = np.array([1., 0, 0])
    if np.percentile([tree.find(q)[2] for q in p*[-1, 1, 1]], 60)<1e-3*np.ptp(p[:, 0]):
        return n, 0.
    c = (p[:, 0].min()+p[:, 0].max())/2
    for _ in range(12):
        side = p@n-c
        found = [tree.find(q) for q in p-2*side[:, None]*n]
        hit, dist = p[[f[1] for f in found]], np.array([f[2] for f in found])
        ok = dist<=np.percentile(dist, 60)
        gap, mid = (p-hit)[ok], (p+hit)[ok]/2
        far = np.abs(gap@n)>1e-3*np.ptp(p[:, 0])
        if far.any():
            v = np.linalg.eigh(gap[far].T@gap[far])[1][:, -1]
            n = v*np.sign(v[0] or 1)
        c, was = np.median(mid@n), c
        if abs(c-was)<1e-8:
            break
    return n, float(c)


def cover(uv, size):
    """Texels under the triangles, row by row: flat texel index, triangle, two barycentric weights."""
    p = uv.astype(np.float64)*size-.5
    a, b, c = p[:, 0], p[:, 1], p[:, 2]
    det = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1])-(c[:, 0]-a[:, 0])*(b[:, 1]-a[:, 1])
    good = np.abs(det)>1e-9
    det = np.where(good, det, 1.)
    w = np.empty((len(p), 3, 3))
    w[:, 1, 0], w[:, 1, 1] = (c[:, 1]-a[:, 1])/det, -(c[:, 0]-a[:, 0])/det
    w[:, 2, 0], w[:, 2, 1] = -(b[:, 1]-a[:, 1])/det, (b[:, 0]-a[:, 0])/det
    for k in (1, 2):
        w[:, k, 2] = -(w[:, k, 0]*a[:, 0]+w[:, k, 1]*a[:, 1])
    w[:, 0] = -w[:, 1]-w[:, 2]
    w[:, 0, 2] += 1
    lo = np.clip(np.ceil(p[:, :, 1].min(1)), 0, size-1).astype(int)
    hi = np.clip(np.floor(p[:, :, 1].max(1)), -1, size-1).astype(int)
    rows = np.where(good, np.maximum(hi-lo+1, 0), 0)
    t = np.repeat(np.arange(len(p)), rows)
    y = lo[t]+np.arange(len(t))-np.repeat(np.cumsum(rows)-rows, rows)
    left, right = np.zeros(len(t)), np.full(len(t), size-1.)
    for k in range(3):
        g, h = w[t, k, 0], w[t, k, 1]*y+w[t, k, 2]+1e-6
        with np.errstate(divide='ignore', invalid='ignore'):
            x = -h/g
        left = np.where(g>1e-12, np.maximum(left, x), left)
        right = np.where(g<-1e-12, np.minimum(right, x), right)
        right = np.where((np.abs(g)<=1e-12)&(h<0), -1, right)
    left = np.ceil(left).astype(int)
    many = np.maximum(np.floor(right).astype(int)-left+1, 0)
    r = np.repeat(np.arange(len(t)), many)
    x = left[r]+np.arange(len(r))-np.repeat(np.cumsum(many)-many, many)
    y, t = y[r], t[r]
    at, first = np.unique(y*size+x, return_index=True)
    x, y, t = x[first], y[first], t[first]
    return at.astype(np.int32), t.astype(np.int32), np.stack([w[t, k, 0]*x+w[t, k, 1]*y+w[t, k, 2] for k in (1, 2)], 1).astype(np.float32)


def neighbours(tris):
    """Triangle across the edge opposite each corner, -1 at a border."""
    n = len(tris)
    e = np.sort(np.stack([tris[:, [1, 2]], tris[:, [2, 0]], tris[:, [0, 1]]], 1).reshape(-1, 2), 1).astype(np.int64)
    key = e[:, 0]*(tris.max()+1)+e[:, 1]
    order = np.argsort(key, kind='stable')
    same = np.flatnonzero(key[order][1:]==key[order][:-1])
    out = np.full(n*3, -1, np.int32)
    out[order[same]], out[order[same+1]] = order[same+1]//3, order[same]//3
    return out.reshape(n, 3)


def surface_map(o, mat, size):
    """For every painted texel the place on the other side of the head. Kept until mesh, rest shape or UV change."""
    tris, uv, co = surface(o, mat)
    if not len(tris):
        raise ValueError('No face of %s uses the painted material'%o.name)
    key = size, core26.topology(o), zlib.crc32(co.tobytes()), zlib.crc32(uv.tobytes())
    if key in _maps:
        return _maps[key]
    began = time.perf_counter()
    n, c = plane(co, tris)
    corner = co[tris]
    a, e1, e2 = corner[:, 0], corner[:, 1]-corner[:, 0], corner[:, 2]-corner[:, 0]
    up = np.cross(e1, e2)
    area = np.maximum((up*up).sum(1), 1e-20)
    g1, g2 = np.cross(e2, up)/area[:, None], np.cross(up, e1)/area[:, None]
    up /= np.sqrt(area)[:, None]
    flip = lambda v, off=0.: v-2*(v@n-off)[:, None]*n
    tree = BVHTree.FromPolygons(co.tolist(), tris.tolist())
    turned = flip(up)
    start = np.empty(len(tris), np.int32)
    for i, q in enumerate(flip(corner.mean(1), c).tolist()):
        start[i] = tree.find_nearest(q)[2]
    beside = neighbours(tris)
    at, t, w = cover(uv, size)
    limit = .02*np.ptp(corner[:, :, 0])
    g = np.concatenate([g1, -(g1*a).sum(1)[:, None], g2, -(g2*a).sum(1)[:, None]], 1).astype(np.float32)
    corner32, uv32 = corner.astype(np.float32), uv.astype(np.float32)
    n32 = n.astype(np.float32)
    source, off, place = np.empty((len(at), 2), np.float32), np.empty(len(at), np.float32), np.empty((len(at), 3), np.float32)
    for s in range(0, len(at), 400000):
        cut = slice(s, s+400000)
        ti, wi = t[cut], w[cut]
        k = corner32[ti]
        p = k[:, 0]+wi[:, :1]*(k[:, 1]-k[:, 0])+wi[:, 1:]*(k[:, 2]-k[:, 0])
        place[cut] = p
        q = p-2*(p@n32-np.float32(c))[:, None]*n32
        now, was = start[ti].copy(), np.full(len(ti), -1, np.int32)
        b = np.empty((len(ti), 3), np.float32)
        go = np.arange(len(ti))
        for _ in range(24):
            f, r = g[now[go]], q[go]
            b1, b2 = (f[:, :3]*r).sum(1)+f[:, 3], (f[:, 4:7]*r).sum(1)+f[:, 7]
            v = np.stack([1-b1-b2, b1, b2], 1)
            b[go] = v
            low = v.argmin(1)
            to = beside[now[go], low]
            move = (v[np.arange(len(go)), low]<-1e-4)&(to>=0)&(to!=was[go])
            go, to = go[move], to[move]
            if not len(go):
                break
            was[go], now[go] = now[go], to
        b = np.maximum(b, 0)
        b /= b.sum(1)[:, None]
        hit = np.einsum('ni,nij->nj', b, corner32[now])
        off[cut] = np.linalg.norm(hit-q, axis=1)+np.where((turned[ti]*up[now]).sum(1)>.3, 0, 1e3)
        source[cut] = np.einsum('ni,nij->nj', b, uv32[now])*size-.5
    sure = off<limit
    share = float(sure.mean())
    at, source, place, off = at[sure], source[sure], place[sure], off[sure]
    # A brush bleeds a little over the border of an island. The mirrored side gets the same margin.
    table = np.full(size*size, -1, np.int32)
    table[at] = np.arange(len(at))
    for _ in range(3):
        pick = np.flatnonzero(table>=0)
        for step in (1, -1, size, -size):
            to = pick+step
            ok = (to>=0)&(to<size*size)
            if abs(step)==1:
                ok &= to//size==pick//size
            to, of = to[ok], pick[ok]
            free = table[to]<0
            table[to[free]] = table[of[free]]
    every = np.flatnonzero(table>=0).astype(np.int32)
    of = table[every]
    out = dict(size=size, at=every, source=source[of], place=place[of], normal=n, offset=c, sure=share, far=float(np.percentile(off, 99)),
               middle=np.array([0, np.median(co[:, 1]), np.median(co[:, 2])]), seconds=time.perf_counter()-began)
    near = np.clip(np.rint(out['source']), 0, size-1).astype(np.int32)
    out['nearest'] = near[:, 1]*size+near[:, 0]
    while len(_maps)>=3:
        _maps.pop(next(iter(_maps)))
    _maps[key] = out
    return out


def native(o, mat):
    """Blender's own symmetry is right only when the middle plane is x=0 of the object, also in the present pose."""
    tris, _, co = surface(o, mat)
    scale = abs(o.matrix_world.to_scale()[0])
    n, c = plane(co, tris)
    p = co[np.unique(tris)]
    # How far the two planes are apart anywhere on the head.
    if np.abs(p@n-c-p[:, 0]).max()*scale>3e-4:
        return False
    m = np.linalg.inv(np.array(o.matrix_world))@np.median(core26.skin_matrices(o), axis=0)
    keys = o.data.shape_keys
    bent = keys and any(abs(k.value)>1e-4 and not k.mute for k in keys.key_blocks[1:])
    return bool(abs(m[0, 3])*scale<3e-4 and np.abs(m[0, 1:3]).max()<1e-3 and not bent)


# ---------------------------------------------------------------- pixels

def pixels(image):
    a = np.empty(image.size[0]*image.size[1]*4, np.float32)
    image.pixels.foreach_get(a)
    return a.reshape(-1, 4)


def show(image, a):
    image.pixels.foreach_set(a.ravel())
    image.update()


def wet(a):
    out = a.copy()
    out[:, :3] *= a[:, 3:]
    return out


def dry(a):
    out = np.clip(a, 0, 1)
    out[:, :3] = np.clip(out[:, :3]/np.maximum(out[:, 3:], 1e-6), 0, 1)
    return out


def sample(a, xy, size):
    """Premultiplied colour between texels."""
    xy = np.clip(xy, 0, size-1.001)
    i = xy.astype(np.int32)
    f = xy-i
    flat = i[:, 1]*size+i[:, 0]
    out = np.zeros((len(xy), 4), np.float32)
    for step, w in ((0, (1-f[:, 0])*(1-f[:, 1])), (1, f[:, 0]*(1-f[:, 1])), (size, (1-f[:, 0])*f[:, 1]), (size+1, f[:, 0]*f[:, 1])):
        out += wet(a[flat+step])*w[:, None]
    return out


def grow(mask, size):
    m = mask.reshape(size, size)
    out = m.copy()
    out[1:] |= m[:-1]; out[:-1] |= m[1:]; out[:, 1:] |= m[:, :-1]; out[:, :-1] |= m[:, 1:]
    return out.ravel()


def carry(before, after, m):
    """The stroke between two states, put on the other side. Paint that was already there stays under it. Returns texels and their colour."""
    size = m['size']
    diff = np.abs(after-before).max(1)
    changed = diff>.6*STEP
    if not changed.any():
        return None
    pick = np.flatnonzero(grow(changed, size)[m['nearest']])
    at, xy = m['at'][pick], m['source'][pick]
    # Where the stroke itself covered both sides, the stronger one counts.
    own = diff[at]>=diff[m['nearest'][pick]]
    keep = ~(changed[at]&own)
    at, xy = at[keep], xy[keep]
    old, new, here = sample(before, xy, size), sample(after, xy, size), wet(before[at])
    ao, an = old[:, 3:], new[:, 3:]
    a = np.clip((an-ao)/np.maximum(1-ao, 1e-3), 0, 1)
    paint = here*(1-a)+new-old*(1-a)
    lift = here*an/np.maximum(ao, 1e-3)
    out = np.where(an<ao-.3*STEP, lift, np.where(ao<.9, paint, new))
    out = dry(out)
    moved = np.abs(out-before[at]).max(1)>.6*STEP
    return at[moved], out[moved]


# ---------------------------------------------------------------- after a stroke

def busy():
    return any(op.bl_idname.startswith(('PAINT_OT', 'BRUSH_OT')) for w in bpy.context.window_manager.windows for op in getattr(w, 'modal_operators', ()))


def mirror_on(o):
    return bool(core26.settings(o).get('mirror'))


def watch(o, mat):
    """Follow the active layer. Called when painting starts and whenever brush, layer or Mirror X change."""
    flush()
    canvas = bpy.context.scene.tool_settings.image_paint.canvas
    on = mirror_on(o)
    by_blender = on and native(o, mat)
    o.data.use_mirror_x = by_blender
    if not on or by_blender or not canvas:
        _live.clear()
        return by_blender
    if _live.get('image')!=canvas.name or _live.get('head')!=o.name:
        _live.clear()
        _live.update(image=canvas.name, head=o.name, mat=mat.name, before=pixels(canvas), journal=[], done=0, stroke=False, undo=False, idle=0)
        surface_map(o, mat, canvas.size[0])
    if not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=.1)
    return False


def flush():
    """Mirror what changed since the last look. Returns the number of texels written."""
    image, o = bpy.data.images.get(_live.get('image', '')), bpy.data.objects.get(_live.get('head', ''))
    if not image or not o or busy():
        return 0
    mat = bpy.data.materials.get(_live['mat'])
    now, journal = pixels(image), _live['journal']
    if len(now)!=len(_live['before']):
        _live.clear()
        return 0
    if _live['undo']:
        _live['undo'] = False
        _live['before'] = replay(now)
        show(image, _live['before'])
        return 0
    ids = np.flatnonzero(np.abs(now-_live['before']).max(1)>.6*STEP)
    if not len(ids):
        return 0
    got = carry(_live['before'], now, surface_map(o, mat, image.size[0]))
    if got is None or not len(got[0]):
        _live['before'] = now
        return 0
    at, colour = got
    del journal[_live['done']:]
    journal.append(dict(ids=ids, new=now[ids], at=at, old=now[at].copy(), put=colour))
    del journal[:-KEEP]
    _live['done'] = len(journal)
    now[at] = colour
    show(image, now)
    _live['before'] = now
    return len(at)


def replay(now):
    """After Undo or Redo: Blender knows the strokes, not their mirrored side. Find the last stroke still there and rebuild that side."""
    journal, done = _live['journal'], 0
    for i, j in enumerate(journal):
        if (np.abs(now[j['ids']]-j['new']).max(1)<1.6*STEP).mean()>.98:
            done = i+1
    for j in reversed(journal):
        now[j['at']] = j['old']
    for j in journal[:done]:
        now[j['ids']] = j['new']
        now[j['at']] = j['put']
    _live['done'] = done
    return now


def _tick():
    o = bpy.data.objects.get(_live.get('head', ''))
    if not o or o.mode!='TEXTURE_PAINT':
        _live.clear()
        return None
    if busy():
        _live['stroke'] = True
        return .1
    _live['idle'] += 1
    if _live['stroke'] or _live['undo'] or _live['idle']>=12:
        _live['stroke'], _live['idle'] = False, 0
        try:
            flush()
        except (ValueError, KeyError, ReferenceError) as err:
            print('Paintdrop mirror stopped:', err)
            _live.clear()
            return None
    return .1


@persistent
def _undone(*args):
    if _live:
        _live['undo'] = True


@persistent
def _forget(*args):
    _live.clear(); _try.clear(); _maps.clear()


def set_mirror(o, on):
    core26.settings(o, {'mirror': bool(on)})
    mat = fp._slot(o)
    if o.mode=='TEXTURE_PAINT' and mat:
        fp.note_mirror(watch(o, mat))


# ---------------------------------------------------------------- one side to the other

def lids(o):
    """Rest coordinates that a blink moves, or None."""
    keys = o.data.shape_keys
    k = keys and next((k for k in keys.key_blocks if k.name.lower() in ('blink', 'eyes closed')), None)
    if not k:
        return None
    base = core26.read(core26.block_of(o)).astype(float)
    move = np.linalg.norm(core26.read(k.data)-base, axis=1)
    return base[move>.25*move.max()] if move.max()>0 else None


def facing(o, m):
    """1 when the face looks along +Y of the object, -1 along -Y. The eyes decide, else the scene setting."""
    p = lids(o)
    if p is not None:
        return 1. if p[:, 1].mean()>m['middle'][1] else -1.
    return 1. if bpy.context.scene.get('pd21_forward')=='+Y' else -1.


def eyes(o, m):
    """Box round an eye in head-local mm, both sides laid on each other, from the blink expression."""
    p = lids(o)
    if p is None:
        raise ValueError('The head has no blink expression to find the eyes. Give region as a box in mm')
    p = local(o, m, p)
    s = np.abs(p[:, 0])
    return np.array([[s.min(), np.percentile(p[:, 1], 1), p[:, 2].min()], [s.max(), p[:, 1].max(), p[:, 2].max()]])


def local(o, m, p):
    """Head-local mm: x to the character's own left, y up to forward, z up. x=0 is the middle plane."""
    turn = facing(o, m)
    s = abs(o.matrix_world.to_scale()[0])*1000
    x = (p@m['normal']-m['offset'])*-turn
    return np.stack([x, (p[:, 1]-m['middle'][1])*turn, p[:, 2]-m['middle'][2]], 1)*s


def region_box(o, m, region):
    if region=='all':
        return np.array([[-1e6]*3, [1e6]*3])
    if isinstance(region, str):
        if region not in ('eye', 'brow', 'cheek'):
            raise ValueError("region is eye, brow, cheek, all or a box [[x,y,z],[x,y,z]] in mm")
        (x0, _, z0), (x1, _, z1) = eyes(o, m)
        w, h = x1-x0, z1-z0
        if region=='eye':
            box = [x0-.2*w, z0-.35*h], [x1+.5*w, z1+.45*h]
        elif region=='brow':
            box = [0, z1+.2*h], [x1+.5*w, z1+2*h]
        else:
            box = [0, z0-2.6*h], [x1+w, z0-.1*h]
        return np.array([[box[0][0], -1e6, box[0][1]], [box[1][0], 1e6, box[1][1]]])
    b = np.array(region, float)
    if b.shape!=(2, 3) or not np.isfinite(b).all():
        raise ValueError('A box is [[x,y,z],[x,y,z]] in mm')
    if b[:, 0].min()<0<b[:, 0].max():
        raise ValueError('The box crosses the middle of the face. Give it on one side')
    x = np.sort(np.abs(b[:, 0]))
    b = np.sort(b, 0)
    b[:, 0] = x
    return b


def copied(o, mat, i, source='l', region='all', soft_mm=1.5, opacity=1.):
    """The layer with one side copied to the other. Changes nothing. Returns image, texels, old and new colour, report."""
    if source not in ('l', 'r'):
        raise ValueError("source is l or r, the character's own side")
    image = fp._nodes(mat, i)[0].image
    size = image.size[0]
    m = surface_map(o, mat, size)
    q = local(o, m, m['place'])
    sign = 1 if source=='l' else -1
    box = region_box(o, m, region)
    side = np.stack([-q[:, 0]*sign, q[:, 1], q[:, 2]], 1)
    inside = np.minimum(side-box[0], box[1]-side).min(1)
    inside = np.minimum(inside, side[:, 0])
    soft = max(float(soft_mm), 1e-3)
    weight = np.clip(inside/soft, 0, 1)*np.clip(float(opacity), 0, 1)
    # The middle line belongs to both sides.
    on = np.flatnonzero(weight>0)
    now = pixels(image)
    at = m['at'][on]
    new = sample(now, m['source'][on], size)
    out = dry(wet(now[at])+(new-wet(now[at]))*weight[on, None])
    moved = np.abs(out-now[at]).max(1)>.6*STEP
    at, out, on = at[moved], out[moved], on[moved]
    report = dict(layer=fp.title(mat, i), source=source, changed_px=int(len(at)), sure=round(m['sure'], 3))
    if len(at):
        report['bounds_mm'] = [[round(float(v), 1) for v in q[on].min(0)], [round(float(v), 1) for v in q[on].max(0)]]
        x, y = at%size, at//size
        report['bounds_px'] = [int(x.min()), int(y.min()), int(x.max()), int(y.max())]
    return image, at, now[at].copy(), out, report


def swap(name, at, colour):
    """Puts packed colours at these texels, only there. Later strokes elsewhere stay."""
    image = bpy.data.images.get(name)
    if not image:
        raise ValueError('The paint layer is gone')
    a = pixels(image)
    a[np.frombuffer(zlib.decompress(at), np.int32)] = np.frombuffer(zlib.decompress(colour), np.uint8).reshape(-1, 4).astype(np.float32)*STEP
    show(image, a)
    if _live.get('image')==name:
        _live['before'] = a
        _live['journal'].clear()
        _live['done'] = 0


def pack(a):
    return zlib.compress((a if a.dtype==np.int32 else np.rint(a*255).astype(np.uint8)).tobytes(), 1)


def kit(d):
    o = core26.mesh(d.get('head'), 'head')
    mat = fp._slot(o)
    if not mat:
        raise ValueError(o.name+' has no face paint yet')
    return o, mat


def mirror_copy(d, stage):
    o, mat = kit(d)
    i = fp.find(mat, d.get('layer', 'Liner'))
    image, at, old, new, report = copied(o, mat, i, d.get('source', 'l'), d.get('region', 'all'), d.get('soft_mm', 1.5), d.get('opacity', 1.))
    if len(at):
        name, where, was, will = image.name, pack(at.astype(np.int32)), pack(old), pack(new)
        stage.also(lambda: swap(name, where, will), lambda: swap(name, where, was))
        report['note'] = 'Ctrl+Z does not take paint back here. Use rollback'
    return report


def mirror(d, stage):
    o, mat = kit(d)
    on, was = bool(d.get('on', True)), core26.settings(o).get('mirror')
    name = o.name
    stage.also(lambda: set_mirror(core26.mesh(name), on), lambda: (core26.settings(name, {'mirror': was}), set_mirror(core26.mesh(name), was) if was is not None else None))
    return dict(mirror=on, how='Blender symmetry' if native(o, mat) else 'surface map')


def layers(d, stage):
    o, mat = kit(d)
    rows = []
    for i in fp.stack(mat):
        a = pixels(fp._nodes(mat, i)[0].image)
        op = fp._nodes(mat, i)[1].inputs[0].default_value
        share, same = 0., True
        if a[:, 3].any():
            m = surface_map(o, mat, fp._nodes(mat, i)[0].image.size[0])
            full, other = a[m['at'][::3], 3], a[m['nearest'][::3], 3]
            both = (full>.02)|(other>.02)
            share = float((full>.02).mean())
            same = not both.any() or (np.abs(full-other)[both]<.12).mean()>.9
        rows.append(dict(layer=fp.title(mat, i), visible=op>0, opacity=round(op, 2), painted=round(share, 4),
                         symmetric=bool(same)))
    have = {r['layer'] for r in rows}
    return dict(mirror=mirror_on(o), layers=rows, empty=[t for t in fp.LAYERS.values() if t not in have])


# ---------------------------------------------------------------- panel

class PAINTDROP_OT_face_mirror(bpy.types.Operator):
    bl_idname = 'paintdrop.face_mirror'
    bl_label = 'Mirror X'
    bl_description = 'Paint both sides of the face. Stays as you set it for this character'

    def execute(self, context):
        o = fp._target(context)
        if not fp._slot(o):
            self.report({'ERROR'}, 'Set up a face first')
            return {'CANCELLED'}
        flush()
        set_mirror(o, not mirror_on(o))
        return {'FINISHED'}


class PAINTDROP_OT_face_copy(bpy.types.Operator):
    bl_idname = 'paintdrop.face_copy'
    bl_label = 'Copy to the other side'
    bl_description = 'Copy one side of the current layer to the other. You see it first, then accept or cancel'
    action: EnumProperty(items=[('try', 'Show', ''), ('accept', 'Accept', ''), ('cancel', 'Cancel', '')])
    source: EnumProperty(name='From', items=[('l', 'Left', "The character's own left side"), ('r', 'Right', "The character's own right side")])
    region: EnumProperty(name='Part', items=[('all', 'Whole face', ''), ('eye', 'Eye', ''), ('brow', 'Brow', ''), ('cheek', 'Cheek', '')])

    def execute(self, context):
        o = fp._target(context)
        mat = fp._slot(o)
        try:
            if _try and self.action!='accept':
                swap(_try['image'], _try['at'], _try['old'])
            if self.action!='try':
                _try.clear()
                return {'FINISHED'}
            _try.clear()
            i = mat and fp.active_layer(context.tool_settings.image_paint, mat)
            if i is None:
                raise ValueError('Pick a brush first, so the layer is clear')
            flush()
            image, at, old, new, report = copied(o, mat, i, self.source, self.region)
            if not len(at):
                raise ValueError('Both sides are the same already')
            _try.update(image=image.name, at=pack(at.astype(np.int32)), old=pack(old), text='%s: %d pixels'%(report['layer'], len(at)))
            swap(_try['image'], _try['at'], pack(new))
        except ValueError as err:
            self.report({'ERROR'}, str(err)[:180])
            return {'CANCELLED'}
        return {'FINISHED'}


def draw_mirror(layout, o):
    layout.operator('paintdrop.face_mirror', text='Mirror X', icon='MOD_MIRROR', depress=mirror_on(o))


def draw_copy(layout, wm):
    if _try:
        layout.label(text=_try['text'])
        row = layout.row(align=True)
        row.operator('paintdrop.face_copy', text='Accept', icon='CHECKMARK').action = 'accept'
        row.operator('paintdrop.face_copy', text='Cancel', icon='X').action = 'cancel'
        return
    layout.prop(wm, 'pd_face_part', text='Copy')
    row = layout.row(align=True)
    for side, text in (('l', 'Left to right'), ('r', 'Right to left')):
        op = row.operator('paintdrop.face_copy', text=text)
        op.action, op.source, op.region = 'try', side, wm.pd_face_part


OPS = {'mirror_copy': mirror_copy, 'mirror': mirror, 'layers': layers}
READS = {'layers'}
CLASSES = PAINTDROP_OT_face_mirror, PAINTDROP_OT_face_copy
HANDLERS = (('undo_post', _undone), ('redo_post', _undone), ('load_pre', _forget))


def register():
    bpy.types.WindowManager.pd_face_part = EnumProperty(name='Part', options={'SKIP_SAVE'}, items=[('all', 'Whole face', ''), ('eye', 'Eye', ''), ('brow', 'Brow', ''), ('cheek', 'Cheek', '')])
    for c in CLASSES:
        bpy.utils.register_class(c)
    for name, fn in HANDLERS:
        getattr(bpy.app.handlers, name).append(fn)


def unregister():
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    for name, fn in HANDLERS:
        if fn in getattr(bpy.app.handlers, name):
            getattr(bpy.app.handlers, name).remove(fn)
    _forget()
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
    del bpy.types.WindowManager.pd_face_part
