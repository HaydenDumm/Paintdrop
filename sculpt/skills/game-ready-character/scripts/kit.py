"""Shared by every stage: the character's settings, meshes, pictures, small maths.
Every stage is called as  <stage>.py -- <character folder> <work folder> [more]"""
import bpy, sys, os, time, math, importlib.util, numpy as np
from mathutils import Vector

_t0 = time.time()
def log(*a): print(f'[{time.time() - _t0:6.1f}s]', *a, flush=True)

ARGS = sys.argv[sys.argv.index('--') + 1:]
CHAR, WORK, REST = os.path.abspath(ARGS[0]), os.path.abspath(ARGS[1]), ARGS[2:]

# ---------------------------------------------------------------- settings (character.py), with defaults
DEFAULTS = dict(
    NAME='character', SOURCE='', ART='.', HEIGHT=None, SCALE=None, TURN=0., SHIFT=(0., 0.), TRIS=120000, PREFERRED=100000, BUDGET=150000, SIZE=4096,
    DROP=(), HIDE=None, PITS=(), DETAIL=(), density=None, regions=None,
    SPACE=dict(px=.0001727, u0=550, v0=500, z0=None), FACE=None, EYES=(), BROWS=(), LIPS=None, MOUTH={},
    JOINTS=None, HAND=None, NECK={}, CUFF={}, JIGGLES=(), STRANDS=(), DANGLERS=(), EXTRA_BONES=(), STIFF_SHOES=True,
    weights=None, PROPS=(), INFO={}, POSES=None, HAND_R=None, HAIR_LOW=None, SHEETS=(), CHAINS=(), PATCHES=(), TIDY_CUTS=False)

def settings():
    path = os.path.join(CHAR, 'character.py')
    if not os.path.exists(path): sys.exit(f'No settings yet: {path}. Copy templates/character.py there first.')
    spec = importlib.util.spec_from_file_location('character', path); m = importlib.util.module_from_spec(spec); sys.modules['character'] = m; spec.loader.exec_module(m)
    c = type('Settings', (), dict(DEFAULTS))(); c.__dict__.update({k: v for k, v in vars(m).items() if not k.startswith('_')})
    c.art = os.path.normpath(os.path.join(CHAR, c.ART)); c.source = os.path.normpath(os.path.join(c.art, c.SOURCE)); return c

def w(name): return os.path.join(WORK, name)
def ss(a, b, x):
    """Smooth step from 0 at a to 1 at b (a may be larger than b)."""
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

class Space:
    """The flat drawing space of the face: what look.py shows with its grid is what character.py lists."""
    def __init__(s, c):
        d = dict(DEFAULTS['SPACE']); d.update(c.SPACE); s.px, s.u0, s.v0, s.z0 = d['px'], d['u0'], d['v0'], d['z0']
        if s.z0 is None: # the nose tip sits a little below the middle of the drawing
            P = place(np.load(w('high.npz'))['W'], c); H = P[:, 2].max(); q = P[(abs(P[:, 0]) < .012 * H) & (P[:, 2] > .84 * H) & (P[:, 2] < .893 * H)]; s.z0 = round(float(q[np.argmin(q[:, 1]), 2]) + .014, 3); print(f'nose found: put SPACE=dict(z0={s.z0}) into character.py')
    def x(s, u): return (np.asarray(u, float) - s.u0) * s.px
    def z(s, v): return s.z0 - (np.asarray(v, float) - s.v0) * s.px
    def u(s, x): return np.asarray(x) / s.px + s.u0
    def v(s, z): return s.v0 - (np.asarray(z) - s.z0) / s.px

# ---------------------------------------------------------------- the loaded sculpt
def sculpt(c, tidy=True):
    """Vertices in metres (z up, facing -y, feet on 0), triangles, and everything load.py stored."""
    d = np.load(w('high.npz'), allow_pickle=True); P = place(d['W'], c)
    if tidy and os.path.exists(w('tidy.npy')): P = np.load(w('tidy.npy')).astype(float)
    return P, d['G'], d

def place(W, c):
    P = W.astype(np.float64).copy()
    if c.TURN: a = math.radians(c.TURN); P[:, :2] = P[:, :2] @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
    P[:, 2] -= P[:, 2].min(); s = c.SCALE or (c.HEIGHT / P[:, 2].max() if c.HEIGHT else 1.75 / P[:, 2].max()); P *= s; P[:, 0] += c.SHIFT[0]; P[:, 1] += c.SHIFT[1]; return P

def edges(F):
    """Sorted undirected edge pairs. A single integer key sorts much faster than structured rows."""
    if not len(F): return np.empty((0, 2), dtype=np.int64)
    n = int(F.max()) + 1
    a = F.astype(np.int64, copy=False)
    b = a[:, [1, 2, 0]]
    # Packed edge IDs need a sorted set. Sort directly to avoid hashing
    # every ID and then sorting the unique hash table a second time.
    ids = (np.minimum(a, b) * n + np.maximum(a, b)).ravel()
    ids.sort()
    keys = ids[np.r_[True, ids[1:] != ids[:-1]]]
    return np.column_stack(divmod(keys, n))
def around(E, n, deg=None):
    """Function giving the mean of every vertex's neighbours."""
    deg = np.maximum(np.bincount(E.ravel(), minlength=n), 1)[:, None] if deg is None else deg
    # Reuse contiguous endpoints across smoothing passes. Keep summation
    # order identical for the fitted surface and all masks.
    a,b = np.ascontiguousarray(E.T,dtype=np.intp)
    def mean(X):
        values = np.ascontiguousarray(X.T, dtype=np.float64)
        sums = [np.bincount(a, col[b], n) + np.bincount(b, col[a], n) for col in values]
        return np.stack(sums,1) / deg
    return mean
def pieces(F, n):
    """Connected pieces: a label per vertex."""
    l = np.arange(n)
    while True: # hook whole trees onto each other, then flatten: a dozen rounds even for millions of triangles
        L = l[F]; q = L.min(1); live = (L != q[:, None]).any(1)
        if not live.any(): return l
        F, L, q = F[live], L[live], q[live]
        # Only roots may be reparented. Updating a leaf independently can
        # detach it from a triangle discarded as already connected above.
        for c in range(3):
            np.minimum.at(l, L[:, c], q)
        while True:
            k = l[l]
            if (k == l).all(): break
            l = k
def normals(P, F):
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); N = np.zeros((len(P), 3))
    for c in range(3):
        for k in range(3): N[:, k] += np.bincount(F[:, c], fn[:, k], len(P))
    return N / (np.linalg.norm(N, axis=1)[:, None] + 1e-20)

def mesh(name, P, F, uv=None, mats=None):
    me = bpy.data.meshes.new(name); me.vertices.add(len(P)); me.vertices.foreach_set('co', np.asarray(P, np.float32).ravel()); me.loops.add(F.size); me.loops.foreach_set('vertex_index', F.astype(np.int32).ravel())
    me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', np.arange(0, F.size, 3, dtype=np.int32)); me.update(calc_edges=True); me.shade_smooth()
    if uv is not None: me.uv_layers.new(name='u').data.foreach_set('uv', np.asarray(uv, np.float32).ravel())
    if mats is not None: me.polygons.foreach_set('material_index', mats.astype(np.int32))
    return me
def add(name, me): o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o); return o
def corner_uv(d): q = d['U'][d['F']].reshape(-1, 2).copy(); q[:, 1] = 1 - q[:, 1]; return q
def srgb(v): v = np.clip(np.asarray(v, float), 0, 1); return np.where(v <= .0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - .055)

# ---------------------------------------------------------------- pictures
def dilate(a, hit, n=20):
    """Spread colour past every chart's edge so neighbouring texels never bleed in."""
    h, wd, k = a.shape; a = a.reshape(-1, k).copy(); hit = hit.ravel().copy(); off = np.array([1, -1, wd, -wd]); N = h * wd
    f = np.flatnonzero(hit); f = f[~(hit[(f + 1) % N] & hit[f - 1] & hit[(f + wd) % N] & hit[f - wd])]; mean = a[hit][::50].mean(0)
    for _ in range(n):
        t = np.unique(((f[:, None] + off) % N).ravel()); t = t[~hit[t]]
        if not len(t): break
        nb = (t[:, None] + off) % N; ok = hit[nb]; a[t] = (a[nb] * ok[..., None]).sum(1) / ok.sum(1)[:, None]; hit[t] = True; f = t
    a[~hit] = mean; return a.reshape(h, wd, k)
def save(a, path, size=None):
    """Array (rows from the bottom, like Blender) to PNG."""
    h, wd = a.shape[:2]; im = bpy.data.images.new('x', wd, h, alpha=a.shape[2] == 4); im.colorspace_settings.name = 'Non-Color'; q = np.ones((h, wd, 4), np.float32); q[..., :a.shape[2]] = np.clip(a, 0, 1); im.pixels.foreach_set(q.ravel())
    if size: im.scale(size, size)
    im.filepath_raw = path; im.file_format = 'PNG'; im.save(); bpy.data.images.remove(im)
def read(path):
    im = bpy.data.images.load(path); im.colorspace_settings.name = 'Non-Color'; wd, h = im.size; a = np.empty(wd * h * 4, np.float32); im.pixels.foreach_get(a); bpy.data.images.remove(im); return a.reshape(h, wd, 4)

FONT = {'0': (7, 5, 5, 5, 7), '1': (2, 6, 2, 2, 7), '2': (7, 1, 7, 4, 7), '3': (7, 1, 7, 1, 7), '4': (5, 5, 7, 1, 1), '5': (7, 4, 7, 1, 7), '6': (7, 4, 7, 5, 7), '7': (7, 1, 1, 1, 1), '8': (7, 5, 7, 5, 7), '9': (7, 5, 7, 1, 7), '-': (0, 0, 7, 0, 0), '.': (0, 0, 0, 0, 2)}
def write(img, text, x, y, col=(1, 1, 0), k=2):
    """Digits onto a picture whose rows run from the top."""
    for ch in str(text):
        for r, bits in enumerate(FONT.get(ch, (0,) * 5)):
            for b in range(3):
                if bits >> (2 - b) & 1 and y + r * k + k > 0 and x + b * k + k > 0: img[max(y + r * k, 0):y + r * k + k, max(x + b * k, 0):x + b * k + k, :3] = col
        x += 4 * k
def grid(img, left, right, top, bottom, step, dec=2, col=(1, 1, 0)):
    """Labelled lines. left/right/top/bottom are the picture's edges in the unit of the labels."""
    h, wd = img.shape[:2]; lo, hi = sorted((left, right))
    for t in np.arange(math.ceil(lo / step), math.floor(hi / step) + 1) * step:
        x = int((t - left) / (right - left) * (wd - 1)); img[:, x, :3] = img[:, x, :3] * .55 + np.array(col) * .45; write(img, f'{t:.{dec}f}', x + 2, 2, col)
    lo, hi = sorted((top, bottom))
    for t in np.arange(math.ceil(lo / step), math.floor(hi / step) + 1) * step:
        y = int((t - top) / (bottom - top) * (h - 1)); img[y, :, :3] = img[y, :, :3] * .55 + np.array(col) * .45; write(img, f'{t:.{dec}f}', 2, y + 2, col)

def studio(mode='flat', back=(.10, .11, .13)):
    """Fast viewport renderer. flat = the texture as it is, studio = lit texture, clay = shape only."""
    sc = bpy.context.scene; sc.render.engine = 'BLENDER_WORKBENCH'; sh = sc.display.shading; sc.display.render_aa = '8'; sc.view_settings.view_transform = 'Standard'
    sh.light = 'FLAT' if mode == 'flat' else 'STUDIO'; sh.color_type = {'clay': 'SINGLE', 'vertex': 'VERTEX'}.get(mode, 'TEXTURE'); sh.show_cavity = mode == 'clay'; sh.show_object_outline = False; sh.show_shadows = False
    wo = sc.world or bpy.data.worlds.new('w'); sc.world = wo; wo.color = back
    if sc.camera is None: cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); sc.collection.objects.link(cam); sc.camera = cam; cam.data.type = 'ORTHO'; cam.data.clip_start = .001
def shot(view):
    """view = x, y, z of the target, angle (0 front, 90 her left side, 180 back), elevation, metres across the longer side, width, height[, distance]. Rows from the top."""
    x, y, z, ang, el, size, wd, h = view[:8]; dist = view[8] if len(view) > 8 else 3.; sc = bpy.context.scene; cam = sc.camera; r, e = math.radians(ang), math.radians(el); n = Vector((math.sin(r) * math.cos(e), -math.cos(r) * math.cos(e), math.sin(e)))
    cam.location = Vector((x, y, z)) + n * dist; cam.rotation_euler = (-n).to_track_quat('-Z', 'Y').to_euler(); cam.data.ortho_scale = size; sc.render.resolution_x, sc.render.resolution_y = int(wd), int(h); p = w(f'_shot{os.getpid()}.png')
    sc.render.filepath = p
    # This is a transient intermediate only. Keep the final sheet settings.
    settings = sc.render.image_settings
    old = settings.compression
    try:
        settings.compression = 0
        bpy.ops.render.render(write_still=True)
        return read(p)[::-1].copy()
    finally:
        settings.compression = old
def sheet(rows, path, gap=6):
    """Tile pictures (rows from the top) into one file."""
    lines = []
    for r in rows:
        h = max(a.shape[0] for a in r); line = np.ones((h, sum(a.shape[1] for a in r) + gap * (len(r) - 1), 4), np.float32); x = 0
        for a in r: line[:a.shape[0], x:x + a.shape[1]] = a; x += a.shape[1] + gap
        lines.append(line)
    wd = max(l.shape[1] for l in lines); out = np.ones((sum(l.shape[0] for l in lines) + gap * (len(lines) - 1), wd, 4), np.float32); y = 0
    for l in lines: out[y:y + l.shape[0], :l.shape[1]] = l; y += l.shape[0] + gap
    save(out[::-1], path); log('picture', path)
def dress(o, texture=None, colors=None):
    """Give an object one texture, or the sculpt's own materials."""
    o.data.materials.clear()
    for k in (colors if colors is not None else [dict(color=texture)]):
        m = bpy.data.materials.new('m'); m.use_nodes = True; nt = m.node_tree; b = nt.nodes['Principled BSDF']; f = list(k.get('factor', (1, 1, 1))) + [1]; m.diffuse_color = f[:4]
        if k.get('color'): t = nt.nodes.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(k['color'] if os.path.isabs(k['color']) else w(k['color']), check_existing=True); nt.links.new(t.outputs[0], b.inputs[0]); nt.nodes.active = t
        else: # a flat colour still needs a picture for the texture view
            im = bpy.data.images.new('flat', 4, 4); im.pixels.foreach_set(np.tile(np.append(srgb(f[:3]), 1), 16).astype(np.float32)); im.pack(); t = nt.nodes.new('ShaderNodeTexImage'); t.image = im; nt.links.new(t.outputs[0], b.inputs[0]); nt.nodes.active = t
        o.data.materials.append(m)
def empty(): bpy.ops.wm.read_factory_settings(use_empty=True)
