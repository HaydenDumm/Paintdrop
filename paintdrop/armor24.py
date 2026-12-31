"""Armor that starts from the body: plates and bands around a limb or trunk, with a ridge, pointed edges and rolled rims.
Also a reversible slimming of the figure underneath, so that plates can sit close."""
import math

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from . import keep24

TURN = 72     # rays around the axis
ALONG = 40


def unit(v):
    v = np.asarray(v, float)
    return v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def vector(value, name):
    a = np.array(value, float) if value is not None else np.zeros(0)
    if a.shape!=(3,) or not np.isfinite(a).all():
        raise ValueError('%s needs [x,y,z]'%name)
    return a


def surface(objects):
    deps = bpy.context.evaluated_depsgraph_get()
    V, F, n = [], [], 0
    for o in objects:
        e = o.evaluated_get(deps)
        m = e.to_mesh()
        a = np.empty(len(m.vertices)*3, np.float32)
        m.vertices.foreach_get('co', a)
        w = np.array(o.matrix_world)
        V.append(a.reshape(-1, 3)@w[:3, :3].T+w[:3, 3])
        m.calc_loop_triangles()
        t = np.empty(len(m.loop_triangles)*3, np.int32)
        m.loop_triangles.foreach_get('vertices', t)
        F.append(t.reshape(-1, 3)+n)
        n += len(a)//3
        e.to_mesh_clear()
    return BVHTree.FromPolygons(np.concatenate(V).tolist(), np.concatenate(F).tolist(), all_triangles=True)


def outside(tree, center, d, reach, near):
    """Distance to the outermost layer of this limb: skin, then cloth lying close to it. A trunk or a second leg behind a gap,
    or thicker than cloth, does not belong to it."""
    at, last = 0., None
    for _ in range(12):
        loc, n, _i, step = tree.ray_cast(center+d*at, d, reach-at)
        if loc is None:
            break
        at += step+1e-6
        out = n.dot(d)>0
        if last is None:
            if out:
                last = at
        elif at-last>near:
            break                                # the next thing is too far away, or this layer too thick
        elif out:
            last = at
    return last


class Form:
    """The limb as a clean radius around an axis. Angle 0 looks to the front, + to the piece's right hand."""

    def __init__(self, objects, start, end, front, reach=None):
        self.a, self.length = unit(end-start), float(np.linalg.norm(end-start))
        if self.length<1e-6:
            raise ValueError('from and to must be two different points on the axis')
        f = front-self.a*np.dot(front, self.a)
        if np.linalg.norm(f)<1e-6:
            raise ValueError('front must not point along the axis')
        self.start, self.f = start, unit(f)
        self.s = np.cross(self.a, self.f)
        tree = surface(objects)
        ph = np.arange(TURN)*2*np.pi/TURN
        dirs = np.cos(ph)[:, None]*self.f+np.sin(ph)[:, None]*self.s
        ts = np.linspace(-.08, 1.08, ALONG)
        limit = self.length*3
        near = []
        for t in ts[::4]:
            c = Vector(start+self.a*self.length*t)
            near += [h[3] for d in dirs[::6] if (h := tree.ray_cast(c, Vector(d), limit))[0] is not None]
        if len(near)<8:
            raise ValueError('The axis does not run through the body. Put from and to inside it')
        middle = float(np.median(near))
        reach = float(reach) if reach else middle*4
        R = np.full((ALONG, TURN), np.nan)
        for i, t in enumerate(ts):
            c = Vector(start+self.a*self.length*t)
            for j, d in enumerate(dirs):
                r = outside(tree, c, Vector(d), reach, middle*.22)
                if r is not None:
                    R[i, j] = r
        lost = np.isnan(R).mean()
        if lost>.5:
            raise ValueError('Too little body around that axis (%.0f%% missing)'%(lost*100))
        middle = np.nanmedian(R)
        rows = np.nanmedian(np.where(np.isnan(R), np.nan, R), axis=1) if not np.isnan(R).all(1).any() else np.full(ALONG, middle)
        R = np.where(np.isnan(R), rows[:, None], R)
        wave = np.fft.rfft(R, axis=1)
        wave[:, 6:] = 0
        L = np.fft.irfft(wave, TURN, axis=1)
        L += np.maximum(R-L, 0).max(1, keepdims=True)*.6
        for _ in range(3):
            L = (np.vstack([L[:1], L[:-1]])+2*L+np.vstack([L[1:], L[-1:]]))/4
        # Smoothing may cut a hem or a fold. Lift the form there: widened first, so that the soft edge still covers it.
        d = np.maximum(R-L, 0)
        d = np.max([np.roll(d, k, 1) for k in range(-4, 5)], 0)
        d = np.max([d[np.clip(np.arange(ALONG)+k, 0, ALONG-1)] for k in (-2, -1, 0, 1, 2)], 0)
        d = np.mean([np.roll(d, k, 1) for k in range(-4, 5)], 0)
        for _ in range(2):
            d = (np.vstack([d[:1], d[:-1]])+2*d+np.vstack([d[1:], d[-1:]]))/4
        L += d
        self.L, self.ts, self.radius = np.maximum(L, 1e-4), ts, float(np.median(L))

    def at(self, t, p, off):
        t, p, off = np.broadcast_arrays(np.asarray(t, float), np.asarray(p, float), np.asarray(off, float))
        y = np.clip((t-self.ts[0])/(self.ts[1]-self.ts[0]), 0, ALONG-1.001)
        i = y.astype(int); y = y-i
        x = (p/(2*np.pi)*TURN)%TURN
        j = x.astype(int)%TURN; x = x-np.floor(x); k = (j+1)%TURN
        L = self.L
        r = (L[i, j]*(1-x)+L[i, k]*x)*(1-y)+(L[i+1, j]*(1-x)+L[i+1, k]*x)*y+off
        return self.start+self.a*(self.length*t)[..., None]+r[..., None]*(np.cos(p)[..., None]*self.f+np.sin(p)[..., None]*self.s)


class Shell:
    """Points and faces with a material per face. Every face looks outward."""

    def __init__(self):
        self.v, self.f, self.m, self.n = [], [], [], 0

    def points(self, P):
        P = np.asarray(P, float).reshape(-1, 3)
        i = self.n
        self.v.append(P); self.n += len(P)
        return np.arange(i, self.n)

    def quads(self, A, B, mat, closed, flip):
        n = len(A) if closed else len(A)-1
        for j in range(n):
            k = (j+1)%len(A)
            q = (int(A[j]), int(A[k]), int(B[k]), int(B[j]))
            self.f.append(q[::-1] if flip else q); self.m.append(mat)

    def plate(self, P, inner, closed, axis_out, rim):
        """P [rows, columns, 3] is the outer skin, inner the same shifted inward. Walls close the edge, a bead rolls over it."""
        nv, nu = P.shape[:2]
        O, I = self.points(P).reshape(nv, nu), self.points(inner).reshape(nv, nu)
        a, b, c, d = P[0, 0], P[0, 1], P[1, 1], P[1, 0]
        # Row 0 to row 1 and column 0 to column 1 either turn outward or inward: the same for the whole grid.
        flip = np.dot(np.cross(c-a, d-b), axis_out[0, 0])<0
        for i in range(nv-1):
            self.quads(O[i], O[i+1], 0, closed, flip)
            self.quads(I[i], I[i+1], 2, closed, not flip)
        self.quads(I[0], O[0], 0, closed, flip)
        self.quads(O[-1], I[-1], 0, closed, flip)
        if not closed:
            self.quads(O[:, 0], I[:, 0], 0, False, flip)
            self.quads(I[:, -1], O[:, -1], 0, False, flip)
        if rim:
            edges = [(P[0], axis_out[0], P[1]), (P[-1], axis_out[-1], P[-2])] if closed else \
                    [(np.concatenate([P[0], P[1:, -1], P[-1, -2::-1], P[-2:0:-1, 0]]),
                      np.concatenate([axis_out[0], axis_out[1:, -1], axis_out[-1, -2::-1], axis_out[-2:0:-1, 0]]),
                      np.concatenate([P[1], P[1:, -2], P[-2, -2::-1], P[-2:0:-1, 1]]))]
            if closed and rim.get('edges')=='lower':
                edges = edges[:1]
            if closed and rim.get('edges')=='upper':
                edges = edges[1:]
            for line, normal, inside in edges:
                self.bead(line, normal, inside, rim['width'], rim['height'])

    def bead(self, P, N, inside, w, h):
        n = len(P)
        N = unit(N)
        along = unit(np.roll(P, -1, 0)-np.roll(P, 1, 0))
        out = np.cross(along, N)
        out *= np.sign((out*(P-inside)).sum())
        corner = np.clip((unit(out)*unit(np.cross(unit(P-np.roll(P, 1, 0)), N))).sum(1), None, None)
        out = unit(out)/np.clip(np.abs(corner), .6, 1)[:, None]
        profile = [(-w, -.1*h), (-w*.86, h*.75), (-w*.5, h), (-w*.15, h*.85), (0., h*.15), (0., -h*.7), (-w*.4, -h*.9)]
        rows = [self.points(P+out*x+N*y) for x, y in profile]
        start = len(self.f)
        for a, b in zip(rows, rows[1:]):
            self.quads(a, b, 1, True, False)
        V = np.concatenate(self.v)
        top = np.array(self.f[start+n:start+2*n])
        q = V[top]
        if (np.cross(q[:, 2]-q[:, 0], q[:, 3]-q[:, 1])*N).sum()<0:
            self.f[start:] = [f[::-1] for f in self.f[start:]]


def tent(p, width):
    return np.maximum(1-np.abs(np.angle(np.exp(1j*p)))/width, 0)


def pair(value, name, default=None):
    """One number for a straight edge, or [front, side] (plates) or [front, side, back] (bands)."""
    value = default if value is None else value
    out = [float(value)]*3 if isinstance(value, (int, float)) and not isinstance(value, bool) else [float(v) for v in value]
    if len(out)==2:
        out.append(out[0])
    if len(out)!=3 or not all(math.isfinite(v) and -.08<=v<=1.08 for v in out):
        raise ValueError('%s is a height from 0 (from) to 1 (to): one number, [front, side] or [front, side, back]'%name)
    return out


def shape(form, piece, mm):
    kind = piece.get('kind', 'plate')
    if kind not in ('plate', 'band'):
        raise ValueError('kind is plate or band')
    band = kind=='band'
    lo, hi = pair(piece.get('bottom'), 'bottom', 0.), pair(piece.get('top'), 'top', 1.)
    half = piece.get('half', 75)
    left, right = [math.radians(float(np.clip(h, 5, 175))) for h in (half if isinstance(half, (list, tuple)) else (half, half))]
    half = math.pi if band else min(left, right)
    size = lambda key, default: float(piece.get(key, default))/mm
    gap, ridge, flare, thick = size('gap_mm', 5), size('ridge_mm', 0), size('flare_mm', 0), max(size('thickness_mm', 1.8), 1e-5)
    rows = int(np.clip(piece.get('rows', 12), 3, 60))
    cols = int(np.clip(piece.get('columns', 44 if band else 29), 8, 128))
    count = int(np.clip(piece.get('lames', 1), 1, 12))
    overlap = float(np.clip(piece.get('overlap', .25), 0, .8))
    turn = math.radians(float(piece.get('turn', 0)))
    p = np.linspace(-np.pi, np.pi, cols, endpoint=False) if band else np.linspace(-right, left, cols)
    if not band and cols%2==0:
        p = np.linspace(-right, left, cols+1)
    side = np.abs(np.sin(p)) if band else np.where(p>0, p/left, -p/right)
    front = np.cos(p)>=0
    line = lambda e: np.where(front, e[0]+(e[1]-e[0])*side, e[2]+(e[1]-e[2])*side) if band else e[0]+(e[1]-e[0])*side
    low, high = line(lo), line(hi)
    if (high-low).min()<=.004:
        raise ValueError('top must lie above bottom everywhere')
    rim = piece.get('rim', {})
    if rim is not False:
        rim = dict(width=float(rim.get('width_mm', 5))/mm, height=float(rim.get('height_mm', 2))/mm, edges=rim.get('edges'))
    out = Shell()
    each = 1/(count-(count-1)*overlap)
    for i in range(count):
        # Each lame lies over the next lower one, as rain would want it.
        a = i*each*(1-overlap)
        v = np.linspace(0, 1, rows)[:, None]
        t = low+(high-low)*(a+each*v)
        off = gap+ridge*tent(p, .8 if band else half)+flare*(1-v)**2
        P = form.at(t, p+turn, off)
        inner = form.at(t, p+turn, off-thick)
        N = unit(P-form.at(t, p+turn, off-1e-3*form.radius))
        du = np.roll(P, -1, 1)-np.roll(P, 1, 1) if band else np.gradient(P, axis=1)
        n = unit(np.cross(du, np.gradient(P, axis=0)))
        n *= np.sign((n*N).sum())
        out.plate(P, inner, band, n, rim)
    return out


def weights(o, body, V, soft):
    """A plate is stiff: it follows the one bone that moves the body below it most. soft copies the body's weights."""
    names = {g.index: g.name for g in body.vertex_groups}
    rig = keep24.rig_of([body])
    deform = {b.name for b in rig.data.bones if b.use_deform} if rig else set()
    world = np.array(body.matrix_world)
    n = len(body.data.vertices)
    a = np.empty(n*3, np.float32)
    body.data.vertices.foreach_get('co', a)
    a = a.reshape(-1, 3)@world[:3, :3].T+world[:3, 3]
    tree = KDTree(n)
    for i, c in enumerate(a.tolist()):
        tree.insert(c, i)
    tree.balance()
    table = {}
    take = range(len(V)) if soft else np.linspace(0, len(V)-1, min(400, len(V))).astype(int)
    for i in take:
        _, j, _d = tree.find(V[i].tolist())
        for g in body.data.vertices[j].groups:
            name = names.get(g.group)
            if name in deform and g.weight>.001:
                table.setdefault(name, []).append((int(i), g.weight))
    if not table:
        return None
    if soft:
        for name, rows in table.items():
            group = o.vertex_groups.new(name=name)
            for i, w in rows:
                group.add([i], w, 'REPLACE')
        return sorted(table, key=lambda k: -sum(w for _, w in table[k]))[:4]
    best = max(table, key=lambda k: sum(w for _, w in table[k]))
    o.vertex_groups.new(name=best).add(list(range(len(V))), 1., 'REPLACE')
    return best


def material(name, fallback, colour):
    if name:
        m = bpy.data.materials.get(name)
        if not m:
            raise ValueError('No material named %r'%name)
        return m
    m = bpy.data.materials.get(fallback)
    if not m:
        m = bpy.data.materials.new(fallback)
        m.use_nodes = True
        shader = next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
        shader.inputs['Base Color'].default_value = (*colour, 1)
        shader.inputs['Metallic'].default_value, shader.inputs['Roughness'].default_value = .7, .42
        m.diffuse_color = (*colour, 1)
    return m


def armor(design, confirmed):
    """design: name, around [meshes], bone or from and to, front, pieces [{kind, bottom, top, half, turn, gap_mm, ridge_mm, flare_mm, lames,
    overlap, rim}], materials [main, rim, inside], mirror, soft, reach."""
    around = keep24.named(design.get('around') or [])
    if not around:
        raise ValueError('around names the body and the cloth the armor has to clear')
    name = str(design.get('name') or '').strip()
    if not name:
        raise ValueError('Name the new part')
    pieces = design.get('pieces') or [{}]
    if not isinstance(pieces, list) or len(pieces)>40:
        raise ValueError('pieces is a list of up to 40')
    mm = bpy.context.scene.unit_settings.scale_length*1000
    if design.get('bone'):
        rig = keep24.rig_of(around[:1])
        bone = rig.pose.bones.get(design['bone']) if rig else None
        if not bone:
            raise ValueError('No bone %r on the rig of %s'%(design['bone'], around[0].name))
        low, high = sorted((rig.matrix_world@bone.head, rig.matrix_world@bone.tail), key=lambda p: p.z)
        design = {'from': low, 'to': high, **design}
    start, end = vector(design.get('from'), 'from'), vector(design.get('to'), 'to')
    front = vector(design.get('front', [0, -1, 0]), 'front')
    middle = around[0].matrix_world.translation.x
    flips = [False, True] if design.get('mirror') else [False]
    built = []
    for flip in flips:
        turn = lambda v, point: np.array([2*middle*point-v[0], v[1], v[2]]) if flip else v
        form = Form(around, turn(start, 1), turn(end, 1), turn(front, 0), design.get('reach'))
        whole = Shell()
        for piece in pieces:
            piece = dict(piece)
            if flip and piece.get('turn'):
                piece['turn'] = -piece['turn']
            if flip and isinstance(piece.get('half'), (list, tuple)):
                piece['half'] = piece['half'][::-1]
            s = shape(form, piece, mm)
            base = whole.points(np.concatenate(s.v))[0]
            whole.f += [tuple(i+int(base) for i in f) for f in s.f]; whole.m += s.m
        label = name if not design.get('mirror') else name+('.L' if (form.start[0]>middle) else '.R')
        built.append((label, whole, form))
    report = [dict(part=n, triangles=2*len(s.f), radius_mm=round(f.radius*mm), length_mm=round(f.length*mm)) for n, s, f in built]
    taken = [n for n, _, _ in built if n in bpy.data.objects]
    if taken and not design.get('replace'):
        raise ValueError('%s exists. Use design.replace=true to rebuild it'%', '.join(taken))
    if not confirmed:
        return dict(state='confirmation', parts=report, note='Repeat with confirmed=true')
    wanted = list(design.get('materials') or [])+[None]*3
    mats = [material(wanted[0], 'Paintdrop steel', (.42, .43, .47)), material(wanted[1], 'Paintdrop rim', (.72, .70, .66)), material(wanted[2], 'Paintdrop lining', (.06, .055, .07))]
    body = around[0]
    rig = keep24.rig_of([body])
    for row, (label, s, _) in zip(report, built):
        old = bpy.data.objects.get(label)
        V = np.concatenate(s.v)
        mesh = bpy.data.meshes.new(label)
        o = bpy.data.objects.new(label, mesh) if not old else old
        if old:
            if old.type!='MESH' or old.library:
                raise ValueError('%s is not a local mesh'%label)
            before = old.data
            old.data = mesh
            old.vertex_groups.clear()
            if before.users==0:
                bpy.data.meshes.remove(before)
        else:
            for c in body.users_collection:
                c.objects.link(o)
            if rig:
                o.parent = body.parent if body.parent else None
                o.matrix_parent_inverse = body.matrix_parent_inverse.copy()
            o.matrix_world = body.matrix_world.copy()
        bpy.context.view_layer.update()
        back = np.array(o.matrix_world.inverted())
        mesh.from_pydata((V@back[:3, :3].T+back[:3, 3]).tolist(), [], s.f)
        for m in mats:
            mesh.materials.append(m)
        mesh.polygons.foreach_set('material_index', np.array(s.m, np.int32))
        mesh.polygons.foreach_set('use_smooth', np.ones(len(s.f), bool))
        mesh.update()
        mesh.set_sharp_from_angle(angle=math.radians(27))
        if rig and body.vertex_groups:
            row['bone'] = weights(o, body, V, bool(design.get('soft')))
            if not any(m.type=='ARMATURE' for m in o.modifiers):
                o.modifiers.new('Armature', 'ARMATURE').object = rig
    return dict(state='applied', parts=report)


# ---- slimmer underneath ----

LABEL = 'Under-armor fit'


def levels(value, name):
    rows = sorted([float(z), float(f)] for z, f in (value or []))
    if len(rows)<2 or not all(math.isfinite(v) for r in rows for v in r) or any(not .4<=f<=1.4 for _, f in rows):
        raise ValueError('%s is a list of [height, factor], factors from 0.4 to 1.4, at least two'%name)
    if abs(rows[0][1]-1)>1e-6 or abs(rows[-1][1]-1)>1e-6:
        raise ValueError('%s has to start and end with factor 1, so that no step shows'%name)
    z, f = np.array(rows).T
    if (np.diff(z)<=0).any():
        raise ValueError('Every height in %s once'%name)

    def at(x):
        i = np.clip(np.searchsorted(z, x, side='right')-1, 0, len(z)-2)
        t = np.clip((x-z[i])/(z[i+1]-z[i]), 0, 1)
        return f[i]+(f[i+1]-f[i])*t*t*(3-2*t)
    return at, z[0], z[-1]


def slim(design, confirmed):
    """design: body, waist [[z, factor]...], legs [[z, factor]...], reach (half width of the trunk), fade, depth, off.
    A lattice in front of the rig. The mesh keeps its points, switching the modifier off brings the body back."""
    body = bpy.context.view_layer.objects.get(design.get('body') or '')
    if not body or body.type!='MESH' or body.library:
        raise ValueError('body names the local body mesh')
    name = '%s | %s'%(body.name, LABEL)
    cage, mod = bpy.data.objects.get(name), body.modifiers.get(LABEL)
    if design.get('off'):
        if not mod:
            raise ValueError('%s has no %s'%(body.name, LABEL))
        if not confirmed:
            return dict(state='confirmation', removes=LABEL, note='Repeat with confirmed=true')
        body.modifiers.remove(mod)
        if cage:
            lattice = cage.data
            bpy.data.objects.remove(cage)
            if lattice.users==0:
                bpy.data.lattices.remove(lattice)
        return dict(state='applied', body=body.name, slim=False)
    if not (design.get('waist') or design.get('legs')):
        raise ValueError('Give waist or legs as [[height, factor], ...] in the body\'s own coordinates')
    v = np.empty(len(body.data.vertices)*3, np.float32)
    body.data.vertices.foreach_get('co', v)
    v = v.reshape(-1, 3)
    parts = [levels(design[k], k) for k in ('waist', 'legs') if design.get(k)]
    z0, z1 = min(p[1] for p in parts), max(p[2] for p in parts)
    if z0<v[:, 2].min()-1e-3 or z1>v[:, 2].max()+1e-3:
        raise ValueError('Heights run from %.2f to %.2f on this body'%(v[:, 2].min(), v[:, 2].max()))
    inside = v[(v[:, 2]>=z0)&(v[:, 2]<=z1)]
    middle = float((v[:, 0].min()+v[:, 0].max())/2)
    centre = float(np.median(inside[:, 1]))
    trunk = design.get('reach')
    if trunk is None:
        # The trunk ends where a gap in x separates the arms.
        x = np.sort(np.abs(inside[:, 0]-middle))
        gaps = np.flatnonzero(np.diff(x)>.012*np.ptp(v[:, 2]))
        trunk = float(x[gaps[0]]) if len(gaps) else float(np.percentile(x, 99))
    trunk = float(trunk)
    fade, deep = float(design.get('fade', .02*np.ptp(v[:, 2])/1.8)), float(np.clip(design.get('depth', .3), 0, 1))
    half = np.array([max(trunk+fade*2, np.abs(inside[:, 0]-middle).max()), max(np.abs(inside[:, 1]-centre).max(), 1e-3)*1.1])
    count = (45, 13, 49)

    def moved(P):
        x, y, z = P[..., 0]-middle, P[..., 1]-centre, P[..., 2]
        d = np.zeros_like(P)
        hold = 1-np.clip((np.abs(x)-trunk)/max(fade, 1e-6), 0, 1)
        if design.get('waist'):
            f, a, b = levels(design['waist'], 'waist')
            k = np.where((z<a)|(z>b), 1., f(np.clip(z, a, b)))-1
            d[..., 0] += k*x*hold; d[..., 1] += k*deep*y*hold
        if design.get('legs'):
            f, a, b = levels(design['legs'], 'legs')
            k = np.where((z<a)|(z>b), 1., f(np.clip(z, a, b)))-1
            zs = np.linspace(a, b, 24)
            axis = []
            for c in zs:
                q = v[(np.abs(v[:, 2]-c)<(b-a)/30)&(v[:, 0]>middle)&(v[:, 0]-middle<trunk)]
                axis.append(((q[:, 0].min()+q[:, 0].max())/2-middle, (q[:, 1].min()+q[:, 1].max())/2-centre) if len(q)>3 else (np.nan, np.nan))
            axis = np.array(axis)
            good = ~np.isnan(axis[:, 0])
            if not good.any():
                raise ValueError('No legs at these heights')
            ax, ay = np.interp(z, zs[good], axis[good, 0]), np.interp(z, zs[good], axis[good, 1])
            apart = np.clip(np.abs(x)/np.maximum(ax*.45, 1e-6), 0, 1)
            d[..., 0] += k*(np.abs(x)-ax)*np.sign(x)*hold*apart; d[..., 1] += k*(y-ay)*hold
        return d
    shift = moved(inside.astype(float))
    report = dict(body=body.name, heights=[round(float(z0), 3), round(float(z1), 3)], trunk=round(trunk, 3),
                  moves_mm=round(float(np.linalg.norm(shift, axis=1).max())*bpy.context.scene.unit_settings.scale_length*1000, 1))
    if mod and mod.object and mod.object!=cage:
        report['replaces'] = mod.object.name             # a fit made by hand: its lattice stays in the file
    if not confirmed:
        return dict(state='confirmation', **report, note='Repeat with confirmed=true')
    if not cage:
        cage = bpy.data.objects.new(name, bpy.data.lattices.new(name))
        for c in body.users_collection:
            c.objects.link(cage)
        cage.parent, cage.matrix_parent_inverse = body.parent, body.matrix_parent_inverse.copy()
    data = cage.data
    data.points_u, data.points_v, data.points_w = count
    data.interpolation_type_u = data.interpolation_type_v = data.interpolation_type_w = 'KEY_LINEAR'
    c = np.empty(len(data.points)*3)
    data.points.foreach_get('co', c)
    c = c.reshape(-1, 3)
    size = np.array([half[0], half[1], (z1-z0)/2])/np.maximum(np.abs(c).max(0), 1e-9)
    from mathutils import Matrix
    spot = np.array([middle, centre, (z0+z1)/2])
    cage.matrix_basis = body.matrix_basis@Matrix.Translation(spot)@Matrix.Diagonal((*size, 1))
    data.points.foreach_set('co_deform', (c+moved(c*size+spot)/size).ravel())
    data.update_tag()
    cage.hide_render = True
    cage.hide_set(True)
    if not mod:
        mod = body.modifiers.new(LABEL, 'LATTICE')
        body.modifiers.move(len(body.modifiers)-1, 0)
    mod.object = cage
    return dict(state='applied', **report, slim=True)
