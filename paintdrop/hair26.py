"""Hair Studio Live: put locks on the scalp, let them fall, pull them into shape, freeze them, bake one clean mesh.

Every lock is an object of its own, kept in the space of the head bone, so it stays on a posed head.
The shape and its settings live as JSON on the object. The hair that is already there is never changed."""
import json
import time

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from mathutils import Matrix
from mathutils.bvhtree import BVHTree
from . import core26, strand26

KEY = 'pd26_lock'
TICK = .006         # seconds of simulation per timer tick
_draw = None
_running = None
_shapes = {}


def unit(v):
    v = np.asarray(v, float)
    return v/max(np.linalg.norm(v), 1e-12)


def character(head):
    return head.name.split('|')[-1].strip()


def turn(m, points, direction=False):
    points = np.asarray(points, float)
    return points@m[:3, :3].T+(0 if direction else m[:3, 3])


# ---------------------------------------------------------------- the head

def rig_of(o):
    return next((m.object for m in o.modifiers if m.type=='ARMATURE' and m.object), None)


def seat(head):
    """World matrix the locks live in: the posed head bone, or the head itself when it has no rig."""
    from .scalp22 import head_bone
    rig = rig_of(head)
    name = head_bone(head) if rig else None
    bone = rig.pose.bones.get(name) if rig and name else None
    m = np.array(rig.matrix_world@bone.matrix if bone else head.matrix_world)
    m[:3, :3] /= np.linalg.norm(m[:3, :3], axis=0)
    return m, rig if bone else None, bone.name if bone else None


class Scalp:
    """The head as the hair tools need it: skin, neighbours to fall on, axes, the round part of the skull."""
    def __init__(self, stage, head):
        self.head = head = core26.mesh(head, 'head')
        self.stage = stage
        self.m, self.rig, self.bone = seat(head)
        self.back = np.linalg.inv(self.m)
        self.v = stage.world(head)
        self.t = core26.triangles(head)
        self.tree = BVHTree.FromPolygons(self.v.tolist(), self.t.tolist())
        _, axes = core26.frame(head)
        self.face, self.up = unit(axes[1]), unit(axes[2])
        self.right = np.cross(-self.face, self.up)      # right in the picture seen from the front
        z = self.v@self.up
        cap = self.v[z>z.max()-.6*(z.max()-np.median(z))]
        fit = np.linalg.lstsq(np.c_[2*cap, np.ones(len(cap))], (cap**2).sum(1), rcond=None)[0]
        self.centre = fit[:3]
        self.radius = float(np.sqrt(max(fit[3]+fit[:3]@fit[:3], 1e-8)))
        self.crown = self.at(0, .55)[0]
        self.parts = [(self.v, self.t)]+self.neighbours()
        self.solid = strand26.Collider(self.parts)

    def neighbours(self):
        """Skin and clothes on the same rig, as far down as long hair hangs."""
        out = []
        for o in bpy.context.view_layer.objects:
            if o.type!='MESH' or o==self.head or not self.rig or rig_of(o)!=self.rig or not o.visible_get() or KEY in o or 'pd26_baked' in o or 'hair' in o.name.lower():
                continue
            v = self.stage.world(o)
            near = np.linalg.norm(v-self.centre, axis=1)<self.radius*5
            t = core26.triangles(o)
            t = t[near[t].all(1)]
            if len(t) and np.linalg.norm(v-self.centre, axis=1).max()>self.radius*1.5:     # not eyes and teeth
                ids, back = np.unique(t, return_inverse=True)
                out.append((v[ids], back.reshape(-1, 3)))
        return out

    def hit(self, origin, ray):
        p, n, _, _ = self.tree.ray_cast(np.asarray(origin, float).tolist(), np.asarray(ray, float).tolist())
        if p is None:
            return None
        p, n = np.array(p), unit(n)
        return p, n if n@(p-self.centre)>0 else -n

    def at(self, u, v):
        """u -1..1 from left to right in the front picture, v 0 at the front hair line, 1 at the back."""
        a, b = np.radians(48+132*float(v)), np.radians(72*float(u))
        ray = np.cos(b)*(np.cos(a)*self.face+np.sin(a)*self.up)+np.sin(b)*self.right
        found = self.hit(self.centre+ray*self.radius*3, -ray)
        if not found:
            raise ValueError('There is no scalp at %s, %s'%(u, v))
        return found

    def near(self, point):
        p, n, _, d = self.tree.find_nearest(np.asarray(point, float).tolist())
        if p is None or d>self.radius:
            raise ValueError('That point is not on the head')
        p, n = np.array(p), unit(n)
        return p, n if n@(p-self.centre)>0 else -n

    def flow(self, p, n):
        """How hair lies there by itself: away from the crown."""
        d = p-self.crown
        d = d-n*(d@n)
        return unit(d) if np.linalg.norm(d)>self.radius*.05 else unit(self.face-n*(self.face@n))

    def mirrored(self, points, direction=False):
        points = np.asarray(points, float)
        off = (points-(0 if direction else self.middle()))@self.right
        return points-2*np.multiply.outer(off, self.right)

    def middle(self):
        return core26.frame(self.head)[0]


def ball(centre, radius):
    """A small round obstacle."""
    import math
    rows, cols = 6, 10
    v = [[math.sin(a)*math.cos(b), math.sin(a)*math.sin(b), math.cos(a)] for a in np.linspace(0, math.pi, rows) for b in np.linspace(0, 2*math.pi, cols, endpoint=False)]
    f = []
    for r in range(rows-1):
        for c in range(cols):
            a, b, e, d = r*cols+c, r*cols+(c+1)%cols, (r+1)*cols+(c+1)%cols, (r+1)*cols+c
            f += [(a, d, e), (a, e, b)]
    return np.array(v)*radius+centre, np.array(f)


# ---------------------------------------------------------------- locks as objects

def carried(lock, m):
    """A copy of the lock in another space."""
    d = strand26.Lock.from_dict(lock.to_dict())
    d.root, d.x, d.normal = turn(m, lock.root), turn(m, lock.x), turn(m, lock.normal, True)
    d.guide = turn(m, lock.guide)
    d.pins = {k: turn(m, p) for k, p in lock.pins.items()}
    return d


def built(scalp, lock):
    """Mesh of one lock in the space of the head bone, with 0 at the root and 1 at the tip."""
    b = shape_of(lock, scalp.solid)
    b['verts'] = turn(scalp.back, b['verts'])
    return b


def shape_of(lock, collider):
    b = strand26.build(lock, collider)
    a = np.zeros(len(b['verts']))
    a[np.asarray(b['faces']).ravel()] = b['uvs'][:, 1]
    b['along'] = a
    return b


def reshape(lock, s):
    """New settings on a lock that keeps the shape it was given. True when another lift asks for a fresh fall."""
    old, lock.settings = lock.settings, s
    n, was = max(int(s['points']), 4), len(lock.x)
    if n!=was:
        lock.guide, lock.x = strand26.resample(lock.guide, n), strand26.resample(lock.x, n)
        lock.pins = {max(1, round(k*(n-1)/(was-1))): p for k, p in lock.pins.items()}
    long = float(np.linalg.norm(np.diff(lock.guide, axis=0), axis=1).sum())
    f = max(s['length'], .002)/max(long, 1e-6)
    if s['length']!=old['length'] and abs(f-1)>1e-3:
        lock.guide, lock.x = lock.root+(lock.guide-lock.root)*f, lock.root+(lock.x-lock.root)*f
    lock.v = np.zeros_like(lock.x)
    return s['lift']!=old['lift']


def pin(lock, i):
    if i in lock.pins:
        del lock.pins[i]
    else:
        lock.pins[i] = lock.x[i].copy()


def row_of(o):
    """The record of a lock. The strip of brushwork it wears may have been set on the object alone."""
    row = json.loads(o[KEY])
    if 'strip' not in row and 'pd_cell' in o:
        row['strip'] = int(o['pd_cell'])
    return row


def names(head):
    """Locks of this character, in the order they were placed."""
    return list(rows_of(head))


def rows_of(head):
    rows = ((o.name, row_of(o)) for o in bpy.data.objects if KEY in o)
    return dict(sorted(((n, r) for n, r in rows if r['head']==head.name), key=lambda p: p[1]['n']))


def head_of(o):
    """The head a lock belongs to."""
    head = bpy.data.objects.get(json.loads(o[KEY])['head'])
    if not head:
        raise ValueError('The head of %s is gone'%o.name)
    return head


def material(name=None):
    if name:
        m = bpy.data.materials.get(name)
        if not m:
            raise ValueError('There is no material named %r'%name)
        return m
    m = bpy.data.materials.get('Hair Studio')
    if not m:
        m = bpy.data.materials.new('Hair Studio')
        m.use_nodes = True
        nodes, links = m.node_tree.nodes, m.node_tree.links
        skin = next(n for n in nodes if n.type=='BSDF_PRINCIPLED')
        skin.inputs['Roughness'].default_value = .55
        tip = nodes.new('ShaderNodeAttribute'); tip.attribute_name = 'root_to_tip'
        ramp = nodes.new('ShaderNodeValToRGB')
        ramp.color_ramp.elements[0].color, ramp.color_ramp.elements[1].color = (.05, .028, .02, 1), (.21, .12, .08, 1)
        links.new(tip.outputs['Fac'], ramp.inputs[0])
        links.new(ramp.outputs[0], skin.inputs['Base Color'])
        m.diffuse_color = (.13, .07, .05, 1)
    return m


def fill(mesh, b):
    """Geometry of one build in a mesh. The same layout only moves."""
    v = np.asarray(b['verts'], np.float32)
    layout = str(b.get('layout', ''))
    if len(mesh.vertices)==len(v) and len(mesh.polygons)==len(b['faces']) and mesh.get('pd_layout')==layout:
        mesh.vertices.foreach_set('co', v.ravel())
        mesh.update()
        return
    mats = list(mesh.materials)
    mesh.clear_geometry()
    mesh['pd_layout'] = layout
    mesh.from_pydata(v.tolist(), [], np.asarray(b['faces']).tolist())
    mesh.polygons.foreach_set('use_smooth', np.ones(len(mesh.polygons), bool))
    uv = np.asarray(b['uvs'], np.float32)
    mesh.uv_layers.new(name='Hair').data.foreach_set('uv', uv.ravel())
    along = np.asarray(b['along'], np.float32)
    a = mesh.color_attributes.new('root_to_tip', 'FLOAT_COLOR', 'POINT')
    a.data.foreach_set('color', np.c_[along, along, along, np.ones(len(along))].astype(np.float32).ravel())
    if not mesh.materials:
        for m in mats:
            mesh.materials.append(m)
    mesh.update()


def folder(head):
    name = 'Hair Studio | '+character(head)
    c = bpy.data.collections.get(name)
    if not c:
        c = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(c)
    return c


def put(scalp, name, text):
    """Write one lock record to the scene: make it, change it, or with text None take it away."""
    o = bpy.data.objects.get(name)
    if text is None:
        if o:
            mesh = o.data
            bpy.data.objects.remove(o)
            if not mesh.users:
                bpy.data.meshes.remove(mesh)
        tidy_up(scalp.head)
        return None
    row = json.loads(text)
    local = strand26.Lock.from_dict(row['lock'])
    if not o:
        o = bpy.data.objects.new(name, bpy.data.meshes.new(name))
        folder(scalp.head).objects.link(o)
        if scalp.bone:
            o.parent, o.parent_type, o.parent_bone = scalp.rig, 'BONE', scalp.bone
            length = scalp.rig.pose.bones[scalp.bone].bone.length
            o.matrix_parent_inverse = Matrix.Translation((0, -length, 0))
        else:
            o.parent = scalp.head
    if o.data.materials[:]!=[material(row.get('material'))]:
        o.data.materials.clear()
        o.data.materials.append(material(row.get('material')))
    o[KEY] = text
    if row.get('strip') is not None:
        o['pd_cell'] = float(row['strip'])
    elif 'pd_cell' in o:
        del o['pd_cell']
    elif 'pd_cell' in o:
        del o['pd_cell']
    fill(o.data, built(scalp, carried(local, scalp.m)))
    return o


def tidy_up(head):
    """The collection and the simple material go when nothing uses them any more."""
    c = bpy.data.collections.get('Hair Studio | '+character(head))
    if c and not c.objects and not c.children:
        bpy.data.collections.remove(c)
    m = bpy.data.materials.get('Hair Studio')
    if m and not m.users:
        bpy.data.materials.remove(m)


def region(scalp, name):
    """A round obstacle over a part of the face that hair must leave free."""
    from . import marks26
    if not hasattr(scalp, 'regions'):
        scalp.regions = marks26.regions(scalp.stage, scalp.head)
    if name not in scalp.regions:
        raise ValueError('There is no region %r. Regions: %s'%(name, ', '.join(scalp.regions)))
    p = scalp.v[scalp.regions[name]>.5]
    if not len(p):
        raise ValueError('The region %s was not found on this head'%name)
    c = (p.min(0)+p.max(0))/2
    return ball(c, float(np.percentile(np.linalg.norm(p-c, axis=1), 80)))


class Hair:
    """All locks of one head on a stage, with the steps before already in it. Nothing is written until the stage is applied."""
    def __init__(self, stage, head):
        self.scalp = Scalp(stage, head)
        self.rows, self.was = rows_of(self.scalp.head), {}

    def lock(self, name):
        if name not in self.rows:
            raise ValueError('There is no lock %r'%name)
        return carried(strand26.Lock.from_dict(self.rows[name]['lock']), self.scalp.m)

    def pick(self, given):
        if given in (None, 'all'):
            return list(self.rows)
        out = []
        for g in [given] if isinstance(given, (str, int)) else given:
            hit = [n for n in self.rows if n==g or str(self.rows[n]['n'])==str(g)]
            if not hit:
                raise ValueError('There is no lock %r'%g)
            out += hit
        return out

    def collider(self, but=(), clear=()):
        """Head, body and the other finished locks. `clear` are regions that stay free."""
        frozen = tuple(n for n, r in self.rows.items() if n not in but and r['lock'].get('frozen'))
        if not frozen and not clear:
            return self.scalp.solid
        cache = self.__dict__.setdefault('_colliders', {})
        key = frozen, tuple(clear or ())
        if key not in cache:
            parts = self.scalp.parts+[region(self.scalp, k) for k in clear or ()]
            cache[key] = strand26.Collider(parts, [self.lock(n) for n in frozen])
        return cache[key]

    def keep(self, name, lock, **more):
        """Take a changed or new lock into the plan."""
        old = self.rows.get(name)
        self.was.setdefault(name, None if old is None else json.dumps(old, separators=(',', ':')))
        row = dict(old or {}, **more)
        row['lock'] = tidy(carried(lock, self.scalp.back).to_dict())
        if (old and old['lock'].get('frozen')) or lock.frozen:
            self.__dict__.pop('_colliders', None)
        if old and 'shape_base' in row and 'shape_base' not in more and old['lock']['guide']!=row['lock']['guide']:
            # Retain later manual edits when a whole-head control is moved or reset.
            base = dict(row['shape_base'], dirty=True)
            for part in ('x', 'guide'):
                displacement = np.asarray(old['lock'][part])-np.asarray(base[part])
                points = np.asarray(row['lock'][part])
                if len(displacement)!=len(points):
                    displacement = strand26.resample(displacement, len(points))
                base[part] = np.round(points-displacement, 5).tolist()
            row['shape_base'] = base
        row['head'] = self.scalp.head.name
        self.rows[name] = row

    def drop(self, name):
        self.was.setdefault(name, json.dumps(self.rows.pop(name), separators=(',', ':')))

    def new_name(self):
        n = max([r['n'] for r in self.rows.values()], default=0)+1
        while bpy.data.objects.get('Hair lock | %d | %s'%(n, character(self.scalp.head))):
            n += 1
        return 'Hair lock | %d | %s'%(n, character(self.scalp.head)), n

    def commit(self, stage):
        """Put what changed since the last commit on the stage, with the way back."""
        changes = {}
        for n, before in self.was.items():
            after = json.dumps(self.rows[n], separators=(',', ':')) if n in self.rows else None
            if after!=before:
                changes[n] = before, after
        self.was = {}
        scalp = self.scalp
        head, rig = scalp.head.name, scalp.rig.name if scalp.rig else None

        def fresh():
            scalp.head, scalp.rig = core26.mesh(head, 'head'), bpy.data.objects[rig] if rig else None

        def do():
            fresh()
            # Check every target before writing the first lock. A name may have
            # been taken by a new object while this preview awaited approval.
            for n, (before, after) in changes.items():
                o = bpy.data.objects.get(n)
                if before is None:
                    if o:
                        raise ValueError('Another object now uses the name '+n)
                elif not o or KEY not in o or (o[KEY]!=before and row_of(o)!=json.loads(before)):
                    raise ValueError('A lock changed after the preview: '+n)
                if after:
                    material_name = json.loads(after).get('material')
                    if material_name and material_name not in bpy.data.materials:
                        raise ValueError('There is no material named %r'%material_name)
            for n, (_, after) in changes.items():
                put(scalp, n, after)

        def undo():
            fresh()
            for n, (before, after) in changes.items():
                o = bpy.data.objects.get(n)
                if (after is None and o) or (after is not None and (not o or o.get(KEY)!=after)):
                    continue        # changed by hand since, or gone: it stays as it is
                put(scalp, n, before)
        if changes:
            stage.also(do, undo)
        return list(changes)


def tidy(value):
    if isinstance(value, dict):
        return {str(k): tidy(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [tidy(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 6)
    if isinstance(value, np.bool_):
        return bool(value)
    return int(value) if isinstance(value, np.integer) else value


# ---------------------------------------------------------------- steps for one request

def studio(d, stage):
    head = d.get('head')
    if not head:
        some = d.get('locks') or d.get('between') or [None]
        o = bpy.data.objects.get(some[0]) if isinstance(some, list) and isinstance(some[0], str) else None
        head = head_of(o).name if o and KEY in o else next((json.loads(o[KEY])['head'] for o in bpy.data.objects if KEY in o), None)
    if not head:
        raise ValueError('Name the head')
    kept = stage.__dict__.setdefault('hair26', {})
    head = core26.mesh(head, 'head')
    name = head_of(head).name if KEY in head else head.name
    if name not in kept:
        kept[name] = Hair(stage, name)
    return kept[name]


def options(preset, change=None, base=None):
    if preset not in strand26.PRESETS:
        raise ValueError('Presets: '+', '.join(strand26.PRESETS))
    out = dict(strand26.DEFAULTS, **strand26.PRESETS[preset]) if base is None else dict(base)
    for k, v in (change or {}).items():
        if k not in strand26.DEFAULTS:
            raise ValueError('A lock has no setting %r. It has %s'%(k, ', '.join(strand26.DEFAULTS)))
        out[k] = int(v) if k in ('points', 'sides') else float(v)
    return out


def put_down(hair, d, seconds=1.2):
    """One new lock on the scalp, fallen into place."""
    scalp = hair.scalp
    preset = d.get('preset', 'side lock')
    if d.get('point') is not None:
        p, n = scalp.near(d['point'])
    elif d.get('at') is not None:
        p, n = scalp.at(*d['at'])
    else:
        raise ValueError('Say where: at [u, v] or point [x, y, z]')
    way = d.get('direction')
    way = unit(way[0]*scalp.right+way[1]*scalp.face+way[2]*scalp.up) if way is not None else scalp.flow(p, n)
    clear = list(d.get('keep_clear') or ())
    collider = hair.collider(clear=clear)
    lock = strand26.place(collider, p, n, options(preset, d.get('settings')), -scalp.up, way)
    strand26.settle(lock, collider, seconds)
    name, number = hair.new_name()
    hair.keep(name, lock, n=number, preset=preset, keep_clear=clear, material=d.get('material'),
              **({'region': d['region']} if 'region' in d else {}))
    if d.get('mirror'):
        twin(hair, name, d.get('variation'))
    return name


def worn(row):
    """The strip of brushwork a new lock takes over from this one."""
    return {'strip': row['strip']} if row.get('strip') is not None else {}


def twin(hair, name, variation=None):
    """The same lock on the other side of the head, linked by name."""
    row = hair.rows[name]
    lock = hair.lock(name)
    s = hair.scalp
    other = strand26.Lock.from_dict(lock.to_dict())
    other.root, other.x, other.guide = s.mirrored(lock.root), s.mirrored(lock.x), s.mirrored(lock.guide)
    other.normal = s.mirrored(lock.normal, True)
    other.pins = {k: s.mirrored(p) for k, p in lock.pins.items()}
    other.settings = dict(lock.settings, twist=-lock.settings['twist'], wave=-lock.settings['wave'], sweep=-lock.settings['sweep'])
    from .check27 import vary_twin
    variation = vary_twin(hair, name, other, variation)
    old = row.get('twin') if row.get('twin') in hair.rows else None
    name2, number = (old, hair.rows[old]['n']) if old else hair.new_name()
    swap = {'eye_l': 'eye_r', 'eye_r': 'eye_l', 'ear_l': 'ear_r', 'ear_r': 'ear_l'}
    hair.keep(name2, other, n=number, preset=row['preset'], keep_clear=[swap.get(k, k) for k in row.get('keep_clear', ())], material=row.get('material'),
              twin=name, variation=variation, dirty=row.get('dirty', False), **worn(row),
              **{k: row[k] for k in ('region', 'filler', 'cover', 'temple') if k in row})
    hair.keep(name, lock, twin=name2, variation=variation)
    return name2


def follow(hair, chosen):
    """Twins that were not chosen themselves copy the change."""
    for n in chosen:
        t = hair.rows[n].get('twin')
        if t in hair.rows and t not in chosen and not hair.rows[t]['lock'].get('frozen'):
            twin(hair, n)


def count(hair, only=None):
    c = hair.scalp.solid
    return sum(2*len(strand26.build(hair.lock(n), c)['faces']) for n in only or hair.rows)


def deep_in(scalp, verts, along):
    """How deep hair goes into head and ears behind its root, and into the body below, in mm. 0 is clean."""
    v = np.asarray(verts)[np.asarray(along)>.12]
    if not len(v):
        return 0.
    high = (v-scalp.centre)@scalp.up>-scalp.radius*1.2       # below that the head mesh ends inside the body
    head = 0.
    for p, g in zip(v[high], core26.gaps(v[high], scalp.tree, .03)):
        if -g>head:                                          # at the rim of an ear the nearest face lies: inside means the way out meets skin from behind
            ray = unit(p-scalp.centre)
            _, n, _, _ = scalp.tree.ray_cast(p.tolist(), ray.tolist())
            head = -g if n is not None and np.array(n)@ray>0 else head
    body = -scalp.solid.distance(v[~high])[0].min() if not high.all() else 0
    return max(0., float(head), float(body))*1000


def deepest(hair, name):
    b = shape_of(hair.lock(name), hair.scalp.solid)
    return deep_in(hair.scalp, b['verts'], b['along'])


def summary(hair, made):
    deep = {n: deepest(hair, n) for n in made}
    worst = max(deep, key=deep.get) if deep else None
    out = dict(locks=[hair.rows[n]['n'] for n in made], triangles=count(hair), deepest_mm=round(deep[worst], 2) if deep else 0)
    if deep and deep[worst]>.5:
        out['deepest'] = worst
    return out


def hair_place(d, stage):
    hair = studio(d, stage)
    made = []
    batch = d.get('locks') or [d]
    common = {k: v for k, v in d.items() if k!='locks'}
    common.setdefault('variation', len(batch)>1)
    for one in batch:
        made.append(put_down(hair, dict(common, **one)))
    hair.commit(stage)
    return summary(hair, made)


def again(hair, chosen, seconds):
    for n in chosen:
        lock, row = hair.lock(n), hair.rows[n]
        if lock.frozen:
            continue
        strand26.settle(lock, hair.collider(but=[n], clear=row.get('keep_clear')), seconds)
        hair.keep(n, lock, dirty=False)


def change(hair, name, lock, settings):
    """New settings for one lock. It keeps its styled shape, only another lift lets it fall anew."""
    if reshape(lock, options(hair.rows[name]['preset'], settings, lock.settings)):
        new = strand26.place(hair.collider(but=[name]), lock.root, lock.normal, lock.settings, -hair.scalp.up, lock.guide[1]-lock.guide[0])
        lock.guide, lock.x, lock.v = new.guide, new.x, new.v


def hair_set(d, stage):
    hair = studio(d, stage)
    chosen = hair.pick(d.get('locks'))
    if any(hair.rows[n]['lock'].get('frozen') for n in chosen):
        raise ValueError('A frozen lock does not change. Unfreeze it first')
    for n in chosen:
        lock = hair.lock(n)
        change(hair, n, lock, d.get('settings'))
        more = {k: d[k] for k in ('material', 'keep_clear') if k in d}
        hair.keep(n, lock, **more)
    again(hair, chosen, 1.)
    follow(hair, chosen)
    hair.commit(stage)
    return summary(hair, chosen)


def hair_drape(d, stage):
    hair = studio(d, stage)
    chosen = hair.pick(d.get('locks'))
    again(hair, chosen, min(max(float(d.get('seconds', 1.5)), .1), 6.))
    hair.commit(stage)
    return summary(hair, chosen)


def hair_freeze(d, stage):
    hair = studio(d, stage)
    chosen = hair.pick(d.get('locks'))
    for n in chosen:
        lock = hair.lock(n)
        lock.frozen = bool(d.get('on', True))
        hair.keep(n, lock)
    hair.commit(stage)
    return dict(frozen=sum(bool(r['lock'].get('frozen')) for r in hair.rows.values()), locks=len(hair.rows))


def hair_mirror(d, stage):
    hair = studio(d, stage)
    chosen = hair.pick(d.get('locks'))
    made = []
    for n in chosen:
        if n not in made:
            made.append(twin(hair, n, d.get('variation', len(chosen)>1)))
    hair.commit(stage)
    return summary(hair, made)


def hair_remove(d, stage):
    hair = studio(d, stage)
    chosen = hair.pick(d.get('locks') or [])
    for n in chosen:
        hair.drop(n)
    hair.commit(stage)
    return dict(removed=len(chosen), locks=len(hair.rows))


def hair_grow(d, stage):
    """More locks like these two, in between."""
    hair = studio(d, stage)
    pair = hair.pick(d.get('between') or [])
    many = int(d.get('count', 3))
    if len(pair)!=2 or not 1<=many<=40:
        raise ValueError('Give two locks in between, and a count from 1 to 40')
    a, b = hair.lock(pair[0]), hair.lock(pair[1])
    s, made = hair.scalp, []
    if len(a.x)!=len(b.x):
        raise ValueError('Both locks need the same number of points')
    clear = sorted(set(hair.rows[pair[0]].get('keep_clear', ()))|set(hair.rows[pair[1]].get('keep_clear', ())))
    for i in range(many):
        f = (i+1)/(many+1)
        p = (1-f)*a.root+f*b.root
        found = s.hit(s.centre+unit(p-s.centre)*s.radius*3, s.centre-p)
        p, n = found or s.near(p)
        settings = {k: (1-f)*a.settings[k]+f*b.settings[k] if isinstance(a.settings[k], float) else a.settings[k] for k in a.settings}
        settings['length'] *= 1+.08*np.sin(7.3*(i+1))       # so a row does not look stamped
        shape = (1-f)*(a.x-a.root)+f*(b.x-b.root)
        collider = hair.collider(clear=clear)
        lock = strand26.place(collider, p, n, settings, -s.up, unit((1-f)*unit(a.x[1]-a.x[0])+f*unit(b.x[1]-b.x[0])))
        if len(lock.x)==len(shape):
            lock.x[1:] = p+shape[1:]
        strand26.settle(lock, collider, 1.)
        name, number = hair.new_name()
        near = hair.rows[pair[0 if f<.5 else 1]]
        hair.keep(name, lock, n=number, preset=hair.rows[pair[0]]['preset'], keep_clear=clear, filler=True, material=near.get('material'), **worn(near))
        made.append(name)
    hair.commit(stage)
    return summary(hair, made)


def hair_list(d, stage):
    hair = studio(d, stage)
    if not hair.rows:
        return dict(locks=0)
    deep = {n: deepest(hair, n) for n in hair.rows}
    bad = sorted((n for n in deep if deep[n]>.5), key=lambda n: -deep[n])[:6]
    return dict(locks=len(hair.rows), frozen=sum(bool(r['lock'].get('frozen')) for r in hair.rows.values()), triangles=count(hair),
                clipping_mm={str(hair.rows[n]['n']): round(deep[n], 2) for n in bad},
                presets={p: [r['n'] for r in hair.rows.values() if r['preset']==p][:30] for p in {r['preset'] for r in hair.rows.values()}})


def hair_bake(d, stage):
    """One mesh of all locks. The locks stay as they are, to go on editing."""
    hair = studio(d, stage)
    chosen = hair.pick(d.get('locks'))
    if not chosen:
        raise ValueError('There is no lock to bake')
    s = hair.scalp
    who = character(s.head)
    name = str(d.get('name') or 'Baked hair | '+who)
    if name in bpy.data.objects:
        raise ValueError('There is already an object named %s. Give another name'%name)
    out = strand26.bake([hair.lock(n) for n in chosen], s.solid, int(d.get('budget', 40000)))
    bones = bool(d.get('bones')) and s.bone
    used = hair.rows[chosen[0]].get('material')
    rest = np.array(s.rig.data.bones[s.bone].matrix_local) if s.bone else np.eye(4)
    v = turn(rest, turn(s.back, out['verts'])) if s.bone else turn(np.linalg.inv(np.array(s.head.matrix_world)), out['verts'])
    names_ = [('%s %s'%(b['name'], who))[:63] for b in out['bones']]
    joints = [(names_[i], b['parent'], turn(rest, turn(s.back, [b['head'], b['tail']]))) for i, b in enumerate(out['bones'])] if bones else []
    if bones and any(n in s.rig.data.bones for n in names_):
        raise ValueError('The rig already has swing bones from an earlier bake')
    edges = np.sort(np.concatenate([np.asarray(out['faces'])[:, [i, (i+1)%4]] for i in range(4)]), 1)
    _, times = np.unique(edges, axis=0, return_counts=True)
    along = along_of(out)
    strips = painted(hair, chosen, out, used)
    head, rig, bone = s.head.name, s.rig.name if s.rig else None, s.bone

    def do():
        m = bpy.data.meshes.new(name)
        o = bpy.data.objects.new(name, m)
        folder(bpy.data.objects[head]).objects.link(o)
        m.materials.append(material(used))
        fill(m, dict(verts=v, faces=out['faces'], uvs=out['local'] if strips else out['uvs'], along=along))
        if strips:
            for layer, uv in (('Packed', out['uvs']), ('Strips', strips['uv'])):
                m.uv_layers.new(name=layer).data.foreach_set('uv', np.asarray(uv, np.float32).ravel())
            for layer in ('strip', 'lock_random'):
                m.attributes.new(layer, 'FLOAT', 'POINT').data.foreach_set('value', strips[layer].astype(np.float32))
        o.parent = bpy.data.objects[rig or head]
        if bone:
            if joints:
                add_bones(bpy.data.objects[rig], bone, joints)
                groups = [o.vertex_groups.new(name=n) for n in names_]
                for k in range(2):
                    for i, (g, w) in enumerate(zip(out['bone_ids'][:, k], out['weights'][:, k])):
                        if w>1e-4:
                            groups[g].add([i], float(w), 'REPLACE' if not k else 'ADD')
            else:
                o.vertex_groups.new(name=bone).add(range(len(v)), 1., 'REPLACE')
            o.modifiers.new('Armature', 'ARMATURE').object = bpy.data.objects[rig]
        o['pd26_baked'] = json.dumps(dict(head=head, locks=len(chosen)))

    def undo():
        o = bpy.data.objects.get(name)
        if o and 'pd26_baked' in o:
            m = o.data
            bpy.data.objects.remove(o)
            bpy.data.meshes.remove(m)
        if joints:
            drop_bones(bpy.data.objects[rig], names_)
        tidy_up(bpy.data.objects[head])
    stage.also(do, undo)
    report = dict(object=name, triangles=2*len(out['faces']), locks=len(chosen), open_edges=int((times==1).sum()), deepest_mm=round(deep_in(s, out['verts'], along), 2))
    if out['over']:
        report['warning'] = 'Over the budget even with few points. Use fewer locks'
    if joints:
        report['swing_bones'] = len(joints)
    if strips:
        report['uv'] = 'Strips lies in the image %s, for engines without this material'%used
    if s.bone and not joints:
        report['note'] = 'Follows %s. bones:true adds %d swing bones to the rig'%(s.bone, len(names_))
    return report


def painted(hair, chosen, out, used):
    """What a baked mesh needs to keep the brushwork of its locks: a UV map straight into the image, for any engine, and the strip of every vertex, for the material here."""
    from . import hair27
    m = bpy.data.materials.get(used or '')
    if not m or 'pd_strips' not in m or any(hair.rows[n].get('material')!=used for n in chosen):
        return None
    cells = np.array([hair.rows[n].get('strip') or 0 for n in chosen], int)
    corner = np.repeat(np.asarray(out['lock'])[np.asarray(out['faces'])[:, 0]], 4)
    return dict(uv=hair27.strip_uv(np.asarray(out['local']), cells[corner], json.loads(m['pd_strips'])), strip=cells[out['lock']],
                lock_random=np.random.default_rng(5).random(len(chosen))[out['lock']])


def along_of(out):
    """0 at the root and 1 at the tip for every baked vertex: the V of its lock's UV island."""
    f, uv = np.asarray(out['faces']), np.asarray(out['uvs'])
    a = np.zeros(len(out['verts']))
    a[f.ravel()] = uv.reshape(-1, 2)[:, 1]
    return np.clip((a-.01)/.98, 0, 1)


def editing(rig, work):
    """Edit bones of the rig, then put mode, selection and active object back."""
    layer = bpy.context.view_layer
    active, chosen = layer.objects.active, [o for o in layer.objects if o.select_get()]
    hidden = rig.hide_get()
    mirror = rig.data.use_mirror_x
    rig.hide_set(False)
    layer.objects.active = rig
    bpy.ops.object.mode_set(mode='EDIT')
    try:
        rig.data.use_mirror_x = False
        work(rig.data.edit_bones)
    finally:
        bpy.ops.object.mode_set(mode='OBJECT')
        rig.data.use_mirror_x = mirror
        rig.hide_set(hidden)
        for o in layer.objects:
            o.select_set(o in chosen)
        layer.objects.active = active


def add_bones(rig, bone, joints):
    def work(eb):
        made = []
        for n, parent, (a, b) in joints:
            e = eb.new(n)
            e.head, e.tail = a.tolist(), b.tolist()
            e.parent = made[parent] if parent>=0 else eb[bone]
            e.use_connect = parent>=0
            made.append(e)
    editing(rig, work)


def drop_bones(rig, gone):
    def work(eb):
        for n in gone:
            if n in eb:
                eb.remove(eb[n])
    editing(rig, work)


def hair_fit_view(d, stage):
    """Bend one lock until it runs along the line drawn in a reference picture. `outline` goes from the root side to the tip."""
    from . import marks26
    hair = studio(d, stage)
    chosen = hair.pick(d.get('lock', d.get('locks')))
    line = np.array(d.get('outline') or [], float)
    if len(chosen)!=1:
        raise ValueError('Name one lock')
    if line.ndim!=2 or line.shape[1]!=2:
        raise ValueError('outline is a list of [u, v], from the root side to the tip')
    view = d.get('view', 'front')
    cams = marks26.cameras(stage, hair.scalp.head)
    if view not in cams:
        raise ValueError('There are no marks for the %s picture yet. Set them first'%view)
    cam, n = cams[view], chosen[0]
    lock, row = hair.lock(n), hair.rows[n]
    if lock.frozen:
        raise ValueError('This lock is frozen. Unfreeze it first')
    line = line*np.asarray(cam.size, float)
    path = np.concatenate([cam.project(lock.root), line])
    run = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    right, up = (cam.axes()@cam.ax)[:2]
    collider = hair.collider(but=[n], clear=d.get('keep_clear', row.get('keep_clear')))

    def sizes(x):
        q = cam.project(x)
        return q, float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum())

    def off(x):
        q = cam.project(x)
        want = np.array([[np.interp(t, run/run[-1], path[:, k]) for k in (0, 1)] for t in np.linspace(0, 1, len(x))])
        return want-q
    if len(line)>1:
        for _ in range(3):
            f = float(np.clip(run[-1]/max(sizes(lock.x)[1], 1e-6), .4, 2.5))
            reshape(lock, dict(lock.settings, length=float(np.clip(lock.settings['length']*f, .01, 2.))))
            if abs(f-1)<.02:
                break
    before = float(np.linalg.norm(off(lock.x)[1:] if len(line)>1 else off(lock.x)[-1:], axis=1).mean())
    last = len(lock.x)-1
    at = sorted({max(1, round(last*r/run[-1])) for r in run[1:]}|({round(last*k/5) for k in range(1, 6)}-{0} if len(line)>1 else set()))
    best = None
    for _ in range(6):
        for i in at:
            e = off(lock.x)[i]
            depth = float((cam.axes()@cam.ax@(lock.x[i]-cam.org))[2])
            k = cam.scale/max(1-depth*cam.v[6], .2)
            strand26.grab(lock, i, lock.x[i]+(right*e[0]-up*e[1])/k)
        strand26.settle(lock, collider, .5)
        e = float(np.linalg.norm(off(lock.x)[at], axis=1).mean())
        if best is None or e<best[0]:
            best = e, lock.guide.copy(), lock.x.copy()
    lock.guide, lock.x = best[1], best[2]
    hair.keep(n, lock, **({'keep_clear': list(d['keep_clear'])} if 'keep_clear' in d else {}))
    follow(hair, [n])
    hair.commit(stage)
    return dict(summary(hair, [n]), off_px=[round(before, 1), round(best[0], 1)])


# ---------------------------------------------------------------- live tools

def scalp_key(head, matrix):
    # A new hair lock does not change the collision surface. Include actual
    # facial expression values and head identity to reject stale shapes.
    keys = head.data.shape_keys
    pose = tuple((k.value, k.mute) for k in keys.key_blocks) if keys else ()
    neighbours = tuple(o.session_uid for o in bpy.context.view_layer.objects
                       if o.type=='MESH' and KEY not in o and not o.hide_viewport)
    return hash((head.name, head.session_uid, head.data.session_uid, pose,
                 core26.read(core26.block_of(head)).tobytes(),
                 matrix.round(6).tobytes(), neighbours))


def live_scalp(head):
    """The scalp for the buttons and the brush, read again only when the head or its pose changed."""
    m, rig, bone = seat(head)
    sign = scalp_key(head, m)
    if _shapes.get('sign')!=sign:
        _shapes.clear()
        _shapes.update(sign=sign, scalp=Scalp(core26.Stage(), head))
    s = _shapes['scalp']
    s.head, s.rig = head, rig
    return s


def live_hair(head, only=None):
    """A slider needs just the selection and existing twins. No scan of the other guides."""
    h = Hair.__new__(Hair)
    h.scalp, h.was = live_scalp(head), {}
    if only is None:
        h.rows = rows_of(head)
    else:
        h.rows = {}
        for name in only:
            row = row_of(bpy.data.objects[name])
            if row['head']==head.name:
                h.rows[name] = row
                twin_name = row.get('twin')
                other = bpy.data.objects.get(twin_name) if twin_name else None
                if other and KEY in other:
                    other_row = row_of(other)
                    if other_row['head']==head.name:
                        h.rows[twin_name] = other_row
    return h


def save(hair):
    """Write what changed right away. The caller owns the undo step."""
    for n in list(hair.was):
        put(hair.scalp, n, json.dumps(hair.rows[n], separators=(',', ':')) if n in hair.rows else None)
    hair.was = {}
    # Reuse a freshly-built live collider for the first slider edit too.
    s = hair.scalp
    if not s.stage.new and not s.stage.steps and _shapes.get('scalp') is not s:
        _shapes.update(sign=scalp_key(s.head, s.m), scalp=s)


def find_head(context):
    o = context.object
    if o and KEY in o:
        return head_of(o)
    named = bpy.data.objects.get(context.window_manager.pd26_hair_head)
    if named and named.type=='MESH':
        return named
    if o and o.type=='MESH':
        return o
    raise ValueError('Choose the head first')


def chosen_locks(context):
    out = [o.name for o in context.selected_objects if KEY in o]
    if context.object and KEY in context.object and context.object.name not in out:
        out.append(context.object.name)
    return out


def show(name):
    """The lock in hand becomes the selected one, so that its sliders are in the panel."""
    o, layer = bpy.data.objects.get(name), bpy.context.view_layer
    if o and layer.objects.get(name):
        for x in list(layer.objects.selected):
            x.select_set(False)
        o.select_set(True)
        layer.objects.active = o


def alive(op):
    """Blender still runs this tool. After a crash or another file it may not."""
    return any(m.bl_idname==type(op).__name__ for w in bpy.context.window_manager.windows for m in w.modal_operators)


def hand_over(context):
    """End the tool that runs, keeping its work. Its class, or None."""
    global _running
    op, was = _running, None
    if op:
        try:
            if alive(op):
                was = type(op)
                op.end(context)
        finally:
            stop_drawing()
            _running = None
    return was


class while_running:
    """A slider or a button changes locks while a tool runs: the tool puts its lock down first and reads all of them again after."""
    def __enter__(self):
        if _running:
            _running.settle_down(push=False)

    def __exit__(self, *_):
        op = _running
        if op and op.head in bpy.data.objects:
            op.hair, op.hover, op.down = live_hair(bpy.data.objects[op.head]), None, None


class Buttons:
    """Shared by the buttons: errors become one clear line."""
    @classmethod
    def poll(cls, context):
        return context.mode=='OBJECT'

    def execute(self, context):
        try:
            with while_running():
                self.go(context)
        except ValueError as exc:
            self.report({'ERROR'}, str(exc)[:180])
            return {'CANCELLED'}
        return {'FINISHED'}


class PAINTDROP_OT_hair_do(Buttons, bpy.types.Operator):
    bl_idname = 'paintdrop.hair_do'
    bl_label = 'Hair lock'
    bl_description = 'Works on the selected locks'
    bl_options = {'REGISTER', 'UNDO'}
    what: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    count: IntProperty(name='Locks', default=3, min=1, max=40)

    def go(self, context):
        locks = chosen_locks(context)
        if not locks and self.what not in ('bake', 'cover', 'paint', 'settle', 'temple', 'reset', 'save', 'restore'):
            raise ValueError('Select a hair lock first')
        head = find_head(context)
        d, stage = dict(head=head.name, locks=locks), core26.Stage()
        if self.what in ('settle', 'temple', 'reset', 'save', 'restore'):
            from . import studio27
            action, args = studio27.button_args(self.what, context.window_manager)
            out = action(dict(head=head.name, **args), stage)
            self.report({'INFO'}, ', '.join('%s %s'%(k, v) for k, v in out.items() if not isinstance(v, (list, dict))))
        elif self.what=='grow':
            if len(locks)!=2:
                raise ValueError('Select the two locks to fill in between')
            hair_grow(dict(d, between=locks, count=self.count), stage)
        elif self.what=='freeze':
            hair_freeze(dict(d, on=not all(json.loads(bpy.data.objects[n][KEY])['lock'].get('frozen') for n in locks)), stage)
        elif self.what=='bake':
            out = hair_bake(dict(head=head.name, budget=context.window_manager.pd26_hair_budget), stage)
            self.report({'INFO'}, '%s: %d triangles'%(out['object'], out['triangles']))
        elif self.what in ('cover', 'paint'):
            from . import hair27
            if self.what=='cover':
                out = hair27.hair_cover(dict(head=head.name), stage)
                text = 'Scalp covered: %.0f %%, was %.0f %%. %d new locks'%(out['covered_percent'], out['before_percent'], len(out['added']))
            else:
                hung = [o for o in context.visible_objects if o.type=='EMPTY' and o.data and o.empty_display_type=='IMAGE']
                hung = [o for o in hung if o.select_get()] or hung
                refs = [getattr(context.window_manager, 'pd27_ref'+str(i), '') for i in range(4)]
                pictures = [n for n in refs if n] or [o.name for o in hung]
                out = hair27.paint_step(dict(head=head.name, pictures=pictures, **({'locks': locks} if len(locks)>1 else {})), stage)
                text = '%d locks painted with %d strips from %s'%(out['painted'], out['strips'], ', '.join(out['pictures']))
            self.report({'INFO'}, text)
        else:
            {'drape': hair_drape, 'mirror': hair_mirror, 'remove': hair_remove}[self.what](d, stage)
        for do, _ in stage.steps:
            do()


class Modal:
    """What Place, Style and Wind share: a timer, a drawing, and always a clean end. Starting one ends the other, the same button again ends it."""
    done = False

    @classmethod
    def poll(cls, context):
        return bool(context.area and context.area.type=='VIEW_3D')

    def invoke(self, context, event):
        global _draw, _running
        if context.mode!='OBJECT':
            self.report({'WARNING'}, 'Hair Studio needs Object Mode')
            return {'CANCELLED'}
        if hand_over(context) is type(self):
            return {'FINISHED'}
        try:
            self.head = find_head(context).name
            self.hair = live_hair(bpy.data.objects[self.head])
        except ValueError as exc:
            self.report({'ERROR'}, str(exc)[:180])
            return {'CANCELLED'}
        self.area, self.region = context.area, next(r for r in context.area.regions if r.type=='WINDOW')
        self.who = self.lock = self.solid = self.down = self.hover = None
        self.moved, self.quiet, self.session = False, 0, []
        self.timer = context.window_manager.event_timer_add(1/60, window=context.window)
        _draw = bpy.types.SpaceView3D.draw_handler_add(paint, (), 'WINDOW', 'POST_PIXEL')
        _running = self
        context.window_manager.modal_handler_add(self)
        self.area.header_text_set(self.help)
        return {'RUNNING_MODAL'}

    def end(self, context):
        global _running
        if self.done:
            return {'FINISHED'}
        self.done = True
        try:
            self.settle_down()
        finally:
            stop_drawing()
            _running = None
            context.window_manager.event_timer_remove(self.timer)
            self.area.header_text_set(None)
            self.area.tag_redraw()
        return {'FINISHED'}

    def cancel(self, context):
        self.end(context)

    def modal(self, context, event):
        if self.done:       # another hair tool took over
            return {'FINISHED', 'PASS_THROUGH'}
        try:
            if context.area is None or context.mode!='OBJECT' or event.type in {'ESC', 'RET', 'NUMPAD_ENTER'} and event.value=='PRESS':
                return self.end(context)
            xy = event.mouse_x-self.region.x, event.mouse_y-self.region.y
            if event.type=='TIMER':
                self.tick()
                return {'PASS_THROUGH'}
            over = any(r.type!='WINDOW' and r.width>1 and r.x<=event.mouse_x<r.x+r.width and r.y<=event.mouse_y<r.y+r.height for r in self.area.regions)
            inside = 0<=xy[0]<self.region.width and 0<=xy[1]<self.region.height and not over
            if not inside and not self.down:
                return {'PASS_THROUGH'}
            return self.act(context, event, xy)
        except Exception as exc:
            self.report({'WARNING'}, str(exc)[:180])
            if not isinstance(exc, ValueError):
                return self.end(context)
            return {'RUNNING_MODAL'}

    def ray(self, xy):
        from bpy_extras import view3d_utils as vu
        rv = self.area.spaces.active.region_3d
        return np.array(vu.region_2d_to_origin_3d(self.region, rv, xy)), np.array(vu.region_2d_to_vector_3d(self.region, rv, xy))

    def under(self, xy, point):
        """The mouse in space, as far away as `point`."""
        o, r = self.ray(xy)
        look = np.array(self.area.spaces.active.region_3d.view_rotation.to_matrix())[:, 2]
        return o+r*(((np.asarray(point)-o)@look)/(r@look))

    def screen(self, points):
        from bpy_extras import view3d_utils as vu
        rv = self.area.spaces.active.region_3d
        return [vu.location_3d_to_region_2d(self.region, rv, p.tolist()) for p in np.asarray(points)]

    def hold(self, name):
        self.settle_down()
        self.who, self.lock = name, self.hair.lock(name)
        self.solid = self.hair.collider(but=[name], clear=self.hair.rows[name].get('keep_clear'))
        self.quiet = 0
        show(name)

    def wheel(self, event):
        """Wheel: length. With Shift: width."""
        key = 'width' if event.shift else 'length'
        _, low, high = SLIDERS[key]
        value = float(np.clip(self.lock.settings[key]*(1.06 if event.type=='WHEELUPMOUSE' else 1/1.06), low, high))
        reshape(self.lock, dict(self.lock.settings, **{key: value}))
        self.area.tag_redraw()
        self.quiet = 0

    def tick(self):
        """Some milliseconds of falling. A lock that came to rest costs nothing."""
        if not self.lock or self.quiet>90 and not self.down:
            return
        t, was = time.perf_counter(), self.lock.x.copy()
        for _ in range(3):
            strand26.step(self.lock, self.solid)
            if time.perf_counter()-t>TICK/4:
                break
        self.quiet = self.quiet+1 if np.abs(self.lock.x-was).max()<2e-5 else 0
        fill(bpy.data.objects[self.who].data, built(self.hair.scalp, self.lock))
        self.area.tag_redraw()

    def settle_down(self, push=True):
        """The lock in hand becomes final: written to its object, twin included, one undo step."""
        if not self.lock:
            return
        name, lock = self.who, self.lock
        self.who = self.lock = None
        if name not in bpy.data.objects:
            return
        self.hair.keep(name, lock, dirty=True)
        other = self.hair.rows[name].get('twin')
        if other in self.hair.rows:
            follow(self.hair, [name])
        elif bpy.context.window_manager.pd26_hair_mirror:
            twin(self.hair, name)
        save(self.hair)
        if push:
            bpy.ops.ed.undo_push(message='Hair lock')


class PAINTDROP_OT_hair_place(Modal, bpy.types.Operator):
    bl_idname = 'paintdrop.hair_place'
    bl_label = 'Place locks'
    bl_description = 'Click the scalp to root a lock there. Drag to give it direction and length. It falls while you watch'
    help = 'Click: new lock   |   Drag: direction and length   |   Wheel: length   |   Shift+Wheel: width   |   Ctrl+Z: take the last one back   |   Esc: done'

    def act(self, context, event, xy):
        if event.type=='LEFTMOUSE' and event.value=='PRESS':
            self.settle_down()
            found = self.hair.scalp.hit(*self.ray(xy))
            if not found:
                return {'PASS_THROUGH'}
            p, n = found
            preset = context.window_manager.pd26_hair_preset
            self.solid = self.hair.collider()
            settings = {k: getattr(context.window_manager.pd27_new_lock, k) for k in SLIDERS}
            self.lock = strand26.place(self.solid, p, n, settings, -self.hair.scalp.up, self.hair.scalp.flow(p, n))
            self.who, number = self.hair.new_name()
            self.hair.keep(self.who, self.lock, n=number, preset=preset, keep_clear=[], material=context.window_manager.pd26_hair_material or None)
            save(self.hair)
            self.session.append(self.who)
            show(self.who)
            self.down, self.moved, self.quiet = xy, False, 0
        elif event.type=='MOUSEMOVE' and self.down:
            if self.moved or np.hypot(xy[0]-self.down[0], xy[1]-self.down[1])>8:
                self.moved = True
                root, normal = self.lock.root, self.lock.normal
                way = self.under(xy, root)-root
                s = dict(self.lock.settings, length=float(np.clip(np.linalg.norm(way), .01, 2)))
                self.lock = strand26.place(self.solid, root, normal, s, -self.hair.scalp.up, unit(way))
                self.quiet = 0
        elif event.type=='LEFTMOUSE' and event.value=='RELEASE':
            self.down = None
        elif event.type in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'} and self.lock:
            self.wheel(event)
        elif event.type=='Z' and event.value=='PRESS' and event.ctrl:
            self.take_back()
        else:
            return {'PASS_THROUGH'}
        return {'RUNNING_MODAL'}

    def take_back(self):
        self.who = self.lock = self.down = None
        while self.session:
            n = self.session.pop()
            if n in self.hair.rows:
                other = self.hair.rows[n].get('twin')
                self.hair.drop(n)
                if other in self.hair.rows:
                    self.hair.drop(other)
                save(self.hair)
                bpy.ops.ed.undo_push(message='Take back hair lock')
                break


class PAINTDROP_OT_hair_style(Modal, bpy.types.Operator):
    bl_idname = 'paintdrop.hair_style'
    bl_label = 'Style locks'
    bl_description = 'Pull a lock at any point, the rest follows. Click a point to pin it'
    help = 'Drag: pull   |   Click: pin   |   R: fall   |   F: freeze   |   Wheel: length   |   Shift+Wheel: width   |   Esc: done'

    def nearest(self, xy):
        best = None
        for n in self.hair.rows:
            x = self.lock.x if n==self.who else self.hair.lock(n).x
            for i, p in enumerate(self.screen(x)):
                if i and p is not None:
                    d = np.hypot(p[0]-xy[0], p[1]-xy[1])
                    if d<40 and (best is None or d<best[0]):
                        best = d, n, i
        return best and best[1:]

    def act(self, context, event, xy):
        if event.type=='MOUSEMOVE':
            if self.down:
                if self.moved or np.hypot(xy[0]-self.down[0], xy[1]-self.down[1])>4:
                    self.moved, self.quiet = True, 0
                    to = self.under(xy, self.lock.x[self.hover[1]])
                    strand26.grab(self.lock, self.hover[1], to)
                    self.lock.held = self.hover[1], to
            else:
                self.hover = self.nearest(xy)
                self.area.tag_redraw()
                return {'PASS_THROUGH'}
        elif event.type=='LEFTMOUSE' and event.value=='PRESS':
            self.hover = self.nearest(xy)
            if not self.hover:
                return {'PASS_THROUGH'}
            if self.hair.rows[self.hover[0]]['lock'].get('frozen'):
                raise ValueError('This lock is frozen. F frees it')
            if self.who!=self.hover[0]:
                self.hold(self.hover[0])
            self.down, self.moved = xy, False
        elif event.type=='LEFTMOUSE' and event.value=='RELEASE' and self.down:
            self.down, i, self.quiet = None, self.hover[1], 0
            self.lock.held = None
            if not self.moved:
                pin(self.lock, i)
        elif event.type in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'} and (self.lock or self.hover):
            if not self.lock:
                if self.hair.rows[self.hover[0]]['lock'].get('frozen'):
                    return {'PASS_THROUGH'}
                self.hold(self.hover[0])
            self.wheel(event)
        elif event.type in {'R', 'F'} and event.value=='PRESS' and self.hover:
            n = self.hover[0]
            if event.type=='R':
                if self.who!=n:
                    self.hold(n)
                strand26.settle(self.lock, self.solid, .3)
                self.quiet = 0
            else:
                self.settle_down()
                lock = self.hair.lock(n)
                lock.frozen = not lock.frozen
                self.hair.keep(n, lock)
                save(self.hair)
                bpy.ops.ed.undo_push(message='Freeze hair lock')
        else:
            return {'PASS_THROUGH'}
        return {'RUNNING_MODAL'}


class PAINTDROP_OT_hair_comb(Modal, bpy.types.Operator):
    bl_idname = 'paintdrop.hair_comb'
    bl_label = 'Comb locks'
    bl_description = 'Sweep nearby loose guides together. The roots and pinned points stay put'
    help = 'Drag: comb nearby locks   |   Wheel: length   |   Shift+Wheel: width   |   Esc: done'
    nearest = PAINTDROP_OT_hair_style.nearest
    stroke = None

    def begin_stroke(self, xy, radius):
        """Take one sample per nearby visible lock. A stroke is measured from these starting positions."""
        self.settle_down()
        self.hover = self.nearest(xy)
        if not self.hover:
            return False
        name, i = self.hover
        self.anchor = self.hair.lock(name).x[i]
        look = np.array(self.area.spaces.active.region_3d.view_rotation.to_matrix())[:, 2]
        self.stroke = {}
        for n, row in self.hair.rows.items():
            if row['lock'].get('frozen'):
                continue
            lock = self.hair.lock(n)
            dist = np.array([np.hypot(p[0]-xy[0], p[1]-xy[1]) if p is not None else np.inf for p in self.screen(lock.x)])
            dist[0] = np.inf
            dist[np.abs((lock.x-self.anchor)@look)>self.hair.scalp.radius*.65] = np.inf
            j = dist.argmin()
            if dist[j]<radius:
                self.stroke[n] = lock, j, strand26.smooth(1-dist[j]/radius)
        if not self.stroke:
            self.stroke = None
            return False
        self.down, self.moved = xy, False
        return True

    def comb(self, xy):
        delta = self.under(xy, self.anchor)-self.under(self.down, self.anchor)
        s = self.hair.scalp
        if not self.moved and np.linalg.norm(delta)<.0002:
            return
        self.moved = True
        for n, (lock, j, weight) in self.stroke.items():
            t = np.linspace(0, 1, len(lock.x))
            w = weight*strand26.smooth(t/t[j])
            for pin_index in lock.pins:
                w *= strand26.smooth(np.abs(t-t[pin_index])/.22)
            x = s.solid.push(lock.x+w[:, None]*delta, strand26.clearance(lock.settings, len(t)))
            x[w==0] = lock.x[w==0]
            new = self.hair.lock(n)
            new.x, new.guide = x, lock.guide+(x-lock.x)
            new.settings['length'] = float(np.linalg.norm(np.diff(new.guide, axis=0), axis=1).sum())
            self.hair.keep(n, new, dirty=True)
            fill(bpy.data.objects[n].data, built(s, new))
        self.area.tag_redraw()

    def settle_down(self, push=True):
        if self.stroke:
            if self.moved:
                follow(self.hair, list(self.stroke))
                save(self.hair)
                if push:
                    bpy.ops.ed.undo_push(message='Comb hair')
            self.stroke = self.down = None
        super().settle_down(push)

    def act(self, context, event, xy):
        if event.type=='LEFTMOUSE' and event.value=='PRESS':
            if not self.begin_stroke(xy, context.window_manager.pd27_comb_radius):
                return {'PASS_THROUGH'}
        elif event.type=='MOUSEMOVE' and self.stroke:
            self.comb(xy)
        elif event.type=='LEFTMOUSE' and event.value=='RELEASE' and self.stroke:
            self.settle_down()
        elif event.type in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'} and not self.stroke:
            self.hover = self.nearest(xy)
            if not self.hover or self.hair.rows[self.hover[0]]['lock'].get('frozen'):
                return {'PASS_THROUGH'}
            if self.who!=self.hover[0]:
                self.hold(self.hover[0])
            self.wheel(event)
        else:
            return {'PASS_THROUGH'}
        return {'RUNNING_MODAL'}


class PAINTDROP_OT_hair_wind(Modal, bpy.types.Operator):
    bl_idname = 'paintdrop.hair_wind'
    bl_label = 'Wind'
    bl_description = 'Shows the loose locks in the wind. Esc puts everything back'
    help = 'Wind preview   |   Esc: back to the resting shape'

    def act(self, context, event, xy):
        return {'PASS_THROUGH'}

    def tick(self):
        s = self.hair.scalp
        if not self.session:
            self.session = [(n, self.hair.lock(n)) for n, r in self.hair.rows.items() if not r['lock'].get('frozen')]
            self.solid, self.at, self.since = self.hair.collider(), 0, time.perf_counter()
            if not self.session:
                raise ValueError('All locks are frozen')
        t = time.perf_counter()
        wind = (s.right*(.7+.5*np.sin((t-self.since)*2.3))-s.face*.5+s.up*.2*np.sin((t-self.since)*3.7))*4
        for _ in self.session:
            n, lock = self.session[self.at%len(self.session)]
            self.at += 1
            strand26.step(lock, self.solid, wind=wind)
            fill(bpy.data.objects[n].data, built(s, lock))
            if time.perf_counter()-t>TICK:
                break
        self.area.tag_redraw()

    def settle_down(self, push=True):
        for n, _ in self.session:
            if n in bpy.data.objects:
                put(self.hair.scalp, n, bpy.data.objects[n][KEY])
        self.session = []


def stop_drawing():
    global _draw
    if _draw:
        bpy.types.SpaceView3D.draw_handler_remove(_draw, 'WINDOW')
        _draw = None


def paint():
    """Points of the lock in hand, its pins and the point under the mouse."""
    op = _running
    if not op or bpy.context.area!=op.area:
        return
    import gpu
    from gpu_extras.batch import batch_for_shader
    from gpu_extras.presets import draw_circle_2d
    name = op.who or op.hover and op.hover[0]
    if not name or name not in op.hair.rows:
        return
    lock = op.lock or op.hair.lock(name)
    import blf
    settings = lock.settings
    blf.size(0, 14)
    blf.position(0, 72, 44, 0)
    blf.color(0, 1., 1., 1., 1.)
    blf.draw(0, 'Length %.1f mm   Width %.1f mm   Curl %.2f   Root %.2f'%(
        settings['length']*1000, settings['width']*1000, settings['curl'], settings['bulb']))
    xy = op.screen(lock.x)
    line = [p for p in xy if p is not None]
    gpu.state.blend_set('ALPHA')
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    shader.uniform_float('color', (.35, .8, 1, .8))
    batch_for_shader(shader, 'LINE_STRIP', dict(pos=line)).draw(shader)
    pins = lock.pins
    for i, p in enumerate(xy):
        if p is not None:
            hot = op.hover and op.hover==(name, i)
            draw_circle_2d(p, (1, .75, .2, 1) if i in pins else (.35, .8, 1, 1), 8 if hot else 5 if i in pins else 2.5)
    gpu.state.blend_set('NONE')


# ---------------------------------------------------------------- sliders and panel

SLIDERS = dict(length=('Length', .01, 1.5), width=('Width', .001, .2), thickness=('Thickness', .001, .1), taper=('Taper', 0., 1.), tip=('Tip', 0., 1.), stiffness=('Stiffness', 0., 1.),
               lift=('Lift', 0., 1.), curl=('Curl', 0., 1.), curl_size=('Curl size', .002, .2), wave=('Wave', -1., 1.), twist=('Twist', -3., 3.), weight=('Weight', 0., 3.),
               forks=('Child tips', 0, 2), split=('Fork position', .35, .76), sweep=('Tip sweep', -1., 1.),
               bulb=('Full root', 0., 1.), clump=('Clump', 0., 1.), braid=('Braid', 0., 1.), points=('Points', 4, 40), sides=('Sides', 2, 12), gap=('Gap', 0., .02))
_whole = 'points', 'sides', 'forks'


def getter(key):
    def get(self):
        try:
            if isinstance(self.id_data, bpy.types.WindowManager):
                preset = self.id_data.pd26_hair_preset
                return self.get(preset+'_'+key, options(preset)[key])
            if _running and _running.who==self.id_data.name and _running.lock:
                return _running.lock.settings[key]
            return json.loads(self.id_data[KEY])['lock']['settings'][key]
        except KeyError:
            return strand26.DEFAULTS[key]
    return get


def setter(key):
    def put_value(self, value):
        o = self.id_data
        if isinstance(o, bpy.types.WindowManager):
            self[o.pd26_hair_preset+'_'+key] = value
            return
        if KEY not in o:
            return
        with while_running():
            selection = {o.name, *chosen_locks(bpy.context)}
            hair = live_hair(head_of(o), None if key=='lift' else selection)
            chosen = [n for n in selection if n in hair.rows and not hair.rows[n]['lock'].get('frozen')]
            changed = []
            for n in chosen:
                lock = hair.lock(n)
                if abs(lock.settings[key]-value)<1e-7:
                    continue
                change(hair, n, lock, {key: value})
                hair.keep(n, lock, dirty=True)
                changed.append(n)
            follow(hair, changed)
            save(hair)
    return put_value


def lock_settings():
    fields = {}
    for k, (label, lo, hi) in SLIDERS.items():
        kind = IntProperty if k in _whole else FloatProperty
        more = {} if k in _whole else dict(precision=3, step=1)
        fields[k] = kind(name=label, soft_min=lo, soft_max=hi, min=lo if k in _whole or lo>=0 else -100, get=getter(k), set=setter(k), **more)
    return type('PAINTDROP_PG_hair_lock', (bpy.types.PropertyGroup,), dict(__annotations__=fields))


def draw(layout, context):
    wm, o = context.window_manager, context.object
    layout.prop_search(wm, 'pd26_hair_head', bpy.data, 'objects', text='Head')
    row = layout.row(align=True)
    row.prop(wm, 'pd26_hair_preset', text='')
    row.prop(wm, 'pd26_hair_mirror', toggle=True)
    layout.prop_search(wm, 'pd26_hair_material', bpy.data, 'materials', text='Material')
    row = layout.row(align=True)
    row.scale_y = 1.3
    for cls, label, icon in ((PAINTDROP_OT_hair_place, 'Place', 'ADD'), (PAINTDROP_OT_hair_style, 'Style', 'HAND'), (PAINTDROP_OT_hair_comb, 'Comb', 'BRUSH_DATA'), (PAINTDROP_OT_hair_wind, 'Wind', 'FORCE_WIND')):
        row.operator(cls.bl_idname, text=label, icon=icon, depress=type(_running) is cls)

    if isinstance(_running, PAINTDROP_OT_hair_comb):
        layout.prop(wm, 'pd27_comb_radius')

    def button(row, what, label):
        row.operator('paintdrop.hair_do', text=label).what = what
    row = layout.row(align=True)
    button(row, 'drape', 'Drape'); button(row, 'freeze', 'Freeze'); button(row, 'mirror', 'Mirror')
    row = layout.row(align=True)
    button(row, 'grow', 'Fill between'); button(row, 'remove', 'Delete')
    row = layout.row(align=True)
    button(row, 'cover', 'Cover scalp'); button(row, 'paint', 'Paint from picture')
    from . import studio27
    studio27.draw(layout, context, button)
    box = layout.box()
    if o and KEY in o:
        frozen = json.loads(o[KEY])['lock'].get('frozen')
        box.label(text=o.name+(' (frozen)' if frozen else ''))
        settings = o.pd26_hair
        count = len(chosen_locks(context))
        if count>1:
            box.label(text='%d selected, frozen locks stay put'%count)
    else:
        box.label(text='Next lock')
        settings, frozen = wm.pd27_new_lock, False
    col = box.column(align=True)
    col.enabled = not frozen and context.mode=='OBJECT'
    for k in SLIDERS:
        if k in ('split','sweep') and not settings.forks:
            continue
        col.prop(settings, k)
    if settings.forks and (settings.sides<8 or settings.points<9 or settings.braid>.5):
        col.label(text='Child tips need 8 sides, 9 points and no braid')
    locks = [x for x in context.view_layer.objects if KEY in x]
    n = sum(len(p.vertices)-2 for x in locks for p in x.data.polygons) if sum(len(x.data.polygons) for x in locks)<4000 else sum(2*len(x.data.polygons) for x in locks)
    layout.prop(wm, 'pd26_hair_budget')
    row = layout.row()
    row.alert = n>wm.pd26_hair_budget
    row.label(text='%d locks, %d triangles%s'%(len(locks), n, ': over the budget' if row.alert else ''), icon='ERROR' if row.alert else 'NONE')
    button(layout.row(), 'bake', 'Bake one mesh')


class PAINTDROP_PT_hair_live(bpy.types.Panel):
    bl_label = 'Hair Studio Live'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Paintdrop'
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        draw(self.layout, context)


OPS = dict(hair_place=hair_place, hair_set=hair_set, hair_drape=hair_drape, hair_grow=hair_grow, hair_mirror=hair_mirror, hair_freeze=hair_freeze,
           hair_remove=hair_remove, hair_fit_view=hair_fit_view, hair_bake=hair_bake, hair_list=hair_list)
READS = {'hair_list'}
_classes = [PAINTDROP_OT_hair_do, PAINTDROP_OT_hair_place, PAINTDROP_OT_hair_style, PAINTDROP_OT_hair_comb, PAINTDROP_OT_hair_wind, PAINTDROP_PT_hair_live]
_group = None


def register():
    global _group
    _group = lock_settings()
    for c in [_group]+_classes:
        bpy.utils.register_class(c)
    bpy.types.Object.pd26_hair = PointerProperty(type=_group)
    wm = bpy.types.WindowManager
    wm.pd26_hair_head = StringProperty(name='Head', description='The head the locks grow on. Empty: the active object')
    wm.pd26_hair_material = StringProperty(name='Material', description='A hair material of yours. Empty: a simple one is made')
    wm.pd26_hair_preset = EnumProperty(name='Kind', items=[(k, k.capitalize(), '') for k in strand26.PRESETS])
    wm.pd26_hair_mirror = BoolProperty(name='Mirror', description='Every lock gets a twin on the other side of the head')
    wm.pd26_hair_budget = IntProperty(name='Triangle budget', default=40000, min=500, max=1000000)
    wm.pd27_new_lock = PointerProperty(type=_group)
    wm.pd27_comb_radius = IntProperty(name='Comb radius (px)', default=64, min=12, max=240)
    from . import studio27
    studio27.register()


def unregister():
    global _running
    stop_drawing()
    _running = None
    _shapes.clear()
    wm = bpy.types.WindowManager
    for k in ('head', 'material', 'preset', 'mirror', 'budget'):
        delattr(wm, 'pd26_hair_'+k)
    from . import studio27
    studio27.unregister()
    del wm.pd27_new_lock
    del wm.pd27_comb_radius
    del bpy.types.Object.pd26_hair
    for c in reversed([_group]+_classes):
        bpy.utils.unregister_class(c)
