"""Portrait Studio: one stage for several corrections, one approval, one undo step.

A step never writes to the scene. It reads through Stage, which already holds the result of the steps before it,
and returns sparse edits. The artist approves the whole batch. Later strokes survive applying and taking back."""
import hashlib
import json
import uuid

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

KEEP = 32
PREFIX = 'pt26-'
_jobs = {}
_pending = None
REGIONS = ('forehead', 'brows', 'eye_l', 'eye_r', 'nose', 'cheeks', 'mouth', 'chin', 'jaw', 'ear_l', 'ear_r', 'neck', 'back')


def mesh(name, what='mesh'):
    o = bpy.data.objects.get(name) if isinstance(name, str) else name
    if not o or o.type!='MESH':
        raise ValueError('There is no %s named %r'%(what, name))
    return o


def read(seq, field='co', size=3):
    a = np.empty(len(seq)*size, np.float32)
    seq.foreach_get(field, a)
    return a.reshape(-1, size) if size>1 else a


def block_of(o, block=None):
    """None is the shape everything else builds on: the basis, or the plain mesh."""
    keys = o.data.shape_keys
    if block is None:
        return keys.key_blocks[0].data if keys else o.data.vertices
    if not keys or block not in keys.key_blocks:
        raise ValueError('%s has no expression named %s'%(o.name, block))
    return keys.key_blocks[block].data


def topology(o):
    m = o.data
    a = np.empty(len(m.loops), np.int32)
    m.loops.foreach_get('vertex_index', a)
    return hashlib.blake2b(a.tobytes(), digest_size=8, key=str(len(m.vertices)).encode()).hexdigest()


def triangles(o):
    m = o.data
    m.calc_loop_triangles()
    a = np.empty(len(m.loop_triangles)*3, np.int32)
    m.loop_triangles.foreach_get('vertices', a)
    return a.reshape(-1, 3)


def why_not(o, key=None):
    """Why an edit of this object would go wrong or stay unseen. None when it is fine."""
    if o.library or o.data.library:
        return 'it comes from another file'
    if o.name not in bpy.context.view_layer.objects:
        return 'it is not in this view layer'
    if not o.visible_get():
        return 'it is hidden'
    keys = o.data.shape_keys
    if keys and not keys.use_relative:
        return 'its expressions are absolute'
    if key and keys:
        k = keys.key_blocks.get(key)
        if not k:
            return 'it has no expression named '+key
        if k.mute:
            return 'the expression %s is muted'%key
        if getattr(k, 'lock_shape', False):
            return 'the expression %s is locked'%key
    return None


def brush_warnings(o):
    """What a sculpt brush would silently do wrong on this object now."""
    out = []
    keys = o.data.shape_keys
    k = o.active_shape_key
    if keys and k and k!=keys.key_blocks[0] and (k.mute or k.value<.999) and not o.show_only_shape_key:
        out.append('Brushes change the expression "%s", which is shown at %d%%'%(k.name, 0 if k.mute else round(k.value*100)))
    mask = o.data.attributes.get('.sculpt_mask')
    if mask:
        a = np.empty(len(mask.data), np.float32)
        mask.data.foreach_get('value', a)
        if len(a) and a.min()>.99:
            out.append('Everything is masked')
    if not o.visible_get():
        out.append('The object is hidden')
    if o.data.users>1:
        out.append('%d objects share this mesh'%o.data.users)
    return out


def skin_matrices(o):
    """Per vertex 4x4 from the object's own space to the posed world, as the armature modifier does it."""
    base = np.array(o.matrix_world, np.float64)
    n = len(o.data.vertices)
    mod = next((m for m in o.modifiers if m.type=='ARMATURE' and m.object and m.show_viewport), None)
    if not mod or not mod.use_vertex_groups:
        return np.broadcast_to(base, (n, 4, 4))
    rig = mod.object
    rw = np.array(rig.matrix_world)
    to_rig = np.linalg.inv(rw)@base
    bones = {}
    for g in o.vertex_groups:
        b = rig.pose.bones.get(g.name)
        if b and b.bone.use_deform:
            bones[g.index] = rw@np.array(b.matrix)@np.linalg.inv(np.array(b.bone.matrix_local))@to_rig
    if not bones or rig.data.pose_position=='REST':
        return np.broadcast_to(base, (n, 4, 4))
    total, out = np.zeros(n), np.zeros((n, 4, 4))
    at, who, how = [], [], []
    for v in o.data.vertices:
        for g in v.groups:
            if g.weight>0 and g.group in bones:
                at.append(v.index); who.append(g.group); how.append(g.weight)
    at, who, how = np.array(at, int), np.array(who, int), np.array(how)
    for g, m in bones.items():
        on = who==g
        if on.any():
            np.add.at(out, at[on], how[on][:, None, None]*m)
    np.add.at(total, at, how)
    loose = total<1e-6
    out[~loose] /= total[~loose][:, None, None]
    out[loose] = base
    return out


class Stage:
    """The scene as it will be after the steps so far. Nothing here writes to Blender."""
    def __init__(self):
        self.new = {}       # (object name, block name or None) -> coordinates
        self.old = {}
        self.skin = {}
        self.steps = []     # (do, undo) pairs for things that are not coordinates
        self.report = []

    def coords(self, o, block=None):
        """Own-space coordinates of the basis (None) or of one expression. A copy."""
        o = mesh(o)
        key = o.name, self.name(o, block)
        if key not in self.new:
            return read(block_of(o, key[1])).copy()
        return self.new[key].copy()

    @staticmethod
    def name(o, block):
        keys = o.data.shape_keys
        return None if keys and block==keys.key_blocks[0].name else block

    def blocks(self, o):
        """Names of all expressions except the basis."""
        keys = mesh(o).data.shape_keys
        return [k.name for k in keys.key_blocks[1:]] if keys else []

    def edit(self, o, ids, delta, block=None):
        """Move vertices by `delta` in the object's own space. On the basis every expression follows, so its own movement stays."""
        o = mesh(o)
        ids, delta = np.asarray(ids, np.int64), np.asarray(delta, np.float32).reshape(-1, 3)
        if len(ids)!=len(delta) or not np.isfinite(delta).all():
            raise ValueError('Broken edit for '+o.name)
        block = self.name(o, block)
        for b in [block]+(self.blocks(o) if block is None else []):
            key = o.name, b
            if key not in self.new:
                self.old[key] = read(block_of(o, b)).copy()
                self.new[key] = self.old[key].copy()
            self.new[key][ids] += delta

    def also(self, do, undo):
        """Something that is not a coordinate, such as a material switch. Both take no arguments."""
        self.steps.append((do, undo))

    def matrices(self, o):
        o = mesh(o)
        if o.name not in self.skin:
            self.skin[o.name] = skin_matrices(o)
        return self.skin[o.name]

    def shape(self, o, values=None):
        """Own-space shape with the expressions mixed in: as shown now, or with `values` such as {'blink': 1}."""
        o = mesh(o)
        base = self.coords(o).astype(np.float64)
        keys = o.data.shape_keys
        out = base.copy()
        for k in (keys.key_blocks[1:] if keys else []):
            v = (values.get(k.name, 0.) if values is not None else 0. if k.mute else k.value)
            if v:
                rel = self.coords(o, k.relative_key.name)
                out += v*(self.coords(o, k.name)-rel)
        return out

    def world(self, o, values=None, posed=True):
        """World coordinates in the present pose, or at rest with posed=False."""
        o = mesh(o)
        a = self.shape(o, values)
        m = self.matrices(o) if posed else np.broadcast_to(np.array(o.matrix_world), (len(a), 4, 4))
        return np.einsum('nij,nj->ni', m[:, :3, :3], a)+m[:, :3, 3]

    def to_own(self, o, delta, posed=True):
        """World-space displacements of all vertices of `o`, back in its own space."""
        o = mesh(o)
        m = self.matrices(o) if posed else np.broadcast_to(np.array(o.matrix_world), (len(delta), 4, 4))
        return np.linalg.solve(np.broadcast_to(m[:, :3, :3], (len(delta), 3, 3)), np.asarray(delta, float)[:, :, None])[:, :, 0]

    def tree(self, o, values=None, posed=True):
        return BVHTree.FromPolygons(self.world(o, values, posed).tolist(), triangles(mesh(o)).tolist())


def facing(o):
    """+1 when the face looks along +Y in its own rest space, -1 for -Y: from the scene's setting, else from what the expressions move, else from the eyes."""
    known = bpy.context.scene.get('pd21_forward')
    if known in ('+Y', '-Y'):
        return 1. if known=='+Y' else -1.
    o = mesh(o)
    a = read(block_of(o)).astype(float)
    keys = o.data.shape_keys
    if keys:
        size = sum(np.linalg.norm(read(k.data)-read(k.relative_key.data), axis=1) for k in keys.key_blocks[1:])
        if np.sum(size)>1e-6:
            up = a[:, 2]>np.average(a[:, 2], weights=size)-.02
            return 1. if np.average(a[:, 1], weights=size)>np.median(a[up, 1]) else -1.
    tail = o.name.rsplit(' | ', 1)[-1]
    eyes = [e for e in bpy.context.scene.objects if e.type=='MESH' and 'eye' in e.name.lower() and e.name.rsplit(' | ', 1)[-1]==tail and e!=o]
    if eyes:
        back = np.linalg.inv(np.array(o.matrix_world))
        y = np.mean([(back@np.array(e.matrix_world)@[*np.mean([c[:] for c in e.bound_box], axis=0), 1])[1] for e in eyes])
        return 1. if y>np.median(a[:, 1]) else -1.
    return -1.


def frame(o, forward=None):
    """Head axes in world space from its rig and pose: origin (between the ears), X to the character's own right, Y towards the face, Z up.
    Returns (origin, 3x3 rows x,y,z). The bone that carries most of the head decides, so a lowered or turned head keeps its own axes."""
    o = mesh(o)
    turn = (1. if forward=='+Y' else -1.) if forward else facing(o)
    m = np.median(skin_matrices(o), axis=0)
    r = m[:3, :3]/np.linalg.norm(m[:3, :3], axis=0)
    a = read(block_of(o))
    middle = np.array([(a[:, 0].min()+a[:, 0].max())/2, np.median(a[:, 1]), np.median(a[:, 2]), 1.])
    axes = np.array([r@[turn, 0, 0], r@[0, turn, 0], r@[0, 0, 1.]])
    return (m@middle)[:3], axes


def settings(o, change=None):
    """Portrait settings of one character's head: marks, locks, mirror. They live on the head and travel with the file."""
    o = mesh(o)
    data = json.loads(o.get('pd26') or '{}')
    if change:
        for k, v in change.items():
            if v is None:
                data.pop(k, None)
            else:
                data[k] = v
        o['pd26'] = json.dumps(data, separators=(',', ':'))
    return data


def gaps(points, tree, reach=.02):
    """Signed distance of points to a surface: negative is inside. Points further than `reach` count as `reach`."""
    out = np.full(len(points), reach)
    for i, p in enumerate(np.asarray(points, float)):
        q, n, _, d = tree.find_nearest(p.tolist(), reach)
        if q is not None:
            out[i] = d if (p-np.array(q))@np.array(n)>=0 else -d
    return out


# ---------------------------------------------------------------- jobs

def finish(stage, title, report=None, again=None):
    """Turn a stage into a preview the artist can approve. `again(design)` recomputes one patch after a conflict."""
    rows = []
    for key, new in stage.new.items():
        old = stage.old[key]
        ids = np.flatnonzero((new!=old).any(1))
        if len(ids):
            rows.append(dict(object=key[0], block=key[1], ids=ids, old=old[ids], new=new[ids]))
    objects = {}
    for r in rows:
        o = mesh(r['object'])
        reason = why_not(o, r['block'])
        if reason:
            raise ValueError('%s cannot be changed: %s'%(o.name, reason))
        if r['block'] is None:
            size = float(np.linalg.norm(r['new']-r['old'], axis=1).max())*1000*abs(o.matrix_world.to_scale()[0])
            objects[o.name] = [len(r['ids']), round(size, 2)]
        else:
            objects.setdefault(o.name, [0, 0.])
    job = PREFIX+uuid.uuid4().hex[:8]
    while len(_jobs)>=KEEP:
        _jobs.pop(next((k for k, j in _jobs.items() if j['state'] not in ('applied',)), next(iter(_jobs))))
    _jobs[job] = dict(job=job, title=title, state='ready' if rows or stage.steps else 'checked', rows=rows, steps=list(stage.steps), again=again,
                      topo={n: topology(mesh(n)) for n in {r['object'] for r in rows}}, since=uuid.uuid4().hex[:6])
    out = dict(job=job, state=_jobs[job]['state'])
    if objects:
        out['moves'] = {k: dict(points=v[0], max_mm=v[1]) for k, v in objects.items()}
    return dict(out, **(report or {}))


def shown(job):
    """The preview as (object name, ids, new own-space coordinates) of the basis, for drawing it over the model."""
    return [(r['object'], r['ids'], r['new']) for r in _jobs[job]['rows'] if r['block'] is None]


def in_use(name):
    o = mesh(name)
    return any(x.mode!='OBJECT' for x in bpy.data.objects if x.type=='MESH' and x.data==o.data)


def put(seq, ids, points):
    a = read(seq)
    a[ids] = points
    seq.foreach_set('co', a.ravel())


def write(rows):
    touched = set()
    for name, block, ids, points in rows:
        o = mesh(name)
        put(block_of(o, block), ids, points)
        if block is None and o.data.shape_keys:
            put(o.data.vertices, ids, points)
        touched.add(name)
    for name in touched:
        o = mesh(name)
        o.data.update()
        o.update_tag()


class PAINTDROP_OT_portrait_change(bpy.types.Operator):
    bl_idname = 'paintdrop.portrait_change'
    bl_label = 'Paintdrop Portrait'
    bl_options = {'UNDO', 'INTERNAL'}

    def execute(self, context):
        try:
            _pending['fn']()
        except Exception as exc:
            _pending['error'] = exc
            return {'CANCELLED'}
        return {'FINISHED'}


def once(fn):
    """One undo step in Object Mode. While another object is sculpted the change goes in directly: take it back with rollback."""
    global _pending
    if bpy.context.mode!='OBJECT':
        fn()
        return False
    _pending = dict(fn=fn)
    try:
        bpy.ops.paintdrop.portrait_change('EXEC_DEFAULT', True)
        if 'error' in _pending:
            raise _pending['error']
    finally:
        _pending = None
    return True


def apply(j):
    from . import live
    if live.busy():
        return dict(job=j['job'], state='waiting', reason='Finish the stroke first')
    used = [n for n in j['topo'] if in_use(n)]
    if used:
        return dict(job=j['job'], state='waiting', reason='%s is being sculpted. Leave Sculpt Mode there and apply again'%used[0])
    for n, t in j['topo'].items():
        if topology(mesh(n))!=t:
            j['state'] = 'failed'
            return dict(job=j['job'], state='failed', reason=n+' has a new mesh. Ask again')
    drift, worst = 0, 0.
    for r in j['rows']:
        now = read(block_of(mesh(r['object']), r['block']))[r['ids']]
        off = np.linalg.norm(now-r['old'], axis=1)
        moved = off>1e-7
        if moved.any():
            # The stroke stays. The correction goes on top of it.
            r['new'][moved] += now[moved]-r['old'][moved]
            r['old'][moved] = now[moved]
            if r['block'] is None:
                drift += int(moved.sum()); worst = max(worst, float(off.max()))
    if drift:
        j['since'] = uuid.uuid4().hex[:6]
        return dict(job=j['job'], state='conflict', since=j['since'], stroke=dict(points=drift, max_mm=round(worst*1000, 2)),
                    reason='You changed %d of these points meanwhile. The preview was recomputed on top of your stroke. Apply again to accept it'%drift)
    def go():
        write([(r['object'], r['block'], r['ids'], r['new']) for r in j['rows']])
        done = []
        try:
            for do, back in j['steps']:
                do()
                done.append(back)
        except Exception:     # a step that fails must not leave half a change behind
            for back in reversed(done):
                back()
            write([(r['object'], r['block'], r['ids'], r['old']) for r in j['rows']])
            raise
        s = bpy.context.scene     # undone together with the change, so rollback knows about Ctrl+Z
        s['pd26_done'] = ' '.join([*s.get('pd26_done', '').split()[-KEEP:], j['job']])
    undo = once(go)
    j['state'] = 'applied'
    from . import after
    after.changed()
    return dict(job=j['job'], state='applied', undo='one step' if undo else 'rollback')


def rollback(j):
    if j['state']!='applied':
        raise ValueError('This was not applied')
    if not any(j['job'] in s.get('pd26_done', '') for s in bpy.data.scenes):
        j['state'] = 'reverted'
        return dict(job=j['job'], state='reverted', kept_later_strokes=0)
    if any(in_use(n) for n in j['topo']):
        return dict(job=j['job'], state='waiting', reason='The mesh is being sculpted')
    rows, kept = [], 0
    for r in j['rows']:
        o = mesh(r['object'])
        if topology(o)!=j['topo'][r['object']]:
            return dict(job=j['job'], state='conflict', reason=o.name+' has a new mesh')
        now = read(block_of(o, r['block']))[r['ids']]
        later = (now!=r['new']).any(1)
        back = r['old'].copy()
        back[later] = now[later]-(r['new'][later]-r['old'][later])
        kept += int(later.sum()) if r['block'] is None else 0
        rows.append((r['object'], r['block'], r['ids'], back))
    def go():
        for _, undo in reversed(j['steps']):
            undo()
        write(rows)
    once(go)
    j['state'] = 'reverted'
    from . import after
    after.changed()
    return dict(job=j['job'], state='reverted', kept_later_strokes=kept)


def dispatch(data):
    """status, apply, cancel and rollback of Portrait Studio jobs."""
    key, action = data.get('job'), data['action']
    if key not in _jobs:
        raise ValueError('Unknown or expired Portrait job')
    j = _jobs[key]
    if action=='cancel':
        if j['state']=='applied':
            raise ValueError('It is applied. Use rollback')
        del _jobs[key]
        return dict(job=key, state='cancelled')
    if action=='rollback':
        return rollback(j)
    if action=='apply':
        if j['state']!='ready':
            return dict(job=key, state=j['state'])
        if data.get('confirmed') is not True:
            return dict(job=key, state='confirmation', since=j['since'])
        return apply(j)
    return dict(job=key, state=j['state'], title=j['title'])


def close():
    _jobs.clear()


def register():
    bpy.utils.register_class(PAINTDROP_OT_portrait_change)


def unregister():
    close()
    bpy.utils.unregister_class(PAINTDROP_OT_portrait_change)
