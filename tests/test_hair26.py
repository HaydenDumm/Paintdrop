"""Hair Studio Live: locks through the steps, back to the untouched scene, a posed head, twins, baking, the panel."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent)); import boot26
import json

import bpy
import numpy as np
import shapes26
from paintdrop import core26, hair26, strand26

hair26.register()
made = shapes26.head('Test', drop=.02)
H, rig = made['head'], made['rig']
name = H.name


def state():
    return ({o.name: (core26.read(o.data.vertices).tobytes() if o.type=='MESH' else b'', tuple(np.array(o.matrix_world).ravel())) for o in bpy.data.objects},
            sorted(m.name for m in bpy.data.meshes), sorted(m.name for m in bpy.data.materials), sorted(c.name for c in bpy.data.collections), [b.name for b in rig.data.bones])


def do(op, d, stage=None):
    s = stage or core26.Stage()
    report = hair26.OPS[op](dict(d, head=name), s)
    assert len(json.dumps(report))<900, report
    job = core26.finish(s, op, report)['job']
    if op not in hair26.READS:
        assert core26.apply(core26._jobs[job])['state']=='applied'
        jobs.append(job)
    bpy.context.view_layer.update()
    return report


def world(o):
    return np.array([o.matrix_world@v.co for v in o.data.vertices])


def bad(op, d, word):
    try:
        hair26.OPS[op](dict(d, head=name), core26.Stage())
    except ValueError as exc:
        assert word in str(exc), exc
    else:
        raise AssertionError(op+' accepted '+str(d))


jobs, before = [], state()
spots = [dict(at=[u, .02]) for u in (-.5, -.25, 0, .25, .5)]+[dict(at=[u, .15], preset='side lock') for u in (-.9, .9)]+[dict(at=[0, .9], preset='back sheet')]
s = core26.Stage()
r = hair26.hair_place(dict(head=name, preset='bangs', locks=spots), s)
assert state()==before, 'A preview changed the scene'
assert len(r['locks'])==8 and r['deepest_mm']<.5, r
hair26.hair_set(dict(head=name, locks=[1], settings=dict(width=.03)), s)       # a later step sees locks that do not exist yet
job = core26.finish(s, 'hair', r)['job']
core26.apply(core26._jobs[job]); jobs.append(job)
bpy.context.view_layer.update()
first = bpy.data.objects['Hair lock | 1 | Test']
assert abs(json.loads(first[hair26.KEY])['lock']['settings']['width']-.03)<1e-6
print('PASS eight locks in one request, preview leaves the scene alone')

lock = hair26.live_hair(H).lock(first.name)
assert np.abs(world(first)-lock.root).min(0).max()<.05
fresh = strand26.build(lock, hair26.live_scalp(H).solid)['verts']
assert np.abs(world(first)-fresh).max()<2e-4, 'The object is not where the lock is'
old = world(first)
bone = rig.pose.bones[hair26.seat(H)[2]]
keep = bone.location.copy()
bone.location.y += .1
bpy.context.view_layer.update()
assert abs(np.linalg.norm(world(first)-old, axis=1).mean()-.1)<1e-3, 'The lock does not follow the head'
bone.location = keep
bpy.context.view_layer.update()
print('PASS locks sit on the posed head and follow it')

r = do('hair_set', dict(locks=[3], settings=dict(length=.16, points=20)))
x = np.array(json.loads(bpy.data.objects['Hair lock | 3 | Test'][hair26.KEY])['lock']['x'])
assert len(x)==20 and abs(np.linalg.norm(np.diff(x, axis=0), axis=1).sum()-.16)<.004
r = do('hair_mirror', dict(locks=[6]))
hair = hair26.live_hair(H)
twin = hair.lock(hair.rows['Hair lock | 6 | Test']['twin'])
assert np.abs(hair.scalp.mirrored(hair.lock('Hair lock | 6 | Test').x)-twin.x).max()<1e-4
r = do('hair_grow', dict(between=[2, 4], count=3))
assert len(r['locks'])==3
do('hair_drape', dict(locks='all', seconds=.5))
r = do('hair_freeze', dict(locks='all'))
assert r['frozen']==r['locks']==12, r
bad('hair_set', dict(locks=[1], settings=dict(length=.1)), 'frozen')
bad('hair_set', dict(locks=[1], settings=dict(lenght=.1)), 'frozen')
bad('hair_place', dict(at=[0, 0], preset='wig'), 'Presets')
bad('hair_place', dict(at=[0, 0], settings=dict(lenght=.1)), 'no setting')
bad('hair_drape', dict(locks=[99]), 'no lock')
print('PASS set, mirror, grow, drape, freeze and clear refusals')

r = do('hair_list', {})
assert r['locks']==12 and not r['clipping_mm'], r
r = do('hair_bake', dict(name='Baked', budget=3000, bones=True))
o = bpy.data.objects['Baked']
assert r['triangles']<=3000 and r['open_edges']==0 and r['deepest_mm']<.5 and r['swing_bones']>=24, r
assert 'root_to_tip' in o.data.color_attributes and len(o.data.uv_layers)==1
moved = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
seen = np.array([moved.matrix_world@v.co for v in moved.data.vertices])
locks = np.concatenate([world(bpy.data.objects[n]) for n in hair26.names(H)])
assert np.abs(seen.min(0)-locks.min(0)).max()<.004 and np.abs(seen.max(0)-locks.max(0)).max()<.004, 'The baked hair is not where the locks are'
w = np.array([sum(g.weight for g in v.groups) for v in o.data.vertices])
assert np.abs(w-1).max()<1e-3
print('PASS bake: closed, in budget, weighted, on the posed head', r['triangles'], 'triangles')

for job in reversed(jobs):
    assert core26.rollback(core26._jobs[job])['state']=='reverted'
bpy.context.view_layer.update()
assert state()==before, 'Something was left behind'
print('PASS everything taken back, the scene is as before')

jobs = []
do('hair_place', dict(at=[.2, 0], preset='bangs', mirror=True))
one = bpy.data.objects['Hair lock | 1 | Test']
bpy.context.view_layer.objects.active = one
one.select_set(True)
one.pd26_hair.length = .18
assert abs(one.pd26_hair.length-.18)<1e-6
hair = hair26.live_hair(H)
assert abs(hair.lock(hair.rows[one.name]['twin']).settings['length']-.18)<1e-6, 'The twin did not follow the slider'
assert bpy.ops.paintdrop.hair_do(what='drape')=={'FINISHED'}
assert bpy.ops.paintdrop.hair_do(what='freeze')=={'FINISHED'}
assert bpy.ops.paintdrop.hair_do(what='remove')=={'FINISHED'} and 'Hair lock | 1 | Test' not in bpy.data.objects
print('PASS sliders and buttons')
hair26.unregister()
hair26.register()
hair26.unregister()
print('PASS register twice')
