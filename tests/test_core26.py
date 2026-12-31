"""Stage, preview, approval, undo and the artist's strokes in between."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent)); import boot26
import json
import bpy
import numpy as np
import shapes26
from paintdrop import core26

one = shapes26.head('One')
two = shapes26.head('Two', (1.2, 0, 0), .018, 1.3, 3)
o = one['head']
keys = o.data.shape_keys.key_blocks


def everything(o):
    return [core26.read(k.data).copy() for k in o.data.shape_keys.key_blocks]+[core26.read(o.data.vertices).copy()]


# The numpy pose is Blender's own pose, also when the head is lowered and turned.
two['rig'].pose.bones['head'].rotation_mode = 'XYZ'
two['rig'].pose.bones['head'].rotation_euler = (.2, .3, -.1)
two['head'].data.shape_keys.key_blocks['smile'].value = .6
bpy.context.view_layer.update()
shown = two['head'].evaluated_get(bpy.context.evaluated_depsgraph_get())
want = core26.read(shown.data.vertices)@np.array(shown.matrix_world)[:3, :3].T+np.array(shown.matrix_world)[:3, 3]
assert np.abs(core26.Stage().world(two['head'])-want).max()<2e-6
drop = np.median(core26.Stage().world(two['head'], {}, True)-core26.Stage().world(two['head'], {}, False), 0)
print('PASS pose computed without touching the scene')

# A preview changes nothing, applying keeps every expression's own movement, rollback brings back the exact numbers.
before = everything(o)
stage = core26.Stage()
ids = np.arange(100, 400)
stage.edit(o, ids, np.tile([0, -.001, .0005], (300, 1)))
job = core26.finish(stage, 'test')
assert job['moves'][o.name]['points']==300 and all(np.array_equal(a, b) for a, b in zip(before, everything(o))), job
ask = lambda action, **more: core26.dispatch(dict(action=action, job=job['job'], **more))
assert ask('apply')['state']=='confirmation'
assert ask('apply', confirmed=True)==dict(job=job['job'], state='applied', undo='one step')
after = everything(o)
for i in range(1, len(keys)):
    assert np.abs((after[i]-after[0])-(before[i]-before[0])).max()<3e-7, keys[i].name
assert np.array_equal(after[-1], after[0])
assert ask('rollback')['state']=='reverted'
assert all(np.array_equal(a, b) for a, b in zip(before, everything(o)))
print('PASS preview, one approval, relative expressions, exact rollback')

# A stroke on the same points between preview and approval stays and is shown. A stroke elsewhere is not even mentioned.
stage = core26.Stage()
stage.edit(o, ids, np.tile([0, -.001, 0], (300, 1)))
job = core26.finish(stage, 'test')
keys[0].data[150].co.x += .002
keys[0].data[3000].co.z += .004
mine = keys[0].data[3000].co.copy(), keys[0].data[150].co.copy()
r = ask('apply', confirmed=True)
assert r['state']=='conflict' and r['stroke']==dict(points=1, max_mm=2.0), r
assert ask('apply', confirmed=True)['state']=='applied'
assert keys[0].data[3000].co==mine[0] and abs(keys[0].data[150].co.x-mine[1].x)<1e-6 and abs(keys[0].data[150].co.y-mine[1].y+.001)<1e-6
keys[0].data[200].co.z += .003      # and one after it was applied
later = keys[0].data[200].co.z
r = ask('rollback')
assert r['kept_later_strokes']==1 and abs(keys[0].data[200].co.z-later)<1e-6 and abs(keys[0].data[150].co.x-mine[1].x)<1e-6, r
print('PASS strokes made meanwhile survive applying and taking back')

# What a brush or an edit would do unseen is said before.
keys['smile'].mute = True
stage = core26.Stage(); stage.edit(o, [1], [[0, 0, .001]], 'smile')
try:
    core26.finish(stage, 'x'); raise SystemExit('A muted expression was accepted')
except ValueError as exc:
    assert 'muted' in str(exc)
o.active_shape_key_index = list(keys).index(keys['smile'])
assert 'smile' in core26.brush_warnings(o)[0]
keys['smile'].mute = False
o.active_shape_key_index = 0
assert not core26.brush_warnings(o)
stage = core26.Stage(); stage.edit(o, [1], [[0, 0, .001]])
o.hide_set(True)
try:
    core26.finish(stage, 'x'); raise SystemExit('A hidden head was accepted')
except ValueError as exc:
    assert 'hidden' in str(exc)
o.hide_set(False)
print('PASS hidden, muted and masked targets are refused or named')

# While this mesh is sculpted the change waits. Another head can still be changed.
stage = core26.Stage(); stage.edit(o, ids, np.tile([0, 0, .001], (300, 1)))
job = core26.finish(stage, 'x')
bpy.context.view_layer.objects.active = o
bpy.ops.object.mode_set(mode='SCULPT')
assert ask('apply', confirmed=True)['state']=='waiting'
mine = job
stage = core26.Stage(); stage.edit(two['head'], ids, np.tile([0, 0, .001], (300, 1)))
job = core26.finish(stage, 'x')
assert ask('apply', confirmed=True)['undo']=='rollback' and o.mode=='SCULPT'
bpy.ops.object.mode_set(mode='OBJECT')
job = mine
assert ask('apply', confirmed=True)['state']=='applied'
job = dict(job='pt26-none')
try:
    ask('status'); raise SystemExit('An unknown job was accepted')
except ValueError:
    pass
assert core26.settings(o, dict(locks=['nose']))==core26.settings(o)==dict(locks=['nose'])
print('PASS the sculpted head waits, the other one does not')
print('PORTRAIT CORE 0.2.7 OK')
