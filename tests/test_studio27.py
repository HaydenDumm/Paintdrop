"""End to end Hair Studio actions on a rigged head. No artist file or drawing required."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent)); import boot26
import json

import bpy
import numpy as np

import shapes26
from paintdrop import core26, hair26, strand26, studio26, studio27

hair26.register()
head = shapes26.head('Studio', drop=.011)['head']


def run(op, **args):
    result = studio26.dispatch(dict(action='portrait', confirmed=True, design=dict(head=head.name, op=op, detail=True, **args)))
    assert result['state'] in ('applied', 'read', 'checked'), result
    bpy.context.view_layer.update()
    return result['steps'][0]


def state():
    return {name: hair26.row_of(bpy.data.objects[name]) for name in hair26.names(head)}


spots = [dict(at=[.2, .01], preset='bangs'), dict(at=[-.89, .18]), dict(at=[.84, .18]),
         dict(at=[0, .33]), dict(at=[-.1, .9], preset='back sheet')]
run('hair_place', locks=spots)
first, left, right, crown, back = hair26.names(head)
run('hair_grow', between=[2, 3], count=1)
for group, count in zip(studio27.REGIONS, [1, 2, 1, 1, 1]):
    result = run('hair_group', region=group)
    assert result['count']==count, result
run('hair_freeze', locks=[2])
original = state()
result = run('hair_group', region='sides', settings=dict(length=.21, curl=.45, width=.018, bulb=.95))
assert result['changed']==1 and result['frozen']==1, result
after = state()
assert after[left]==original[left] and after[right]['lock']['settings']['bulb']==.95
assert [n for n in after if after[n]!=original[n]]==[right]
print('PASS all five groups, change only loose members, root fullness, width, curl and length together')

calls = []
settle = strand26.settle
def counted(lock, *args, **kw):
    calls.append(lock.root)
    return settle(lock, *args, **kw)
strand26.settle = counted
assert run('hair_settle')['settled']==1 and len(calls)==1
assert run('hair_settle')['settled']==0 and len(calls)==1
strand26.settle = settle
print('PASS Settle calls physics once on the edited guide and zero times on repeat')

base = state()
for key in studio27.SHAPE:
    result = run('hair_shape', **{key: .75})
    shaped = state()
    assert result['changed']>0 and result['max_mm']>1, result
    assert any(shaped[n]['lock']['guide']!=base[n]['lock']['guide'] for n in base), key
    assert all(shaped[n]['lock']['root']==base[n]['lock']['root'] for n in base)
    assert shaped[left]==base[left], key
    run('hair_shape', **{key: .75})
    assert shaped==state(), key+' accumulated'
    run('hair_shape', reset=True)
    assert state()==base, key+' reset'
print('PASS all four shape controls move guides, fixed roots, exact reset, frozen locks kept')

run('hair_save', name='Short')
rows = state()
report = run('hair_temple', count=4)
assert report['added']==8 and report['deepest_mm']<=1., report
h = hair26.live_hair(head)
temple = [h.lock(n) for n in h.rows if n not in rows]
assert all(l.settings['width']<.015 and l.settings['tip']>.45 for l in temple)
assert all((l.x[-1]-l.root)@h.scalp.face<-.005 for l in temple)
assert np.ptp([l.settings['length'] for l in temple])>.01
print('PASS eight tapered varied temple locks sweep back, deepest %.2f mm'%report['deepest_mm'])

run('hair_shape', volume=.45, round_bottom=.5)
run('hair_save', name='Full')
full = state()
assert run('hair_versions')['versions']==['Full', 'Short']
diff = run('hair_compare', left='Short', right='Full')
assert diff['changed']>=8 and diff['right']['locks']==14, diff
preview = studio26.dispatch(dict(action='portrait', design=dict(head=head.name, op='hair_restore', name='Short')))
assert state()==full and preview['state']=='ready'
job = core26._jobs[preview['job']]
assert core26.apply(job)['state']=='applied' and state()==rows
assert core26.rollback(job)['state']=='reverted' and state()==full
assert abs(head.pd27_shape.volume-.45)<1e-4
run('hair_restore', name='Short')
assert state()==rows and not head.pd27_shape.volume
print('PASS named versions save and restore guides, additions and sliders, read-only comparison and exact rollback')

wm = bpy.context.window_manager
wm.pd26_hair_head = head.name
wm.pd27_new_lock.length = .28
assert abs(wm.pd27_new_lock.length-.28)<1e-6
assert bpy.ops.paintdrop.hair_group(region='sides')=={'FINISHED'}
assert set(hair26.chosen_locks(bpy.context))=={left, right}
bpy.context.object.pd26_hair.width = .028
assert abs(bpy.data.objects[right].pd26_hair.width-.028)<1e-6 and state()[left]==base[left]
assert bpy.ops.paintdrop.hair_do(what='settle')=={'FINISHED'}
before = state()
head.pd27_shape.volume = .7
assert state()!=before
assert bpy.ops.paintdrop.hair_do(what='reset')=={'FINISHED'} and state()==before
wm.pd27_left = 'Full'
assert bpy.ops.paintdrop.hair_do(what='restore')=={'FINISHED'} and state()==full
print('PASS preset slider, group selection, dropped frozen member, shape slider, Settle, reset and version buttons')
# A saved name may have been reused by another head. Refuse both before and after staging.
foreign = shapes26.head('Elsewhere', rig_at=(1.5, 0, 0))['head']
run('hair_remove', locks=[1])
preview = studio26.dispatch(dict(action='portrait', design=dict(op='hair_restore', head=head.name, name='Full')))
other = bpy.data.objects.new(first, bpy.data.meshes.new(first))
bpy.context.scene.collection.objects.link(other)
other[hair26.KEY] = json.dumps(dict(full[first], head=foreign.name))
kept = other[hair26.KEY]
for attempt in (lambda: run('hair_restore', name='Full'), lambda: core26.apply(core26._jobs[preview['job']])):
    try:
        attempt()
        raise AssertionError('Restored over a different head')
    except ValueError as exc:
        assert 'name' in str(exc), exc
    assert other[hair26.KEY]==kept
assert first not in state()
print('PASS changing ownership of a saved name blocks restore during preview and application')

# Keep a guide if a material disappears, or if a repaint changed the strip indices.
m = bpy.data.materials.new('Test strips')
m['pd_strips'] = json.dumps(dict(count=6))
h = hair26.live_hair(head)
h.keep(right, h.lock(right), strip=5, material=m.name)
hair26.save(h)
run('hair_save', name='Painted')
m['pd_strips'] = json.dumps(dict(count=2))
r = run('hair_restore', name='Painted')
assert r['paint_reassigned']==1 and state()[right]['strip']==1
run('hair_remove', locks=[3])
bpy.data.materials.remove(m)
r = run('hair_restore', name='Painted')
assert r['paint_reassigned']==1 and state()[right]['lock']==full[right]['lock']
assert 'pd_cell' not in bpy.data.objects[right]
print('PASS saved guides still restore after repaint or material removal')
hair26.unregister()
