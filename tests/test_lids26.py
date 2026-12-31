import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import boot26
import shapes26
import bpy
import json
import numpy as np
from paintdrop import core26, lids26

made = shapes26.head('Test', rig_at=(.7, 0, 0), drop=.02, dense=1.3)
head = made['head']
# Larger balls that fill the openings, further back.
eyes = []
for old, s in zip(made['eyes'], (-1, 1)):
    name = old.name
    bpy.data.objects.remove(old)
    at = shapes26.skin(np.array(s*shapes26.EYE[0]), np.array(shapes26.EYE[1]))
    out = np.array([np.sin(s*shapes26.EYE[0])*1.2, -1, 0])
    eyes.append(shapes26.ball(name, at-out/np.linalg.norm(out)*.0265, .026, iris=.3))
    shapes26.follow(eyes[-1], made['rig'])
bpy.context.view_layer.update()
names = [e.name for e in eyes]
basis = core26.read(head.data.shape_keys.key_blocks[0].data).copy()

first = lids26.eyes_check(dict(head=head.name), core26.Stage())
print(json.dumps(first))
for side in ('left', 'right'):
    assert abs(first[side]['yaw'])<2 and abs(first[side]['pitch'])<2, first[side]
    assert abs(first[side]['iris_mm']-2*26*np.sin(np.pi/8))<1, first[side]
assert abs(first['vergence'])<2
print('PASS the eyes are found, looking straight ahead, and the iris is measured')

stage = core26.Stage()
report = lids26.lids(dict(head=head.name, eyes=names, amount=1, gap_mm=.2, max_mm=9), stage)
print(len(json.dumps(report)), json.dumps(report))
assert len(json.dumps(report))<900
for side in ('left', 'right'):
    low, high = report[side]['gap_mm'][2:]
    assert .1<low and high<.35, report[side]
    assert report[side]['outline_mm']<.3
    assert report[side]['closure_mm'][1]<=.3 and report[side]['half_gap_mm']>-.1, report[side]
print('PASS the edges lie on the balls, the outline from the front holds, the blink closes')

assert (core26.read(head.data.shape_keys.key_blocks[0].data)==basis).all()
print('PASS nothing in the scene has changed before the artist agrees')
worst = max(np.abs((stage.new[head.name, b]-stage.new[head.name, None])-(stage.old[head.name, b]-stage.old[head.name, None])).max() for b in ('smile', 'open'))
assert worst<1e-6, worst
print('PASS the other expressions keep their own movement, worst %.1e m'%worst)

moved = np.linalg.norm(stage.new[head.name, None]-basis, axis=1)>1e-7
eye = np.mean([core26.Stage().world(e).mean(0) for e in eyes], 0)
assert (np.linalg.norm(core26.Stage().world(head)[moved]-eye, axis=1)<.08).all() and moved.sum()<.35*len(moved)
print('PASS only the lids move: %d of %d points'%(moved.sum(), len(moved)))

job = core26.finish(stage, 'Lids', report)
assert core26.dispatch(dict(action='apply', job=job['job'], confirmed=True))['state']=='applied'
after = lids26.eyes_check(dict(head=head.name), core26.Stage())
print('before', json.dumps(lids26.eyes_check(dict(head=head.name), stage)))
print('after', json.dumps(after))
assert after['left']['blink_gap_mm']<=.3 and (after['poke_mm']=='none' or max(after['poke_mm'].values())<.1), after
assert core26.dispatch(dict(action='rollback', job=job['job']))['state']=='reverted'
assert np.abs(core26.read(head.data.shape_keys.key_blocks[0].data)-basis).max()<1e-7
print('PASS applied, checked again and taken back')

none = core26.Stage()
lids26.lids(dict(head=head.name, eyes=names, amount=0), none)
assert not any((none.new[k]!=none.old[k]).any() for k in none.new)
for wrong in (dict(head='Nothing'), dict(head=head.name, amount=3), dict(head=head.name, eyes=['Nothing'])):
    try:
        lids26.lids(wrong, core26.Stage())
    except ValueError as e:
        print('PASS refused:', e)
    else:
        raise AssertionError(wrong)
