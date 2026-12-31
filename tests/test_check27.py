"""Hair Studio accuracy on a generated, posed head and four drawn references."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent)); import boot26
import time

import bpy
import numpy as np
from mathutils import Matrix
import shapes26
from paintdrop import core26, hair26, hair27, check27, studio26

H = shapes26.head('Test', drop=.02)['head']
head = H.name
stage = core26.Stage()
hair = hair26.studio(dict(head=head), stage)
s = hair.scalp
size, span = 256, .44
a, b = np.meshgrid(((np.arange(size)+.5)/size-.5)*span, ((np.arange(size)+.5)/size-.5)*span)
pictures = []


def drawing(name, across, to, mask):
    img = bpy.data.images.new(name+' drawing', size, size)
    rgba = np.ones((size, size, 4), np.float32)
    rgba[..., :3] = .5
    rgba[np.hypot(a, b+.04)<.085, :3] = (.87, .65, .51)
    rgba[mask, :3] = (.27, .10, .06)
    img.pixels.foreach_set(rgba.ravel())
    e = bpy.data.objects.new(name, None)
    e.empty_display_type, e.empty_display_size, e.data = 'IMAGE', span, img
    bpy.context.scene.collection.objects.link(e)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = across, s.up, to, s.centre-to*.3
    e.matrix_world = Matrix(m)
    pictures.append(name)


cap = (a/.108)**2+(np.maximum(b, 0)/.109)**2<1
rounded = cap & (b>-.155+.084*(a/.108)**2)
fringe = b>.001+.009*np.exp(-((abs(a)-.048)/.003)**2)
drawing('Front', s.right, s.face, rounded & ((abs(a)>.065)|fringe))
drawing('Back', -s.right, -s.face, rounded)
drawing('Left', s.face, -s.right, rounded & ((a<-.014)|(b>.03)))
drawing('Right', -s.face, s.right, rounded & ((a>.014)|(b>.03)))
bpy.context.view_layer.update()
design = dict(head=head, pictures=pictures, hair=['#451a0f'])
spots = []
for v in np.linspace(.03, .86, 5):
    for u in np.linspace(-.85, .85, 9):
        if v<.3 and abs(u)<.8:
            spots.append(dict(at=[u, v], preset='bangs', settings=dict(width=.034, bulb=.95, lift=.18, points=16, length=.067 if v<.15 else .105)))
        else:
            spots.append(dict(at=[u, v], preset='side lock'))
hair26.hair_place(dict(head=head, locks=spots, settings=dict(width=.034, bulb=.95, lift=.18, points=16)), stage)
hair27.hair_cover(dict(head=head, count=70), stage)
job = core26.finish(stage, 'Test hair')['job']
assert core26.apply(core26._jobs[job])['state']=='applied'
bpy.context.view_layer.update()


def state():
    return [(o.name, o.get(hair26.KEY), core26.read(o.data.vertices).tobytes() if o.type=='MESH' else None) for o in bpy.data.objects]


# Short bangs leave a gap on both sides. Use the named locks to close it.
short = check27.hair_check(dict(design, pictures=['Front']), core26.Stage())
temples = [f for f in short['faults'] if f['kind'].startswith('forehead_')]
assert len(temples)==2, short
selected = sorted({n for f in temples for n in f['locks']})
fix = core26.Stage()
hair26.hair_set(dict(head=head, locks=selected, settings=dict(length=.107, width=.047)), fix)
key = core26.finish(fix, 'Lengthen the fringe')['job']
assert core26.apply(core26._jobs[key])['state']=='applied'
bpy.context.view_layer.update()
before = state()
start = time.perf_counter()
read = studio26.dispatch(dict(action='portrait', design=dict(design, op='hair_check', detail=True)))
assert read['state']=='read'
report = read['steps'][0]
elapsed = time.perf_counter()-start
assert before==state()

assert report['covered_percent']>=98 and report['deepest_mm']<=1, report
assert all(0<k<100 for k in report['overlap_percent'].values()), report
print('PASS gap (mm)', short['forehead_gap_mm'], 'to', report['forehead_gap_mm'], 'drawing', report['drawing_gap_mm'])
assert all(report['forehead_gap_mm'][k]<=v for k, v in report['drawing_gap_mm'].items()), report
assert all(e and e['over'] and e['behind'] and e['cut_mm']<=1 for e in report['ears'].values())
assert all(f['locks'] and hair.pick(f['locks']) for f in report['faults'])
assert any(f['kind']=='mirror' for f in report['faults'])
assert any(f['kind']=='horns' for f in report['faults'])
assert 0<report['drawing_bottom_percent']<report['bottom_width_percent']<=100, report
assert any(f['kind']=='bottom_flare' for f in report['faults']), report
print('PASS %d locks, %.1f%% scalp, %.2f mm cut, forehead no wider than drawn. Four views in %.3f s'%
      (len(hair.rows), report['covered_percent'], report['deepest_mm'], elapsed))

# Actual geometry matters even when a hand edit did not move a stored guide.
o = bpy.data.objects[hair.pick([5])[0]]
along = core26.read(o.data.color_attributes['root_to_tip'].data, 'color', 4)[:, 0]
i = int(np.flatnonzero(along>0)[0])
v = o.data.vertices[i]
old = v.co.copy()
# Sink a point on the first free ring, a few millimetres along from its root.
lock = hair.lock(o.name)
assert along[i]*lock.settings['length']<.012
v.co = (o.matrix_world.inverted()@Matrix.Translation(lock.root-.008*lock.normal)).translation
bad = check27.hair_check(dict(head=head), core26.Stage())
v.co = old
assert bad['deepest_mm']>3 and any(5 in f['locks'] for f in bad['faults'] if f['kind']=='head_cut'), bad
assert set(bad['overlap_percent'].values())=={None}
assert state()==before

# Profile correspondence: the right-side reference looks down -X. Its horizontal points towards the back.
fit = core26.Stage()
right = hair.pick([9])[0]
original = hair.lock(right)
tip = original.x[-1]
u = .5+.08/span
line = [[u, .20], [u, .98]]
d = dict(head=head, lines=[dict(lock=9, picture='Right', outline=line)], locks=[9])
result = check27.hair_depth(d, fit)
new = hair26.studio(d, fit).lock(right)
assert result['profile']==[9] and abs((new.x[-1]-s.centre)@s.face+.08)<.002
assert abs((new.x[-1]-tip)@s.right)<.00002 and abs((new.x[-1]-tip)@s.up)<.00002
assert np.allclose(new.root, original.root)
assert state()==before
key = core26.finish(fit, 'Depth')['job']
assert core26.apply(core26._jobs[key])['state']=='applied'
assert core26.rollback(core26._jobs[key])['state']=='reverted'
assert state()==before
auto = check27.hair_depth(design, core26.Stage())
assert auto['profile'] and auto['rounded'], auto
fallback = check27.hair_depth(dict(head=head, locks=[1]), core26.Stage())
assert fallback['rounded']==[1]
# A single slim profile stroke can supply the depth without hand matching.
target = (tip-s.centre)@s.face-.018
drawing('Stripe', -s.face, s.right, (abs(a+target)<.007)&(abs(b)<.217))
bpy.context.view_layer.update()
before = state()
stripe = core26.Stage()
d = dict(head=head, pictures=['Stripe'], locks=[9], hair=['#451a0f'])
automatic = check27.hair_depth(d, stripe)
assert automatic['profile']==[9], automatic
new = hair26.studio(d, stripe).lock(right)
assert abs((new.x[-1]-s.centre)@s.face-target)<.003, ((new.x[-1]-s.centre)@s.face, target)
print('PASS depth from the drawn stroke, automatic visibility, round-head fallback, undo')

# Exact symmetry is still available. Batch mirrors vary without drifting on repeat edits.
mirror = core26.Stage()
d = dict(head=head, locks=[1, 2])
numbers = hair26.hair_mirror(d, mirror)['locks']
h = hair26.studio(d, mirror)
first = []
for n, m in zip(h.pick([1, 2]), h.pick(numbers)):
    exact, twin = s.mirrored(h.lock(n).x), h.lock(m).x
    assert np.linalg.norm(exact[-1]-twin[-1])>.001 and np.allclose(exact[0], twin[0], atol=2e-5)
    first.append(twin)
assert hair26.hair_mirror(d, mirror)['locks']==numbers
for n, prior in zip(h.pick(numbers), first):
    assert np.allclose(prior, h.lock(n).x, atol=1e-5)
hair26.hair_mirror(dict(d, variation=0), mirror)
for n, m in zip(h.pick([1, 2]), h.pick(numbers)):
    assert np.allclose(s.mirrored(h.lock(n).x), h.lock(m).x, atol=2e-5)
assert state()==before
print('PASS stable varied twins and exact opt-out')

# Two matching pairs of side locks converging on the seam at the back.
paths = []
for z in (.2, .5):
    curve = np.linspace(s.centre-.8*s.right*s.radius+s.up*z*s.radius, s.centre-s.face*s.radius, 32)
    paths.extend([curve, s.mirrored(curve)])
patterns = check27.mirror_faults(s, np.array(paths), np.arange(1, 5))
assert dict(kind='fishbone', locks=[1, 2, 3, 4]) in patterns, patterns
print('PASS mirror warnings identify the fishbone seam and matching side projections')
