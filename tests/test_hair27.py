"""Hair Studio Live 0.2.7: full roots, covered scalp, brushwork from a picture, strips on the baked mesh, the way back."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent)); import boot26
import json

import bpy
import numpy as np
import shapes26
from paintdrop import core26, hair26, hair27, strand26, studio26

hair26.register()
H = shapes26.head('Test', drop=.02)['head']
name = H.name
jobs = []


def state():
    return ({o.name: (core26.read(o.data.vertices).tobytes() if o.type=='MESH' else b'', o.get(hair26.KEY), o.get('pd_cell')) for o in bpy.data.objects},
            sorted(m.name for m in bpy.data.materials), sorted(i.name for i in bpy.data.images))


def do(op, d):
    s = core26.Stage()
    report = studio26.compact(studio26.OPS[op](dict(d, head=name), s))
    assert len(json.dumps(report))<900, report
    job = core26.finish(s, op, report)['job']
    if op not in studio26.READS:
        assert core26.apply(core26._jobs[job])['state']=='applied'
        jobs.append(job)
    bpy.context.view_layer.update()
    return report


def back(n):
    for _ in range(n):
        assert core26.rollback(core26._jobs[jobs.pop()])['state']=='reverted'
    bpy.context.view_layer.update()


# ---- full roots
scalp = hair26.live_scalp(H)
p, n = scalp.at(.2, .4)
wide, sway = {}, {}
for bulb in (0, 1):
    lock = strand26.place(scalp.solid, p, n, hair26.options('side lock', dict(bulb=bulb, stiffness=.5, lift=.6)), -scalp.up, scalp.flow(p, n))
    strand26.settle(lock, scalp.solid, 1.5)
    s, t = lock.settings, np.array([.1, .8])
    wide[bulb] = np.r_[strand26.profile(s, t)[0], strand26.profile(s, t)[1]]
    start = lock.x.copy()
    for _ in range(40):
        strand26.step(lock, scalp.solid, wind=scalp.right*6)
    sway[bulb] = np.linalg.norm(lock.x-start, axis=1)
    assert strand26.build(lock, scalp.solid)['verts'].shape[1]==3
assert wide[1][0]>wide[0][0]*1.15 and wide[1][2]>wide[0][2]*1.5 and np.allclose(wide[0][[1, 3]], wide[1][[1, 3]]), wide
k = len(sway[0])//3
assert sway[1][:k].max()<sway[0][:k].max(), ('A full root should hold still', sway)
print('PASS a full root is wider and thicker, the tip keeps its shape, and wind moves the root less (%.1f and %.1f mm)'%(sway[0][:k].max()*1000, sway[1][:k].max()*1000))

# ---- bare scalp
spots = [dict(at=[u, v]) for v in (.1, .45, .8) for u in (-.8, -.4, 0, .4, .8)]
do('hair_place', dict(preset='side lock', locks=spots, settings=dict(width=.016, bulb=0)))
clean = state()
first = do('hair_bald', {})
assert state()==clean and first['covered_percent']<80 and 'worst_at' in first, first
r = do('hair_cover', dict(count=30))
assert r['before_percent']==first['covered_percent'] and r['covered_percent']>first['covered_percent']+15 and r['deepest_mm']<.5 and r['added'], r
again = do('hair_bald', {})
assert abs(again['covered_percent']-r['covered_percent'])<3, (r, again)
hair = hair26.live_hair(H)
front = scalp.centre+scalp.face*scalp.radius
assert all(np.linalg.norm(hair.lock(k).root-front)>scalp.radius*.5 for k in hair.rows), 'A lock grows on the face'
back(1)
assert state()==clean
print('PASS scalp %.0f %% covered, then %.0f %% with %d locks, nothing on the face, taken back'%(r['before_percent'], r['covered_percent'], len(r['added'])))

# ---- paint: a picture of red hair on her right and blue on her left, grey behind, skin in the face
size = 400
img = bpy.data.images.new('Drawing', size, size)
half = .16
gx, gy = np.meshgrid((np.arange(size)+.5)/size*2-1, (np.arange(size)+.5)/size*2-1)
a = np.ones((size, size, 4), np.float32)
a[..., :3] = .5
in_hair = np.hypot(gx, gy)<.93
a[in_hair & (gx<0), :3] = (.7, .1, .1)
a[in_hair & (gx>=0), :3] = (.1, .15, .75)
a[(np.hypot(gx, gy+.25)<.33), :3] = (.9, .7, .6)
img.pixels.foreach_set(a.ravel())
e = bpy.data.objects.new('Front drawing', None)
e.empty_display_type, e.empty_display_size, e.data = 'IMAGE', half*2, img
bpy.context.scene.collection.objects.link(e)
from mathutils import Matrix
m = np.eye(4)
m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = scalp.right, scalp.up, scalp.face, scalp.centre-scalp.face*.3
e.matrix_world = Matrix(m)
bpy.context.view_layer.update()
clean = state()
r = do('hair_paint', dict(pictures=['Front drawing']))
assert r['calm_rows']>0, r
assert r['painted']==15 and r['strips']>=4 and r['shared']==15-r['strips'], r
sheet = hair27.pixels_of(r['material'])[..., :3]
hair = hair26.live_hair(H)
seen = set()
for k, row in hair.rows.items():
    x = hair.lock(k).x
    out = strand26.unit(x[5:].mean(0)-scalp.centre)
    side = (x-scalp.centre)@scalp.right
    if out@scalp.face>.35 and (abs(side)>.02).all():
        c = row['strip']
        cell = sheet[c//10*hair27.CH:(c//10+1)*hair27.CH, c%10*hair27.CW:(c%10+1)*hair27.CW]
        want = (.7, .1, .1) if side.mean()<0 else (.1, .15, .75)
        assert np.abs(np.median(cell.reshape(-1, 3), 0)-want).max()<.05, (k, np.median(cell.reshape(-1, 3), 0), want)
        seen.add(want)
assert len(seen)==2, seen
used = sheet[:, :r['strips']*hair27.CW].reshape(-1, 3) if r['strips']<=10 else sheet[:hair27.CH].reshape(-1, 3)
for bad in ((.5, .5, .5), (.9, .7, .6)):
    assert (np.abs(used-bad).max(1)<.08).mean()<.01, ('Background or skin in the strips', bad)
print('PASS brushwork: %d strips for 15 locks, right colours left and right, no background, no skin'%r['strips'])

one = next(iter(hair.rows))
do('hair_paint', dict(pictures=['Front drawing'], locks=[1], lines=[dict(lock=1, picture='Front drawing', outline=[[.75, .3], [.8, .6]])], hair=['#1a26bf'], avoid=['#808080']))
c = json.loads(bpy.data.objects[one][hair26.KEY])['strip']
assert c==r['strips'] and bpy.data.objects[one]['pd_cell']==c
sheet = hair27.pixels_of(r['material'])[..., :3]
assert sheet[c//10*hair27.CH+200, c%10*hair27.CW+60, 2]>.6
made = do('hair_mirror', dict(locks=[1]))
assert bpy.data.objects['Hair lock | %d | Test'%made['locks'][0]]['pd_cell']==c, 'The twin lost its paint'

b = do('hair_bake', dict(name='Baked', budget=6000))
o = bpy.data.objects['Baked']
assert {l.name for l in o.data.uv_layers}=={'Hair', 'Strips', 'Packed'} and 'uv' in b, b
uv = np.empty(len(o.data.loops)*2, np.float32); o.data.uv_layers['Strips'].data.foreach_get('uv', uv); uv = uv.reshape(-1, 2)
assert uv.min()>=0 and uv.max()<=1
cells = np.empty(len(o.data.vertices), np.float32); o.data.attributes['strip'].data.foreach_get('value', cells)
loops = np.empty(len(o.data.loops), np.int64); o.data.loops.foreach_get('vertex_index', loops)
ny = json.loads(bpy.data.materials[r['material']]['pd_strips'])['ny']
assert (np.floor(uv[:, 0]*10)+10*np.floor((1-uv[:, 1])*ny)==cells[loops]).all(), 'A corner lies in the strip of another lock'
print('PASS a line of its own, twins keep the paint, the baked mesh keeps every strip')
back(4)
assert state()==clean, 'Something was left behind'

bpy.context.view_layer.objects.active = H
assert bpy.ops.paintdrop.hair_do(what='paint')=={'FINISHED'} and bpy.ops.paintdrop.hair_do(what='cover')=={'FINISHED'}
for op, d, word in (('hair_paint', dict(pictures=['Nothing']), 'no reference'), ('hair_cover', dict(count=0), 'count'), ('hair_paint', dict(pictures=['Front drawing'], hair=['red']), '#rrggbb')):
    try:
        studio26.OPS[op](dict(d, head=name), core26.Stage())
    except ValueError as exc:
        assert word in str(exc), exc
    else:
        raise AssertionError(op)
print('PASS buttons and clear refusals')
