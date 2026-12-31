"""Build a head, export painted locks, then import the real GLB in this disposable Blender."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent)); import boot26

import bpy
import numpy as np
import shapes26
from paintdrop import core26, export22, hair26, hair27, strand26, studio26

head = shapes26.head('Test', rig_at=(.4, .2, .3), drop=.03)['head']
path = Path(boot26.home.name)/'hair.glb'
args = dict(head=head.name, file=str(path), budget=600)
bpy.context.view_layer.update()
s = core26.Stage()
hair26.hair_place(dict(head=head.name, material='Paint', locks=[
    dict(at=[-.63, .15], preset='bangs'), dict(at=[.63, .5], preset='back sheet'),
    dict(at=[-.58, .72], preset='side lock'), dict(at=[.2, .1], preset='bangs')]), s)
hair = hair26.studio(args, s)
# Two used cells in a sparse 20-cell image. Cell 3 is red at the root, blue
# at the tip. Cell 14 is green. All the unused cells are magenta.
h, w = hair27.CH, hair27.CW
rgb = np.zeros((2*h, 10*w, 3), 'f')
rgb[:] = (1., 0., 1.)
rgb[:h, 3*w:4*w] = np.linspace([.78, .1, .14], [.06, .15, .85], h)[:, None]
rgb[h:, 4*w:5*w] = (.1, .7, .1)
m = bpy.data.materials.new('Paint')
hair27.silk(m, hair27.write_pixels(m.name, rgb), 10, 2, head, *hair27.place_of(hair.scalp))
for n, cell in zip(hair.rows, [3, 14, 3, 1]):
    lock = hair.lock(n)
    if hair.rows[n]['n']==3:
        lock.frozen = True
    hair.keep(n, lock, material=m.name, strip=cell)
hair.commit(s)
assert core26.apply(core26._jobs[core26.finish(s, 'locks')['job']])['state']=='applied'
bpy.context.view_layer.update()
args['locks'] = [1, 2, 3]

def state():
    return ([sorted(i.name for i in getattr(bpy.data, kind))
             for kind in ('scenes', 'objects', 'meshes', 'armatures', 'images', 'materials')],
            bpy.context.mode, bpy.context.view_layer.objects.active.name,
            [o.name for o in bpy.context.selected_objects], [o.get(hair26.KEY) for o in bpy.data.objects])


def preview(**change):
    s = core26.Stage()
    report = studio26.OPS['hair_game'](dict(args, **change), s)
    return core26._jobs[core26.finish(s, 'export')['job']], report


clean = state()
for change, word in [(dict(budget=5), 'budget'), (dict(file='test.txt'), '.glb'), (dict(locks=[]), 'no lock'),
                     (dict(bone_budget=-1), 'bone_budget'), (dict(long=0.), 'long')]:
    try:
        preview(**change)
    except ValueError as exc:
        assert word in str(exc), exc
    else:
        raise AssertionError(change)
j, r = preview()
assert state()==clean and not path.exists()
assert r['strips']==2 and r['chains']==1 and r['before']>600>=r['triangles']>500, r
assert 0<r['vertex_error_mm']['mean']<r['vertex_error_mm']['p95']<10, r
assert core26.apply(j)['state']=='applied'
assert state()==clean, (state()[0], clean[0])
assert path.exists() and r['atlas']==(512, 512)
print('PASS game hair preview, budget, scratch scene and strips', r)

for kind in export22.PAIRS:
    p = path.with_name('hair_'+kind+'.png')
    assert export22._png(p)==[512, 512]
    img = bpy.data.images.load(str(p))
    a = export22._pixels(img, 512)
    bpy.data.images.remove(img)
    if kind=='paint':
        left, right = a[60:460, 45:85], a[60:460, 300:340]
        assert left[:50, :, 0].mean()>.5 and left[-50:, :, 2].mean()>.5, left.mean((0, 1))
        assert right[..., 1].mean()>.5 and right[..., 0].max()<.3, right.mean((0, 1))
        assert np.ptp(right[..., 1])>.03, 'Dabs disappeared on a flat colour'
        assert a[..., 3].min()<.1 and a[..., 3].max()>.9, 'Missing strand coverage'
    elif kind=='mask':
        assert np.ptp(a[..., 0])>.2 and a[..., 2].max()==0
    else:
        assert np.ptp(a[..., 0])>.03 and a[..., 2].min()>.6, 'Missing or inverted tangent-space relief'
print('PASS two brush colours, root to tip, fibre alpha, ORM and normal maps')

doc, binary = export22._read(path)
assert len(doc['meshes'])==1 and len(doc['images'])==3 and len(doc['skins'])==1
mat = doc['materials'][0]
assert 'normalTexture' in mat and 'occlusionTexture' in mat and mat['alphaMode']=='MASK'
assert bpy.ops.import_scene.gltf(filepath=str(path))=={'FINISHED'}
o, = [o for o in bpy.context.selected_objects if o.type=='MESH']
embedded = [export22._pixels(n.image, 512) for n in o.data.materials[0].node_tree.nodes if n.type=='TEX_IMAGE']
assert any(np.ptp(a[..., 0])>.2 and a[..., 2].max()<.02 for a in embedded), [a.mean((0, 1)) for a in embedded]
rig = hair26.rig_of(o)
assert len(rig.data.bones)==1+r['swing_bones'] and 'head' in rig.data.bones
assert len(core26.triangles(o))==r['triangles'] and len(o.data.uv_layers)==1
verts = core26.read(o.data.vertices)
assert np.max(np.abs(verts[:, 0]))<.3 and 1.66<verts[:, 2].max()<1.8, 'Posed or world offset leaked into export'
loops = np.empty(len(o.data.loops), 'i')
o.data.loops.foreach_get('vertex_index', loops)
uv = core26.read(o.data.uv_layers[0].data, 'uv', 2)
assert 0<uv.min()<uv.max()<1
weights = np.zeros((len(verts), len(o.vertex_groups)))
for v in o.data.vertices:
    for g in v.groups:
        weights[v.index, g.group] = g.weight
assert np.allclose(weights.sum(1), 1., atol=.0001)
head_weight = weights[:, o.vertex_groups['head'].index][loops]
assert np.allclose(head_weight[uv[:, 0]<.5], 1), 'Short and frozen locks should follow the head'
assert head_weight[uv[:, 1]<.02].min()>.99 and head_weight[(uv[:, 0]>.5)&(uv[:, 1]>.98)].max()<.01
assert np.count_nonzero(weights.sum(0)>0)==1+r['swing_bones']
scalp = hair.scalp
to_rest = np.array(scalp.rig.data.bones[scalp.bone].matrix_local)@scalp.back
for n in list(hair.rows)[:3]:
    root, tip = hair26.turn(to_rest, hair.lock(n).x[[0, -1]])
    for end, v in [(root, .006), (tip, .994)]:
        distance = np.linalg.norm(verts[loops]-end, axis=1)
        assert distance[np.abs(uv[:, 1]-v)<.001].min()<.035, (n, v)
centre = hair26.turn(to_rest, scalp.centre)
radial = strand26.unit(verts[loops]-centre)
normals = core26.read(o.data.corner_normals, 'vector')
alignment = strand26.dot(normals, radial)
assert alignment.mean()>.6 and alignment.std()>.04
print('PASS reimported GLB in rest space, one mesh, correct UVs, head roots, swing chain and radial normals')

try:
    preview()
except ValueError as exc:
    assert 'exists' in str(exc)
else:
    raise AssertionError('Would overwrite export')
path.write_bytes(b'changed since export')
assert core26.rollback(j)['state']=='reverted'
assert path.read_bytes()==b'changed since export' and not path.with_name('hair_mask.png').exists()
print('PASS rollback preserves later file edits')

# Two eligible locks have different lengths. Both should use the same short
# chain when there is only room for two extra bones.
shared_path = path.with_name('shared.glb')
_, fixed = preview(file=str(shared_path), bone_budget=0)
assert fixed['chains']==fixed['swing_bones']==0
shared_job, shared = preview(file=str(shared_path), long=.08, bone_budget=2)
assert shared['chains']==shared['shared_chains']==1 and shared['swing_bones']==2, shared
assert core26.apply(shared_job)['state']=='applied'
doc, binary = export22._read(shared_path)
assert len(doc['skins'][0]['joints'])==3
attrs = doc['meshes'][0]['primitives'][0]['attributes']
joints = export22._array(doc, binary, attrs['JOINTS_0'])
weights = export22._array(doc, binary, attrs['WEIGHTS_0'])
assert len(np.unique(joints[weights>.01]))==3 and np.allclose(weights.sum(1), 1, atol=.001)
assert core26.rollback(shared_job)['state']=='reverted' and not shared_path.exists()
print('PASS adjustable hair bone budget, shared chain and normalized weights')

# A place / paint / export request on an unrigged head. The atlas must see
# earlier steps, including the final strip on its second row.
plain = shapes26.head('Plain', dense=.6)['head']
plain.modifiers.clear()
plain.parent = None
bpy.context.view_layer.objects.active = plain
bpy.context.view_layer.update()
swatch = np.zeros((240, 480, 3), 'f')
for i, colour in enumerate([(.09, .12, .7), (.18, .7, .13), (.64, .24, .17), (.17, .65, .65)]):
    swatch[15:-15, i*120+8:(i+1)*120-8] = colour
img = hair27.write_pixels('Stripes', swatch)
second = path.with_name('new hair.glb')
batch = dict(head=plain.name, steps=[
    dict(op='hair_place', locks=[dict(at=[u, .6], preset='braid' if i==0 else 'side lock')
                                for i, u in enumerate([-.72, -.34, .28, .7])]),
    dict(op='hair_paint', lines=[dict(lock=i+1, picture=img.name, outline=[[x, .1], [x, .9]])
                                 for i, x in enumerate([.125, .375, .625, .875])]),
    dict(op='hair_game', budget=400, file=str(second), bones=False)])
before = state()
plan, reports = studio26.run(batch)
assert state()==before and not second.exists()
job = core26._jobs[core26.finish(plan, 'batch')['job']]
assert reports[-1]['strips']==4 and reports[-1]['chains']==0 and reports[-1]['triangles']<=400
assert core26.apply(job)['state']=='applied'
doc, _ = export22._read(second)
assert len(doc['skins'][0]['joints'])==1
sheet = bpy.data.images.load(str(second.with_name('new hair_paint.png')))
pixels = export22._pixels(sheet, 1024)
assert pixels.shape[:2]==(1024, 512)
assert pixels[640:880, 300:340, 1:3].mean()>.45, pixels[640:880, 300:340, :3].mean((0, 1))
bpy.data.images.remove(sheet)
assert core26.rollback(job)['state']=='reverted' and not second.exists()
assert state()==before, (state()[0], before[0])
print('PASS place, paint, export and undo together on an unrigged head with a braid and two rows of strips')

# Approval must not replace files that appeared while the preview was open.
later = path.with_name('later.glb')
preview_job, r = preview(file=str(later), locks=[1], budget=1000)
assert r['vertex_error_mm']==dict(mean=0., p95=0.)
later.write_bytes(b'artist export')
try:
    core26.apply(preview_job)
except ValueError as exc:
    assert 'exists' in str(exc)
else:
    raise AssertionError('Replaced later work')
assert later.read_bytes()==b'artist export' and not list(later.parent.glob('later_*.png'))
assert state()==before
print('PASS late file collision kept the other export, no stray pictures or scene changes')
