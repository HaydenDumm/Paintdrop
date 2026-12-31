"""Face paint on generated heads: old layers stay, the mirror follows the surface, one side copies to the other and back."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent)); import boot26
import tempfile

import bpy
import numpy as np
from paintdrop import core26, facepaint as fp, paint26 as p26
import shapes26

if not hasattr(bpy.types.WindowManager, 'pd_face_brush'):
    fp.register()
ctx = bpy.context


def ready(o, scale=512):
    """A head with the three layers of an older version, painted unevenly."""
    ctx.view_layer.objects.active = o
    o.data.materials[0] = mat = bpy.data.materials.new('Skin of '+o.name)
    mat.use_nodes = True
    fp.build(ctx, o, 'Face Paint')
    for i in (0, 1, 2):
        fp.layer(mat, i)
        fp._nodes(mat, i)[0].image.scale(scale, scale)
    return mat


def dab(o, mat, i, where, radius, colour):
    """Paint within `radius` mm of a head-local place, straight into the picture."""
    image = fp._nodes(mat, i)[0].image
    m = p26.surface_map(o, mat, image.size[0])
    q = p26.local(o, m, m['place'])
    near = q[np.argmin(np.linalg.norm(q-where, axis=1))]
    a = p26.pixels(image)
    a[m['at'][np.linalg.norm(q-near, axis=1)<radius]] = colour
    p26.show(image, a)
    return near


def spots(o, mat, i):
    image = fp._nodes(mat, i)[0].image
    m = p26.surface_map(o, mat, image.size[0])
    return p26.local(o, m, m['place']), p26.pixels(image)[m['at']]


def middle(m):
    """Where the middle plane crosses X at the height of the head."""
    c, n = m['place'].mean(0), m['normal']
    return (m['offset']-c[1]*n[1]-c[2]*n[2])/n[0]


one = shapes26.head('one')['head']
mat = ready(one)
m = p26.surface_map(one, mat, 512)
assert abs(middle(m))<2e-4 and m['sure']>.97, (middle(m), m['sure'])
for k in one.data.shape_keys.key_blocks[1:]:
    k.value = 0
assert p26.native(one, mat)
x0, y0, z0 = p26.eyes(one, m).mean(0)
assert p26.facing(one, m)==-1 and x0>5
dab(one, mat, 0, (x0, y0, z0-25), 9, (.8, .3, .3, .4))
dab(one, mat, 2, (x0, y0, z0+8), 4, (.1, .0, .1, 1.))

# Before 0.2.6 there was no version mark on the material.
del mat['pd_face_layers']
for i, old in enumerate(('Skin and blush', 'Lips', 'Eyeliner')):
    fp._nodes(mat, i)[0].label = old
was = {i: p26.pixels(fp._nodes(mat, i)[0].image) for i in range(3)}
fp._nodes(mat, 1)[1].inputs[0].default_value = .5
fp.migrate(mat)
assert [fp.title(mat, i) for i in fp.stack(mat)]==[fp.OLDER, 'Lips', 'Liner']
for i in (3, 0, 7, 5):
    fp.layer(mat, fp.resolve(mat, i))
assert [fp.title(mat, i) for i in fp.stack(mat)]==[fp.OLDER, 'Complexion', 'Blush', 'Eye shadow', 'Lips', 'Liner', 'Persona markings']
assert all((p26.pixels(fp._nodes(mat, i)[0].image)==a).all() for i, a in was.items())
assert fp._nodes(mat, 1)[1].inputs[0].default_value==.5 and not fp.feeds(mat)
node, chain = fp._pigment(mat).links[0].from_node, []
while node:
    chain.append(int(node.name.split()[-1]))
    node = node.inputs[1].links[0].from_node if node.inputs[1].links else None
assert chain[::-1]==fp.stack(mat), chain
print('PASS old layers keep pixels, order and opacity, new ones come around them')

# A persona elsewhere, turned head, middle off the object's own axis, nose pushed aside.
two = shapes26.head('two', rig_at=(2.4, .3, 0), drop=.02, seed=3)
o = two['head']
co = core26.read(core26.block_of(o)).copy()
nose = np.exp(-((co-co[np.argmin(co[:, 1])])/.012)**2).prod(1)
for k in o.data.shape_keys.key_blocks:
    a = core26.read(k.data)
    a[:, 0] += .013+.003*nose
    k.data.foreach_set('co', a.ravel())
two['rig'].pose.bones['head'].rotation_mode = 'XYZ'
two['rig'].pose.bones['head'].rotation_euler = (.1, .4, .1)
ctx.view_layer.update()
mat2 = ready(o)
n = p26.surface_map(o, mat2, 512)
assert abs(middle(n)-.013)<8e-4, middle(n)
assert not p26.native(o, mat2)
print('PASS middle plane', round(middle(n)*1000, 2), 'mm, sure', round(n['sure'], 3), 'map s', round(n['seconds'], 2))

image = fp._nodes(mat2, 2)[0].image
dab(o, mat2, 2, (-x0, y0, z0-32), 2, (0, .2, .9, 1.))       # a scar that must stay
before = p26.pixels(image)
at = dab(o, mat2, 2, (x0, y0, z0+8), 5, (.6, .1, .1, .7))
after = p26.pixels(image)
where, colour = p26.carry(before, after, n)
q, _ = spots(o, mat2, 2)
hit = np.isin(n['at'], where)
centre = q[hit].mean(0)
drawn = q[np.abs(after-before)[n['at']].max(1)>.01].mean(0)
assert np.abs(centre-drawn*[-1, 1, 1]).max()<.8, (centre, drawn)
assert np.abs(np.median(colour, 0)-[.6, .1, .1, .7]).max()<.02
assert abs(len(where)/(np.abs(after-before).max(1)>.01).sum()-1)<.25
print('PASS a stroke lands on the other side, off by mm', np.round(np.abs(centre-drawn*[-1, 1, 1]), 2))

# The live follower with undo and redo as Blender does them: it only knows its own side.
p26._live.update(image=image.name, head=o.name, mat=mat2.name, before=before, journal=[], done=0, stroke=False, undo=False, idle=0)
wrote = p26.flush()
full = p26.pixels(image)
assert wrote==len(where) and p26.flush()==0
p26.show(image, before); p26._live['undo'] = True; p26.flush()
assert np.abs(p26.pixels(image)-before).max()<.003
p26.show(image, after); p26._live['undo'] = True; p26.flush()
assert np.abs(p26.pixels(image)-full).max()<.003
p26._live.clear()
print('PASS undo and redo take the mirrored side along')

p26.show(image, after)
others = p26.pixels(fp._nodes(mat2, 0)[0].image)
stage = core26.Stage()
r = p26.OPS['mirror_copy'](dict(head=o.name, layer='Liner', source='l', region='eye'), stage)
assert r['changed_px']>50 and r['bounds_mm'][1][0]<0 and (p26.pixels(image)==after).all()
j = core26.finish(stage, 'Copy liner', r)
assert core26.apply(core26._jobs[j['job']])['state']=='applied'
q, c = spots(o, mat2, 2)
scar = (np.linalg.norm(q-[-x0, y0, z0-32], axis=1)<20)&(c[:, 2]>.8)
assert scar.any(), 'the scar outside the eye box is gone'
left, right = (c[:, 3]>.1)&(q[:, 0]>0), (c[:, 3]>.1)&(q[:, 0]<0)&~scar
assert abs(left.sum()/right.sum()-1)<.2
assert (p26.pixels(fp._nodes(mat2, 0)[0].image)==others).all()
assert core26.rollback(core26._jobs[j['job']])['state']=='reverted'
assert np.abs(p26.pixels(image)-after).max()<1e-6
print('PASS one side copied, other layers untouched, taken back exactly:', r)

rows = p26.OPS['layers'](dict(head=o.name), core26.Stage())
assert {x['layer']: x['symmetric'] for x in rows['layers']}=={'Complexion': True, 'Lips': True, 'Liner': False}, rows
stage = core26.Stage()
assert p26.OPS['mirror'](dict(head=o.name, on=True), stage)['how']=='surface map'
stage.steps[0][0]()
with tempfile.TemporaryDirectory() as folder:
    path = str(Path(folder)/'heads.blend')
    bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
    bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
    assert p26.mirror_on(bpy.data.objects['Head | two']) and not p26.mirror_on(bpy.data.objects['Head | one'])
for bad in (dict(source='x'), dict(layer='Nose'), dict(region='toe'), dict(region=[[-5, 0, 0], [5, 9, 9]])):
    try:
        p26.OPS['mirror_copy'](dict(dict(head='Head | two', layer='Liner'), **bad), core26.Stage())
    except ValueError as err:
        assert len(str(err))>10
    else:
        raise AssertionError(bad)
print('PASS Mirror X per character survives reopening, bad input is explained')
