"""Too many layers turn a model pink. Sharing cures it, keeps the picture, and can be taken back."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent)); import boot26
import os

import bpy
import numpy as np
from paintdrop import core26, layers27, studio26

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'
scene.render.resolution_x = scene.render.resolution_y = 16
scene.eevee.taa_render_samples = 1
scene.view_settings.view_transform = 'Raw'
cam = bpy.data.objects.new('Camera', bpy.data.cameras.new('Camera'))
cam.location = 0, 0, 3
scene.collection.objects.link(cam)
scene.camera = cam
MANY = 17
objects = []
m = bpy.data.materials.new('Crowded')
m.use_nodes = True
t = m.node_tree
t.nodes.clear()
last = None
for i in range(MANY):
    n = t.nodes.new('ShaderNodeAttribute'); n.attribute_name = 'Value %02d'%i
    k = t.nodes.new('ShaderNodeMath'); k.operation = 'MULTIPLY_ADD'; k.inputs[1].default_value = 1+i/10
    t.links.new(n.outputs['Fac' if i%2 else 'Color'], k.inputs[0])
    if last:
        t.links.new(last, k.inputs[2])
    else:
        k.inputs[2].default_value = 0
    last = k.outputs[0]
glow = t.nodes.new('ShaderNodeEmission'); t.links.new(last, glow.inputs[0])
t.links.new(glow.outputs[0], t.nodes.new('ShaderNodeOutputMaterial').inputs[0])
for name in ('Head | A', 'Head | B'):            # both personas wear the same material, one of them lacks a layer
    bpy.ops.mesh.primitive_plane_add(size=4)
    o = bpy.context.object
    o.name = name
    for i in range(MANY-(name[-1]=='B')):
        o.data.attributes.new('Value %02d'%i, 'FLOAT', 'POINT').data.foreach_set('value', np.full(4, .01+.001*i, np.float32))
    o.data.materials.append(m)
    objects.append(o)
bpy.context.view_layer.update()


def seen(o):
    for x in objects:
        x.hide_render = x!=o
    scene.render.filepath = os.path.join(bpy.app.tempdir, 'l.png')
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(scene.render.filepath)
    p = np.array(img.pixels[:]).reshape(-1, 4)[136, :3]
    bpy.data.images.remove(img)
    return p


def record():
    return sorted((n.name, n.attribute_name) for n in t.nodes if n.type=='ATTRIBUTE'), sorted((l.from_node.name, l.from_socket.identifier, l.to_node.name, l.to_socket.identifier) for l in t.links), [sorted(a.name for a in o.data.attributes) for o in objects]


want = [sum((.01+.001*i)*(1+i/10) for i in range(MANY-k)) for k in (0, 1)]
A, B = objects
pink = seen(A)
assert layers27.crowded(A)=={'Crowded': MANY}
r = layers27.layers_check(dict(head=A.name), core26.Stage())
assert r['too_many']==['Crowded'] and 'layers_share' in studio26.OPS, r
before, stage = record(), core26.Stage()
r = layers27.layers_share(dict(head=A.name), stage)
assert record()==before, 'A preview changed the material'
job = core26.finish(stage, 'layers', r)['job']
core26.apply(core26._jobs[job])
assert not layers27.crowded(A) and r['after']['Crowded']==len(layers27.used(m))<=layers27.LIMIT-2, r
got = seen(A), seen(B)
if pink[0]>.9 and pink[1]<.1:                    # needs a graphics card
    assert all(np.abs(g-w).max()<.012 for g, w in zip(got, want)), (got, want)
    print('PASS pink before, right on both heads after: %d layers, now %d'%(MANY, r['after']['Crowded']))
else:
    print('PASS counts only, nothing was drawn pink here', pink)
assert core26.rollback(core26._jobs[job])['state']=='reverted' and record()==before
layers27.register()
bpy.context.view_layer.objects.active = A
assert bpy.ops.paintdrop.layers_share()=={'FINISHED'} and not layers27.crowded(A)
assert bpy.ops.paintdrop.layers_share()=={'FINISHED'}
layers27.unregister()
print('PASS taken back exactly, and the button')
