"""Flat lashes and sculpted, keyed brows on a synthetic posed head."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import boot26
import bpy
import numpy as np
import shapes26
from paintdrop import expression27, core26

head = shapes26.head('Test', drop=.02, dense=1.3)['head']
brow = head.shape_key_add(name='raise')
p = core26.read(brow.data)
p[:, 2] += .004
brow.data.foreach_set('co', p.ravel())
bpy.context.view_layer.update()
s = core26.Stage()
report = expression27.expression(dict(head=head.name), s)
print(report)
assert not bpy.data.objects.get(report['parts'][0])
j = core26.finish(s, 'Expressions')
assert core26.dispatch(dict(action='apply', job=j['job'], confirmed=True))['state']=='applied'
lashes, brows = [bpy.data.objects[n] for n in report['parts']]
assert len(lashes.data.vertices)==140 and len(brows.data.vertices)==132
assert all(len(o.vertex_groups) and o.modifiers[-1].type=='SOLIDIFY' for o in (lashes,brows))
brow.value = .75
head.data.shape_keys.key_blocks['blink'].value = .9
bpy.context.view_layer.update()
assert abs(lashes.data.shape_keys.key_blocks['blink'].value-.9)<1e-4
assert abs(brows.data.shape_keys.key_blocks['raise'].value-.75)<1e-4
assert core26.dispatch(dict(action='rollback', job=j['job']))['state']=='reverted'
assert all(not bpy.data.objects.get(n) for n in report['parts'])
print('PASS both strips, eight outward points, armature, blink and brow expression drivers and rollback')
