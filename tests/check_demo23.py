"""Exercise a generated LiveStudio.blend. Leave all files and the artist's Blender unchanged.

blender -b --factory-startup --disable-autoexec LiveStudio.blend --python-exit-code 1 \
  -P tests/check_demo23.py -- <extracted extension parent>
"""
import sys
import time

import bpy
import numpy as np

assert bpy.app.background and bpy.context.scene['Paintdrop comparison'] == 'Live Studio 0.2.3'
sys.path.insert(0, sys.argv[-1])
from paintdrop import forms, live

body = bpy.data.objects['PD | Production Body']
face = bpy.data.objects['PD | Production Face']


def snapshot(obj):
    return [forms.field(obj.data.vertices)] + [forms.field(k.data) for k in obj.data.shape_keys.key_blocks]


def unchanged(obj, before):
    after = snapshot(obj)
    return len(before) == len(after) and all(np.array_equal(x,y) for x,y in zip(before,after))


def call(**data):
    info = live.dispatch(data)
    deadline = time.monotonic()+60.
    while info['state'] == 'running' and time.monotonic() < deadline:
        time.sleep(.01)
        info = live.dispatch(dict(action='status', job=info['job'], detail=True))
    print(info, flush=True)
    return info


bpy.ops.object.select_all(action='DESELECT')
face.select_set(True)
bpy.context.view_layer.objects.active = face
assert 'FINISHED' in bpy.ops.object.mode_set(mode='SCULPT')
original = snapshot(body)
face_before = snapshot(face)
steps = [dict(object=body.name, op='inspect'),
         dict(object=body.name, op='polish', region='calf.L', strength=.36, symmetry=True),
         dict(object=body.name, op='validate')]
try:
    for trial in range(2):
        report = call(action='live', detail=True, confirmed=True, design=dict(steps=steps))
        assert report['state'] == 'applied' and not unchanged(body, original)
        assert bpy.context.mode == 'SCULPT' and bpy.context.active_object == face
        assert unchanged(face, face_before)
        if trial:
            assert report['warm'] and not report['sent']
        assert call(action='rollback', job=report['job'])['state'] == 'reverted'
        assert unchanged(body, original)
        assert bpy.context.mode == 'SCULPT' and bpy.context.active_object == face
        assert unchanged(face, face_before)
finally:
    live.close()
print('LIVE STUDIO 0.2.3 SCULPT AND ROLLBACK OK')
