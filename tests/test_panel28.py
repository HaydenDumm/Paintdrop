"""Sculpt Review panel registration and operator guards in background Blender."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import boot26
import bpy
import json
import numpy as np
import paintdrop
from paintdrop import panel28, sculpt28, live, forms

assert bpy.app.background and set(panel28.CLASSES) <= set(paintdrop.CLASSES)
for cls in panel28.CLASSES:
    bpy.utils.register_class(cls)
assert 'UNDO' in panel28.PAINTDROP_OT_change28.bl_options
assert not bpy.ops.paintdrop.review28.poll()
bpy.ops.mesh.primitive_uv_sphere_add(segments=40, ring_count=20)
obj = bpy.context.active_object
obj.name = 'Panel test head'
before = forms.field(obj.data.vertices)
images = list(bpy.data.images)
windows = len(bpy.context.window_manager.windows)
assert bpy.ops.paintdrop.review28(view='CLAY') == {'FINISHED'}
review = next(reversed(sculpt28.JOBS))
row = sculpt28.JOBS[review]
assert row['state'] == 'awaiting_review'
assert row['object'] == obj.name and not row['design']['material']
files = set(Path(bpy.app.tempdir).glob('SculptReview-*.png'))
assert bpy.ops.paintdrop.proof28(job=review) == {'FINISHED'}
path, = set(Path(bpy.app.tempdir).glob('SculptReview-*.png')) - files
assert path.read_bytes() == row['image']
path.unlink()
assert len(bpy.context.window_manager.windows) == windows and list(bpy.data.images) == images
assert bpy.context.active_object == obj and bpy.context.mode == 'OBJECT'
print('PASS panel review, on-demand PNG, no windows or image blocks')


def preview():
    spec = dict(steps=[dict(op='move', center=[0,-1,0], offset=[0,.01,0], radius=.45)],
                findings=[dict(region='lips', observed='Raised', cause='Too far forward',
                               preserve='Profile', check='Depth')])
    result = sculpt28.dispatch(dict(action='sculpt_preview', job=review, design=spec))
    return json.loads(result['note'])['job']


def change(job, **values):
    return bpy.ops.paintdrop.change28(job=job, **values)


job = preview()
assert change(review, confirmed=True, verdict='Smooth') == {'CANCELLED'}
assert change(job) == change(job, confirmed=True) == {'CANCELLED'}
assert np.array_equal(before, forms.field(obj.data.vertices))
assert change(job, confirmed=True, verdict='Depth looks right') == {'FINISHED'}
assert not np.array_equal(before, forms.field(obj.data.vertices))
assert change(job, confirmed=True, verdict='again') == {'CANCELLED'}
assert bpy.ops.paintdrop.cancel28(job=job) == {'CANCELLED'}
assert change(job, rollback=True) == {'CANCELLED'}
assert change(job, rollback=True, confirmed=True) == {'FINISHED'}
assert np.array_equal(before, forms.field(obj.data.vertices))
assert bpy.ops.paintdrop.cancel28(job=job) == {'FINISHED'}
assert job not in sculpt28.JOBS
print('PASS explicit approval, guarded application and rollback')

job = preview()
bpy.ops.object.mode_set(mode='EDIT')
assert not bpy.ops.paintdrop.review28.poll()
assert change(job, confirmed=True, verdict='Editing') == {'CANCELLED'}
assert bpy.context.mode == 'EDIT_MESH'
bpy.ops.object.mode_set(mode='OBJECT')
obj.data.vertices[10].co.x += .01
assert change(job, confirmed=True, verdict='Stale') == {'CANCELLED'}
assert bpy.ops.paintdrop.cancel28(job=job) == {'FINISHED'}
assert bpy.ops.paintdrop.cancel28(job=review) == {'FINISHED'}
live.close()
for cls in reversed(panel28.CLASSES):
    bpy.utils.unregister_class(cls)
for cls in panel28.CLASSES:
    bpy.utils.register_class(cls)
for cls in reversed(panel28.CLASSES):
    bpy.utils.unregister_class(cls)
print('PASS no mode switch, stale review refusal and panel reload')
