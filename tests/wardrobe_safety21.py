"""Disposable background integration check. Pass extracted package parent after --."""
import sys,time,tempfile
from pathlib import Path
import bpy
assert bpy.app.background
sys.path.insert(0,sys.argv[-1])
from paintdrop import live, links21, wardrobe21, versions21
links21.register()
versions21.register()
bpy.utils.register_class(wardrobe21.PAINTDROP_OT_wardrobe_change)
objects=bpy.data.objects
body=objects['Cube']
body.name='Test Body'
collection=bpy.data.collections.new('Outfit')
bpy.context.scene.collection.children.link(collection)
garment=body.copy()
garment.data=body.data.copy()
garment.name='Test Coat'
collection.objects.link(garment)
garment.scale*=1.04
bpy.context.view_layer.update()
mask=body.modifiers.new('Coverage','MASK')
group=body.vertex_groups.new(name='Coverage')
group.add([0],1,'REPLACE')
mask.vertex_group=group.name
links21.link(garment,body,mask,'while worn')
collection.hide_viewport=True
bpy.context.view_layer.update()
links21.tick()
assert not mask.show_viewport
collection.hide_viewport=False
bpy.context.view_layer.update()
links21.tick()
assert mask.show_viewport
print('PASS collection')
bpy.context.preferences.edit.use_global_undo=True
work=Path(tempfile.mkdtemp())
partfile=work/'coat.blend'
bpy.data.libraries.write(str(partfile),{garment})
cfg=dict(file=str(partfile),names=[garment.name],collection=collection.name,protected=[body.name])
garment.data.vertices[0].co.z+=.03
before=garment.data.vertices[0].co.z
bpy.ops.ed.undo_push(message='Fixture')
req=dict(action='apply_parts',design=cfg)
rev=live.dispatch(req)['since']
out=live.dispatch(dict(req,since=rev,confirmed=True))
assert out['state']=='applied',out
assert garment.data.vertices[0].co.z!=before
if bpy.ops.ed.undo.poll():
    bpy.ops.ed.undo()
    assert bpy.data.objects['Test Coat'].data.vertices[0].co.z==before
    print('PASS undo')
else:
    print('SKIP native undo unavailable in this session')
body=bpy.data.objects['Test Body']
garment=bpy.data.objects['Test Coat']
assert body.pd21_links[0].garment==garment
task=live.dispatch(dict(action='poke',design=dict(garment=garment.name,body=body.name)))
assert task['state']=='running'
# The fixture simulates the artist entering Sculpt after dispatch.
bpy.context.view_layer.objects.active=body
bpy.ops.object.mode_set(mode='SCULPT')
p=wardrobe21.jobs21.jobs[task['job']]['process']
p.wait(timeout=60)
assert p.returncode==0
req=dict(action='apply',job=task['job'],since=task['since'],confirmed=True)
assert live.dispatch(req)['state']=='busy'
assert bpy.context.mode=='SCULPT'
garment.hide_set(True)
links21.tick()
assert not body.modifiers['Coverage'].show_viewport
garment.hide_set(False)
links21.tick()
assert body.modifiers['Coverage'].show_viewport
assert bpy.context.mode=='SCULPT'
print('PASS sculpt guard and visibility')
bpy.ops.object.mode_set(mode='OBJECT')
body.data.vertices[0].co.z+=.001
assert live.dispatch(req)['state']=='stale'
print('PASS stale')
