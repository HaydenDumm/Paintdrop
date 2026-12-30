"""Isolated Blender worker benchmark. Run with blender -b --factory-startup --python tests/bench_poke21.py."""
from pathlib import Path
import sys, types, time
import bpy
pkg=types.ModuleType('work')
pkg.__path__=[str(Path(__file__).resolve().parents[1]/'paintdrop')]
sys.modules['work']=pkg
from work import jobs21

bpy.ops.mesh.primitive_uv_sphere_add(segments=192,ring_count=96,radius=.25)
body=bpy.context.object
body.name='BodyTest'
bpy.ops.mesh.primitive_uv_sphere_add(segments=128,ring_count=64,radius=.251, location=(.002,0,0))
sock=bpy.context.object
sock.name='Sock'
bpy.ops.object.armature_add(enter_editmode=True)
rig=bpy.context.object
rig.name='Rig'
bone=rig.data.edit_bones[0]
bone.name='head'
for name in ['spine','thigh.L','thigh.R','shin.L','shin.R','arm.L','arm.R']:
    b=rig.data.edit_bones.new(name)
    b.head=(0,0,0)
    b.tail=(0,1,0)
bpy.ops.object.mode_set(mode='OBJECT')
for obj in (body,sock):
    # Uniform weights exercise a shared transform on each pose.
    for bone in rig.data.bones:
        obj.vertex_groups.new(name=bone.name).add(list(range(len(obj.data.vertices))),1./len(rig.data.bones),'REPLACE')
    obj.modifiers.new('rig','ARMATURE').object=rig
bpy.context.view_layer.update()
d={'poses':['run','turn','twist','crouch','arms'], 'body':body.name,'garment':sock.name,'rig':rig.name}
t=time.perf_counter()
job=jobs21.start('poke',d)
while (result:=jobs21.status(job['job']))['state']=='running':
    time.sleep(.15)
elapsed=time.perf_counter()-t
assert result['state']=='ready',result
print('PASS dense probe', 'body triangles', len(body.data.loop_triangles), 'garment triangles', len(sock.data.loop_triangles),
      'seconds', elapsed, 'measurement',result['result']['seconds'], 'picture',result['result']['picture'])
assert len(result['result']['poses'])==6
assert 175000 < result['result']['poses'][0]['area_mm2'] < 205000
assert result['result']['recommendation']['action']=='mask'
assert result['result']['seconds']<20
