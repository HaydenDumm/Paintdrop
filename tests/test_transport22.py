"""Portrait transport in background Blender. Pass a built extension folder or nothing for the source tree."""
import json
from pathlib import Path
import sys
import tempfile
import time
import types

import bpy
import numpy as np

root=Path(__file__).resolve().parents[1]
folder=sys.argv[-1] if '--' in sys.argv and Path(sys.argv[-1],'paintdrop').is_dir() else ''
if folder:
    sys.path.insert(0,folder)
else:
    pkg=types.ModuleType('paintdrop')
    pkg.__path__=[str(root/'paintdrop')]
    sys.modules['paintdrop']=pkg
from paintdrop import bridge, live, wardrobe21, jobs22, studio22, panel22, links21, after

STUB='''
import bpy
import numpy as np
def run(action,d):
    head=bpy.data.objects[d['head']]
    hair=bpy.data.objects[d['hair'][0]]
    if action=='face_check':
        fault=dict(id='fringe_gap',severity=.9,value=np.float32(18.7),limit=8,unit='mm',where=[0,0,0],
                   fix=dict(action='hair_fit',design={'mode':'fringe'}),note='x'*300)
        return dict(ok=False,score=float('nan'),faults=[fault]*9,metrics={str(i):[.1]*40 for i in range(20)})
    if action=='hair_fit':
        if d.get('mode')=='bad':
            raise ValueError('Name a mode')
        for block in [hair.data.vertices]+[k.data for k in (hair.data.shape_keys.key_blocks if hair.data.shape_keys else ())]:
            for p in block:
                p.co.x+=.25
        return dict(moved=len(hair.data.vertices))
    import bmesh
    bm=bmesh.new()
    bm.from_mesh(head.data)
    bm.faces.ensure_lookup_table()
    bmesh.ops.poke(bm,faces=bm.faces[:6])
    bm.to_mesh(head.data)
    bm.free()
    head.data.shape_keys.key_blocks['open'].value=1
    head.data.materials.append(bpy.data.materials.new('Mouth'))
    head.data.polygons[0].material_index=1
    mesh=bpy.data.meshes.new('Teeth')
    mesh.from_pydata([(0,0,0),(.1,0,0),(0,.1,0)],[],[(0,1,2)])
    mesh.materials.append(head.data.materials[0])
    mesh.materials.append(bpy.data.materials['Mouth'])
    teeth=bpy.data.objects.new('Teeth',mesh)
    head.users_collection[0].objects.link(teeth)
    teeth.parent=head.parent
    teeth.matrix_world=head.matrix_world
    teeth.shape_key_add(name='Basis')
    teeth.shape_key_add(name='open')
    f=mesh.shape_keys.key_blocks['open'].driver_add('value')
    v=f.driver.variables.new()
    v.targets[0].id_type='KEY'
    v.targets[0].id=head.data.shape_keys
    v.targets[0].data_path='key_blocks["open"].value'
    f.driver.expression='var'
    teeth.modifiers.new('Armature','ARMATURE').object=head.parent
    return dict(created=['Teeth'])
'''
real=dict(jobs22.MODULES)
stubs=Path(tempfile.mkdtemp())
(stubs/'stub22.py').write_text(STUB)
jobs22.SEARCH=[str(stubs)]
jobs22.MODULES.update({k:'stub22' for k in jobs22.MODULES})
links21.register()
bpy.utils.register_class(wardrobe21.PAINTDROP_OT_wardrobe_change)
panel22.register()

# A small character, off centre, with a rig, expressions and drivers on both sides.
for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj)
scene=bpy.context.scene
home=bpy.data.collections.new('Persona')
scene.collection.children.link(home)
rig=bpy.data.objects.new('Rig',bpy.data.armatures.new('Rig'))
rig.location.x=2.45


def ball(name,scale,at=(0,0,0)):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32,ring_count=16,radius=scale,location=at)
    obj=bpy.context.object
    for col in list(obj.users_collection):
        col.objects.unlink(obj)
    home.objects.link(obj)
    obj.name=obj.data.name=name
    obj.parent=rig
    return obj


home.objects.link(rig)
head=ball('Face | One',.12)
hair=ball('Hair | One',.13)
eye=ball('Eye.L | One',.02,(.03,-.1,0))
other=ball('Hair | Two',.13)
skin=bpy.data.materials.new('Skin')
head.data.materials.append(skin)
head['note']=7
head.data['tag']='keep'
head.vertex_groups.new(name='Head').add(range(100),.5,'REPLACE')
for name in ('Basis','blink','open'):
    head.shape_key_add(name=name)
keys=head.data.shape_keys
keys.key_blocks['blink'].value=.25
f=keys.key_blocks['open'].driver_add('value')
v=f.driver.variables.new()
v.targets[0].id=rig
v.targets[0].data_path='location.z'
f.driver.expression='var'
f=eye.driver_add('location',2)
v=f.driver.variables.new()
v.targets[0].id_type='KEY'
v.targets[0].id=keys
v.targets[0].data_path='key_blocks["blink"].value'
f.driver.expression='var*.01'
bpy.context.view_layer.objects.active=hair
bpy.context.view_layer.update()


def call(action,**kw):
    return json.loads(live.call(dict(action=action,**kw)))


def wait(job,**kw):
    began=time.monotonic()
    while time.monotonic()-began<40:
        out=call('status',job=job,**kw)
        if out['state']!='running':
            return out
        time.sleep(.05)
    raise AssertionError('Worker timeout')


def fails(text,fn):
    try:
        fn()
    except ValueError as exc:
        assert text in str(exc),exc
        return
    raise AssertionError('Expected: '+text)


# Two workers, no third.
began=time.monotonic()
check=call('face_check',object='Face | One')
assert check['using']==dict(hair=['Hair | One'],eyes=['Eye.L | One']),check
bad=call('hair_fit',design=dict(head='Face | One',mode='bad'))
fails('Two workers',lambda:call('mouth',design=dict(head='Face | One')))
fails('head',lambda:call('mouth',design={}))
fails('Not in this scene',lambda:call('hair_fit',design=dict(head='Face | One',parts=['Nobody'])))
out=wait(check['job'])
print('worker s',round(time.monotonic()-began,2))
text=json.dumps(out)
assert out['state']=='ready' and out['result']['count']==9 and len(text)<=600,(len(text),text)
assert out['result']['faults'][0]['fix']=='hair_fit' and out['result']['faults'][0]['value']==18.7
full=call('status',job=check['job'],detail=True)
assert len(full['result']['metrics'])==20 and full['result']['score'] is None
fails('Nothing to apply',lambda:call('apply',job=check['job'],confirmed=True))
out=wait(bad['job'])
assert out['state']=='failed' and out['error']=='Name a mode',out
print('PASS check, short',len(text),'chars')

# Same topology: coordinates in place, the datablock and mode stay.
job=call('hair_fit',design=dict(head='Face | One'))['job']
mesh,x=hair.data,hair.data.vertices[3].co.x
assert wait(job)['changes']==1
assert call('apply',job=job)['state']=='confirmation' and hair.data.vertices[3].co.x==x
revision=after.revision
out=call('apply',job=job,confirmed=True)
assert out['state']=='applied' and hair.data==mesh and abs(hair.data.vertices[3].co.x-x-.25)<1e-6,out
assert after.revision==revision and bpy.context.mode=='OBJECT' and bpy.context.object==hair
assert call('apply',job=job,confirmed=True)['state']=='applied' and abs(hair.data.vertices[3].co.x-x-.25)<1e-6
print('PASS copy in place')

# A stroke after the snapshot wins over the result, elsewhere it does not matter.
job=call('hair_fit',design=dict(head='Face | One'))['job']
other.data.vertices[0].co.x+=1
out=wait(job)
assert out['state']=='ready',out
head.data.shape_keys.key_blocks['blink'].data[5].co.x+=.01
out=call('apply',job=job,confirmed=True)
assert out['state']=='stale' and 'Face | One' in out['note'] and abs(hair.data.vertices[3].co.x-x-.25)<1e-6,out
print('PASS stale')

# New topology and a new object, with every driver on the right shape keys.
bpy.context.preferences.edit.use_global_undo=True
bpy.ops.ed.undo_push(message='Before')
old=(len(head.data.vertices),head.data.name,len(bpy.data.materials),len(bpy.data.meshes))
job=call('mouth',design=dict(head='Face | One'))['job']
out=wait(job)
assert out['state']=='ready' and out['changes']==2,out
out=call('apply',job=job,confirmed=True)
assert out['state']=='applied' and out['created']==['Teeth'],out
assert len(json.dumps(out))<=600


def verify():
    head,eye,teeth=(bpy.data.objects[n] for n in ('Face | One','Eye.L | One','Teeth'))
    keys=head.data.shape_keys
    assert len(head.data.vertices)==old[0]+6 and head.data.name==old[1]
    assert [k.name for k in keys.key_blocks]==['Basis','blink','open']
    assert abs(keys.key_blocks['blink'].value-.25)<1e-6
    assert keys.animation_data.drivers[0].driver.variables[0].targets[0].id==bpy.data.objects['Rig']
    assert eye.animation_data.drivers[0].driver.variables[0].targets[0].id==keys
    assert teeth.data.shape_keys.animation_data.drivers[0].driver.variables[0].targets[0].id==keys
    assert head['note']==7 and head.data['tag']=='keep'
    assert [g.name for g in head.vertex_groups]==['Head'] and abs(head.data.vertices[5].groups[0].weight-.5)<1e-6
    assert [m.name for m in head.data.materials]==['Skin','Mouth'] and head.data.polygons[0].material_index==1
    assert [m.name for m in teeth.data.materials]==['Skin','Mouth'] and teeth.data.materials[0]==head.data.materials[0]
    assert teeth.parent==bpy.data.objects['Rig'] and teeth.modifiers[0].object==teeth.parent
    assert teeth.users_collection[0].name=='Persona' and teeth.data.name=='Teeth'
    assert np.allclose(teeth.matrix_world,head.matrix_world)
    assert len(bpy.data.materials)==old[2]+1 and len(bpy.data.meshes)==old[3]+1,[m.name for m in bpy.data.meshes]
    assert not [m.name for m in list(bpy.data.materials)+list(bpy.data.meshes) if '.0' in m.name or 'pt22' in m.name]
    # The rig opens the mouth, the teeth follow.
    bpy.data.objects['Rig'].location.z=.5
    bpy.context.view_layer.update()
    graph=bpy.context.evaluated_depsgraph_get()
    value=teeth.evaluated_get(graph).data.shape_keys.key_blocks['open'].value
    bpy.data.objects['Rig'].location.z=0
    bpy.context.view_layer.update()
    assert abs(value-.5)<1e-5,value


verify()
print('PASS swap, drivers, new object')
if bpy.ops.ed.undo.poll():
    bpy.ops.ed.undo_push(message='After')
    bpy.ops.ed.undo()
    bpy.ops.ed.undo()
    print('undo:',len(bpy.data.objects['Face | One'].data.vertices)==old[0],'Teeth' not in bpy.data.objects)
    assert len(bpy.data.objects['Face | One'].data.vertices)==old[0] and 'Teeth' not in bpy.data.objects
    bpy.ops.ed.redo()
    verify()
    print('PASS undo and redo')
else:
    print('SKIPPED undo, no undo stack here')

# A saved brief fills in the names and guards what must not change. Parts of a mouth are no object names.
design=dict(character='One',head='Face | One',hair=['Hair | One'],never_change=['Hair | One'])
call('brief',design=design,confirmed=True)
job=call('hair_fit',design=dict(character='One'))['job']
wait(job)
fails('protects',lambda:call('apply',job=job,confirmed=True))
call('cancel',job=job)
job=call('mouth',design=dict(character='One',parts=['teeth','bag']))
assert job['state']=='running',job
call('cancel',job=job['job'])
print('PASS brief, protection, parts of the mouth')

# Cancel, and the panel operator.
job=call('hair_fit',design=dict(head='Face | One'))['job']
assert call('cancel',job=job)['state']=='cancelled' and not (jobs22.jobs[job]['folder']/'snapshot.blend').exists()
fails('Unknown',lambda:call('status',job='pt-none'))
wm=bpy.context.window_manager
wm.pt22_head='Face | One'
assert bpy.ops.paintdrop.portrait_task(operation='face_check')=={'FINISHED'}
wait(wm.pt22_job)
bpy.ops.paintdrop.portrait_task(operation='status')
assert 'fringe gap 18.7 mm' in wm.pt22_report and wm.pt22_state=='checked',wm.pt22_report
print('PASS cancel, panel')
for name in ('brief','lesson'):
    assert name in live.schema['input_schema']['properties']['action']['enum']
live.close()
assert not jobs22.jobs
panel22.unregister()
print('TRANSPORT 0.2.2 OK')
