"""Run in --factory-startup -b. Uses disposable meshes, no artist scene."""
from pathlib import Path
import sys
import time
import types
import bpy
import numpy as np

assert bpy.app.background
pkg=types.ModuleType('pt23')
pkg.__path__=[str(Path(__file__).resolve().parents[1]/'paintdrop')]
sys.modules['pt23']=pkg
from pt23 import face22, check22, bridge, live, wardrobe21, jobs22, studio22, runner23

bpy.utils.register_class(wardrobe21.PAINTDROP_OT_wardrobe_change)
bpy.ops.mesh.primitive_uv_sphere_add(radius=.12,segments=64,ring_count=32,location=(.5,0,.5))
head=bpy.context.object
head.name='Face'
head.shape_key_add(name='Basis')
head.shape_key_add(name='smile')
legs=bpy.data.objects['Cube']
legs.location.x=3
bpy.context.view_layer.update()
d=dict(head=head.name,hair=[],eyes=[])
move=dict(d,landmarks={'chin':[.5,-.07,.398]},radius_mm=50)


def run(action,design=d):
    start=time.monotonic()
    req=studio22.dispatch(dict(action=action,design=design))
    assert req['state']=='running',req
    key=req['job']
    j=jobs22.jobs[key]
    assert 'marker' in j and not (j['folder']/'snapshot.blend').exists(),j
    incoming=(j['folder']/'input.npz').stat().st_size
    proc=j['process']
    proc.wait(timeout=20)
    status=studio22.dispatch(dict(action='status',detail=True,job=key))
    elapsed=time.monotonic()-start
    print(action,'pid',proc.pid,'bytes',incoming,'seconds',round(elapsed,4))
    assert status['state']=='ready',status
    return key,status['result'],proc.pid,incoming,elapsed


try:
    first,actual,pid,bytes0,t0=run('face_match')
    assert actual==face22.face_match(d),actual
    _,actual,pid1,bytes1,t1=run('face_match')
    assert pid==pid1 and bytes1<bytes0//10
    print('Warm savings %.1f%%'%(100*(1-t1/t0)))
    _,actual,_,_,_=run('face_check')
    assert actual==jobs22.tidy(check22.face_check(d)),actual
    # One upstream key edit should travel sparsely.
    head.data.shape_keys.key_blocks[0].data[8].co.y-=.02
    _,actual,_,bytes2,_=run('face_check')
    assert actual==jobs22.tidy(check22.face_check(d)) and bytes2<bytes0//5
    # A second preview must not inherit the previous worker's edits.
    k,report,_,_,_=run('face_match',move)
    assert jobs22.jobs[k]['result']['changes']
    _,before,_,_,_=run('face_match')
    assert before==face22.face_match(d)
    with np.load(jobs22.jobs[k]['folder']/'output.npz') as a:
        ids=a['i0']
        hit=int(ids[0])
        miss=next(i for i in range(len(head.data.vertices)) if i not in ids)
    # Artist moved an affected vertex. No writes or mode changes.
    head.data.vertices[hit].co.y+=.01
    assert studio22.dispatch(dict(action='apply',job=k,confirmed=True))['state']=='stale'
    k,report,_,_,_=run('face_match',move)
    head.data.vertices[miss].co.y+=.001
    artist=head.data.vertices[miss].co.copy()
    bpy.context.view_layer.objects.active=legs
    bpy.ops.object.mode_set(mode='SCULPT')
    applied=studio22.dispatch(dict(action='apply',job=k,confirmed=True))
    assert applied['state']=='applied' and bpy.context.mode=='SCULPT',applied
    assert head.data.vertices[miss].co==artist
    _,actual,_,_,_=run('face_match')
    assert actual==face22.face_match(d)
    bpy.ops.object.mode_set(mode='OBJECT')
    # Reset cache on failed action, visibility or topology/key layout changes.
    head.shape_key_add(name='blink')
    _,actual,_,incoming,_=run('face_match')
    assert incoming>bytes0 and actual==face22.face_match(d)
    bad=jobs22.start('face_match',dict(d,landmarks={'nonexistent':[0,0,0]}))['job']
    jobs22.jobs[bad]['process'].wait(timeout=30)
    assert jobs22.state(bad)=='failed'
    _,actual,_,incoming,_=run('face_match')
    assert incoming>bytes0 and actual==face22.face_match(d)
    # A new layout, even with identical coordinates, invalidates stale work.
    original=head.data
    replacement=original.copy()
    pending,_,_,_,_=run('face_match',move)
    head.data=replacement
    assert jobs22.stale(jobs22.jobs[pending])
    head.data=original
    # A cold snapshot operation loads a clean copy on repeated edits.
    snapshots=[]
    for step in range(2):
        head.location.x+=.05
        bpy.context.view_layer.update()
        key=jobs22.start('improve',dict(d,passes=1))['job']
        task=jobs22.jobs[key]
        assert 'marker' not in task
        proc=task['process']
        proc.wait(timeout=40)
        assert jobs22.state(key)=='ready',task.get('error')
        assert abs(task['result']['before'][head.name]['place'][3]-head.location.x)<.0001
        snapshots.append(proc.pid)
    assert snapshots[0]==snapshots[1]
    # A floating lock, with a wind expression. Apply its tiny patch on an
    # unrelated object between strokes and verify every shape key moves.
    pts=[]
    faces=[]
    for i,a in enumerate(np.linspace(.3,1.4,10)):
        out=np.array([0,-np.sin(a),np.cos(a)])
        for b in np.arange(6)*np.pi/3:
            pts.append((.144+.003*np.sin(b))*out+[.01*np.cos(b),0,0])
        if i:
            for j in range(6):
                x=(i-1)*6+j
                y=(i-1)*6+(j+1)%6
                faces.append((x,y,y+6,x+6))
    me=bpy.data.meshes.new('lock')
    me.from_pydata(pts,[],faces)
    me.update()
    fringe=bpy.data.objects.new('lock',me)
    bpy.context.scene.collection.objects.link(fringe)
    fringe.location=head.location
    fringe.shape_key_add(name='Basis')
    fringe.shape_key_add(name='wind').data[0].co.z+=.01
    bpy.context.view_layer.update()
    hair=dict(d,hair=['lock'],mode='fringe',force=True)
    k,fit,_,_,_=run('hair_fit',hair)
    assert fit['changed']==1,fit
    mask=me.attributes.new('.sculpt_mask','FLOAT','POINT')
    for v in mask.data:
        v.value=1.
    assert studio22.dispatch(dict(action='apply',job=k,confirmed=True))['state']=='stale'
    me.attributes.remove(mask)
    bpy.ops.object.mode_set(mode='SCULPT')
    assert studio22.dispatch(dict(action='apply',job=k,confirmed=True))['state']=='applied'
    assert bpy.context.mode=='SCULPT'
    keys=me.shape_keys.key_blocks
    assert abs((keys['wind'].data[0].co-keys[0].data[0].co).z-.01)<1e-6
    bpy.ops.object.mode_set(mode='OBJECT')
    # Kill the worker, verify restart. Cancel one job, ensure no unfinished writes.
    slot=next(s for s in runner23._slots if s.kind=='portrait')
    slot.proc.kill()
    slot.proc.wait()
    _,actual,pid2,_,_=run('face_match')
    assert pid2!=pid and actual==face22.face_match(d)
    running=jobs22.start('face_match',move)['job']
    jobs22.cancel(running)
    assert jobs22.state(running)=='cancelled'
    _,actual,_,_,_=run('face_match')
    assert actual==face22.face_match(d)
    jobs22.close()
    assert not runner23._slots
    print('PASS persistent geometry worker, sparse deltas, stale guards, recovery')
finally:
    live.close()
