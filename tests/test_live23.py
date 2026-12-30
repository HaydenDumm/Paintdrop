"""Integration tests inside a disposable Blender. Pass the unpacked package's parent after --."""
import os
from pathlib import Path
import sys
import tempfile
import time

import bpy
import numpy as np

assert bpy.app.background
home = tempfile.TemporaryDirectory()
os.environ['PAINTDROP_HOME']=home.name
sys.path.insert(0,str(Path(sys.argv[-1]).resolve()))
from paintdrop import live, live23, runner, bridge

def result(request):
    r = live.dispatch(request)
    start = time.monotonic()
    while r['state']=='running':
        assert time.monotonic()-start < 25
        time.sleep(.01)
        r = live.dispatch(dict(action='status',job=r['job']))
    return r

def batch(*steps,**opts):
    return result(dict(action='live',object=body.name,design=dict(steps=list(steps)),detail=True,**opts))

def apply(r):
    return result(dict(action='apply',job=r['job'],confirmed=True))

def rollback(r):
    return result(dict(action='rollback',job=r['job']))

def points():
    return live.array(body.data.vertices,'co',3)

def test():
    orig=points()
    bottom=int(np.argmin(orig[:,2]))
    top=int(np.argmax(orig[:,2]))
    # Independent facial sculpt must not prevent body work or switch mode.
    bpy.context.view_layer.objects.active=head
    bpy.ops.object.mode_set(mode='SCULPT')
    first=batch({'op':'inspect'},brush,{'op':'validate'},confirmed=True)
    assert first['state']=='applied' and head.mode=='SCULPT' and first['received']<first['sent'],first
    assert points()[top,2]>orig[top,2] and np.array_equal(points()[bottom],orig[bottom])
    assert rollback(first)['state']=='reverted' and np.array_equal(orig,points())
    second=batch(brush)
    assert second['warm'] and second['sent']==0 and second['state']=='ready',second
    body.data.vertices[bottom].co.z-=.04
    body.data.update()
    saved=points()[bottom].copy()
    res=apply(second)
    assert res['state']=='applied' and res['preserved']==1 and np.array_equal(points()[bottom],saved),res
    assert rollback(res)['state']=='reverted' and np.array_equal(points()[bottom],saved)
    print('PASS unrelated sculpt, hot cache, sparse rollback and non-overlap')
    bpy.ops.object.mode_set(mode='OBJECT')
    # Same mesh while still sculpting queues a review; no automatic mode switch.
    bpy.context.view_layer.objects.active=body
    bpy.ops.object.mode_set(mode='SCULPT')
    pending=batch(brush,confirmed=True)
    assert pending['state']=='waiting' and pending['sent']==12 and body.mode=='SCULPT',pending
    bpy.ops.object.mode_set(mode='OBJECT')
    body.data.vertices[top].co.x+=.02
    body.data.update()
    user=points()
    assert apply(pending)['state']=='conflict' and np.array_equal(user,points())
    print('PASS same target, conflict protection')
    mat=bpy.data.materials.new('Bronze')
    mat.use_nodes=True
    body.data.materials.append(mat)
    value=mat.node_tree.nodes.get('Principled BSDF').inputs['Roughness']
    old=value.default_value
    material=dict(op='material',slot=0,roughness=.27)
    shift=dict(op='translate',object=head.name,offset=[0,0,.125])
    where=head.location.copy()
    try:
        result(dict(action='live',object=body.name,design=dict(steps=[brush],never_change=[body.name])))
        raise AssertionError('Protected target allowed')
    except ValueError as exc:
        assert 'Protected' in str(exc)
    preview=batch(brush,shift,material)
    value.default_value=.86
    conflict=apply(preview)
    assert conflict['state']=='conflict' and head.location==where and np.array_equal(user,points()),conflict
    value.default_value=old
    ok=batch(shift,material,brush,confirmed=True)
    assert ok['state']=='applied' and abs(value.default_value-.27)<1e-6 and head.location!=where,ok
    assert rollback(ok)['state']=='reverted' and head.location==where and value.default_value==old
    assert np.array_equal(user,points())
    print('PASS atomic material, object and geometry changes')
    bad=batch(brush)
    mask=body.data.attributes.new('.sculpt_mask','FLOAT','POINT')
    mask.data[top].value=1.
    assert apply(bad)['state']=='conflict'
    keep=points()[top].copy()
    ok=batch(brush,dict(op='polish',center=[0,0,1],radius=.4),confirmed=True)
    assert ok['state']=='applied' and np.array_equal(keep,points()[top]),ok
    assert rollback(ok)['state']=='reverted'
    body.data.attributes.remove(mask)
    body.shape_key_add(name='Basis')
    k=body.shape_key_add(name='Smile')
    k.data[top].co.x+=.006
    preview=batch(brush)
    k.data[top].co.x+=.001
    assert apply(preview)['state']=='conflict'
    delta=k.data[top].co.copy()-body.data.vertices[top].co
    res=batch(brush,confirmed=True)
    assert res['state']=='applied' and (k.data[top].co-body.data.vertices[top].co-delta).length<1e-6,res
    assert rollback(res)['state']=='reverted'
    print('PASS sculpt mask, worker polish, relative expressions')
    linked=body.copy()
    bpy.context.scene.collection.objects.link(linked)
    try:
        batch(brush)
        raise AssertionError('shared write allowed')
    except ValueError as exc:
        assert 'Shared mesh' in str(exc)
    res=result(dict(action='live',object=body.name,design=dict(shared=True,steps=[brush]),confirmed=True))
    assert res['state']=='applied' and body.data==linked.data,res
    linked.data=body.data.copy()
    assert rollback(res)['state']=='conflict'
    pending=batch(brush)
    body.data=body.data.copy()
    assert apply(pending)['state']=='conflict'
    print('PASS linked users, replacement guards')
    bad=live.dispatch(dict(action='live',object=body.name,design=dict(steps=[brush])))
    live.dispatch(dict(action='cancel',job=bad['job']))
    assert batch(brush)['state']=='ready'
    assert runner._process is not None
    live.close()
    assert runner._process is None and not live23._jobs and not live23._cache
    print('PASS cancellation, worker recovery, load cleanup')

bpy.ops.mesh.primitive_uv_sphere_add(segments=72,ring_count=48)
body=bpy.context.object
bpy.ops.mesh.primitive_uv_sphere_add(location=(0,0,2.2))
head=bpy.context.object
brush=dict(op='move',center=[0.,0.,1.],radius=.38,offset=[0,0,.012])
try:
    test()
finally:
    live.close()
    home.cleanup()
