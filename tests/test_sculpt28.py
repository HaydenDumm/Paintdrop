"""End-to-end bridge tests on a synthetic mesh in background Blender."""
import sys
import json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import boot26
import bpy
import numpy as np
from paintdrop import bridge, live, sculpt28, after

bpy.ops.mesh.primitive_uv_sphere_add(segments=48,ring_count=24)
obj=bpy.context.object
m=obj.data
obj.name="Review Head"
obj.shape_key_add(name="Basis")
smile=obj.shape_key_add(name="Smile")
smile.data[40].co.z+=.02
coords=lambda: live.array(m.vertices,'co',3)
key=lambda: live.array(smile.data,'co',3)
v=coords()
k=key()
base=after.revision

def call(action,**kwargs):
    result=bridge._run('paintdrop',dict(action=action,**kwargs))
    if isinstance(result,dict):
        assert result['type']=='image' and len(result['data'])>100
        return json.loads(result['note'])
    return json.loads(result)

def fails(match, fn):
    try:
        fn()
    except ValueError as e:
        assert match in str(e),str(e)
        return
    raise AssertionError('Expected rejection: '+match)

d=dict(size=112,views=['front','side','three_quarter'],protect='front',sample=[['front',.5,.5]])
review=lambda:call('sculpt_review',object=obj.name,design=d)
report=review()
assert report['state']=='awaiting_review' and abs(report['samples'][0][1]+1)<.001
step=dict(op='move',center=[0,-1,0],offset=[0,.015,0],radius=.43,lock='xz')
spec=dict(steps=[step],findings=[dict(region='lips',observed='Protrusion in side view',
            cause='Too much depth',preserve='Front lip shape',check='Profile depth and expression')])
token=report['job']
assert call('status',job=token,detail=True)['bounds']
assert call('sculpt_review',object=obj.name,design=d,since=report['revision'])['unchanged']
cached=review()
assert cached['cached'] and cached['job']!=token
assert not call('sculpt_review',object=obj.name,design=dict(d,wire=True)).get('cached')
preview=lambda:call('sculpt_preview',job=token,design=spec)
fails('observed',lambda:call('sculpt_preview',job=token,design=dict(spec,findings=[dict(region='x')])))
job=preview()['job']
assert call('status',job=job,detail=True)['audit']['blockers']==[]
assert call('proof',job=job)['state']=='ready'
zoom=call('proof',job=job,design=dict(views=['side'],focus=[0,-1,0],crop=[.2,.2,.8,.8]))
assert zoom['views']==['side'] and zoom['job']==job
assert call('proof',job=job)['views']==d['views']
fails('framing',lambda:call('proof',job=job,design={'protect':'none'}))
assert np.array_equal(v,coords()) and after.revision==base
approve=lambda:call('apply',job=job,confirmed=True,design={'verdict':'Side corrected, front preserved'})
fails('verdict',lambda:call('apply',job=job,confirmed=True))
fails('confirmed',lambda:call('apply',job=job))
assert approve()['state']=='applied'
assert after.revision==base+1
assert np.allclose(k-v,key()-coords()) and np.array_equal(v[:,[0,2]],coords()[:,[0,2]])
assert not np.array_equal(v,coords())
assert call('rollback',job=job,confirmed=True)['state']=='reverted'
assert np.array_equal(v,coords()) and np.array_equal(key(),k)
token=review()['job']
job=preview()['job']
smile.data[1].co.z+=.001
assert approve()['state']=='conflict' and np.array_equal(v,coords())
assert call('cancel',job=job)['state']=='cancelled'
token=review()['job']
job=preview()['job']
m.vertices[9].co.z+=.013
assert approve()['state']=='conflict' and m.vertices[9].co.z>v[9,2]
m.vertices[9].co=v[9]
mask=m.attributes.new('.sculpt_mask','FLOAT','POINT')
mask.data.foreach_set('value',np.ones(len(v),'f'))
token=review()['job']
fails('',preview)
m.attributes.remove(mask)
d['never_change']=[obj.name]
token=review()['job']
fails('Protected',preview)
del d['never_change']
token=review()['job']
assert call('sculpt_review',job=token,design={'verdict':'Looks right'})['state']=='reviewed_unchanged'
assert call('sculpt_rules')['protocol']==1
uid=call('sculpt_note',confirmed=True,design=dict(character='Test',region='lips',preference='Keep smile',source='artist'))['note']
assert sculpt28.history(obj,dict(character='Test'))[0]['id']==uid
call('sculpt_note',confirmed=True,design=dict(forget=uid))
live.close()
assert not sculpt28.JOBS
print('PASS Sculpt Review 0.2.8')
