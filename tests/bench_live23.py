"""Time real local bridge requests. Use separate background Blender runs per unpacked version.

blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/bench_live23.py -- dist/stage 023
Pass an optional Aless.blend as last argument to benchmark the shared anatomy in isolation.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import traceback

import bpy
import numpy as np

assert bpy.app.background
stage,label,*model = sys.argv[sys.argv.index('--')+1:]
assert label in ('022','023')
home=tempfile.TemporaryDirectory()
os.environ['PAINTDROP_HOME']=home.name
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(Path(stage).resolve()))
sys.path.insert(0,str(root/'bridge'))
import paintdrop
from paintdrop import bridge,live
import paintdrop_mcp as client

if model:
    with bpy.data.libraries.load(model[0]) as (_,dst):
        dst.objects=['Oath • Base']
    body=dst.objects[0]
    bpy.context.collection.objects.link(body)
    body.parent=None
    body.modifiers.clear()
    body.data=body.data.copy()
    brushes=[dict(center=[-.13,-.045,.415],radius=.118,strength=.5,region='calf.L'),
             dict(center=[.13,-.045,.415],radius=.118,strength=.5,region='calf.R')]
else:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=256,ring_count=148)
    body=bpy.context.object
    brushes=[dict(center=[x,0,0],radius=.27,strength=.5) for x in [-1,1]]
name=body.name
bpy.context.view_layer.objects.active=body
bpy.context.view_layer.update()
io=[]
requests=[]
errors=[]
times=[]
traffic=[]
def ask(req):
    requests.append(req)
    reply=client._call('paintdrop',req)
    assert not reply['isError'],reply
    text=reply['content'][0]['text']
    traffic.append(len(json.dumps(req,separators=(',',':'),ensure_ascii=False))+len(text))
    return json.loads(text)

def run():
    try:
        for _ in range(7):
            start=time.perf_counter()
            io.clear()
            requests.clear()
            traffic.clear()
            if label=='022':
                rev=ask(dict(action='inspect',object=name))['revision']
                for params in brushes:
                    job=ask(dict(action='polish',object=name,wait_ms=15000,**params))
                    assert job['state']=='ready',job
                    done=ask(dict(action='apply',job=job['job']))
                    assert done['state']=='applied' and done['vertices']>0,done
                ask(dict(action='inspect',object=name,since=rev))
            else:
                steps=[dict(op='inspect')]+[dict(op='polish',**params) for params in brushes]+[dict(op='validate')]
                done=ask(dict(action='live',object=name,design=dict(steps=steps),confirmed=True,wait_ms=15000))
                assert done['state']=='applied' and done['objects'][name]['changed']>0,done
            times.append(round(time.perf_counter()-start,4))
    except Exception:
        errors.append(traceback.format_exc())

original=client._ask
def count(*a,**kw):
    io.append(1)
    return original(*a,**kw)
client._ask=count
try:
    bridge.start()
    t=threading.Thread(target=run,daemon=True)
    t.start()
    while t.is_alive():
        time.sleep(paintdrop._pump())
    t.join()
    assert not errors,errors
    p=live.array(body.data.vertices,'co',3)
    metrics=dict(version=label,mesh=name,vertices=len(p),coordinates=hashlib.sha256(p).hexdigest(),
                 seconds=times,warm_median=round(float(np.median(times[1:])),4),
                 mcp_calls=len(requests),bridge_requests=len(io),chars=sum(traffic),est_tokens=round(sum(traffic)/4))
    print('BENCH',json.dumps(metrics))
    (root/'dist'/('live-'+label+'.json')).write_text(json.dumps(metrics))
finally:
    bridge.stop()
    live.close()
    home.cleanup()
