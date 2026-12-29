"""Compare repeated brush jobs. Use a separate Blender process per stage.

blender -b --factory-startup --disable-autoexec -t 2 --python-exit-code 1 -P tests/bench_live.py -- dist/stage/paintdrop PROJECT 011
Use dist/baseline/paintdrop and 010 for the older version.
"""
from pathlib import Path
import json
import sys
import time
import tempfile
import os

import bpy
import numpy as np

stage,project,label = sys.argv[sys.argv.index('--')+1:]
assert bpy.app.background and label in ('010','011')
root = Path(project).resolve()
source = root/'art/elizabeth/0.3.4/work/Elizabeth - Paintdrop 0.1.blend'
out = root/'art/paintdrop-011'/label
out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(Path(stage).resolve().parent))
with tempfile.TemporaryDirectory() as home:
    os.environ['PAINTDROP_HOME'] = home
    from paintdrop import live
    assert Path(live.__file__).resolve().parent == Path(stage).resolve()
    with bpy.data.libraries.load(str(source)) as (src,dst):
        dst.objects = ['Cloth_trousers']
    obj = dst.objects[0]
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.update()
    mesh = obj.data
    base = live.geometry(mesh)['v']
    top = base[np.argmax(base[:,2])]
    bottom = int(np.argmin(base[:,2]))
    radius = float(np.ptp(base[:,2])*.18)
    times = []
    messages = []
    def call(action,**data):
        return live.dispatch(dict(action=action,object=obj.name,**data))
    try:
        for iteration in range(6):
            mesh.vertices.foreach_set('co',base.ravel())
            mesh.update()
            a = call('inspect')
            start = time.perf_counter()
            result = call('polish',center=top.tolist(),radius=radius,strength=.5)
            job = result['job']
            marker = mesh.vertices[bottom]
            marker.co.z -= .0001
            mesh.update()
            expected = marker.co.copy()
            while result['state']=='running' and time.perf_counter()-start<30:
                time.sleep(.02)
                result = call('status',job=job)
            assert result['state']=='ready',result
            result = call('apply',job=job)
            assert result['state']=='applied' and result['vertices']>0 and marker.co==expected,result
            times.append(round(time.perf_counter()-start,4))
            delta = call('inspect',since=a['revision'])
            messages.append(len(json.dumps(delta,separators=(',',':')).encode()))
        metrics = dict(seconds=times,repeat_median=round(float(np.median(times[1:])),4),
                       inspect_bytes=messages,preserved=len(times))
        (out/'live.json').write_text(json.dumps(metrics,indent=2))
        print('Repeated brush',metrics)
    finally:
        live.close()
