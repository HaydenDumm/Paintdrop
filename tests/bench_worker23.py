"""Compare like-for-like portrait previews, including dispatch and validation.
Run with blender -b --factory-startup -P tests/bench_worker23.py
"""
import json
from pathlib import Path
from statistics import median
import sys
import time
import types

import bpy

assert bpy.app.background
pkg=types.ModuleType('pdbench')
pkg.__path__=[str(Path(__file__).resolve().parents[1]/'paintdrop')]
sys.modules[pkg.__name__]=pkg
from pdbench import bridge, jobs22, studio22, live

bpy.ops.mesh.primitive_uv_sphere_add(radius=.12,segments=160,ring_count=80)
head=bpy.context.object
head.name='Head'
for name in ['Basis','smile','blink']:
    head.shape_key_add(name=name)
bpy.ops.mesh.primitive_uv_sphere_add(radius=1,segments=200,ring_count=150,location=(4,0,0))
bpy.context.view_layer.update()
point=head.data.shape_keys.key_blocks[0].data[24]
original=point.co.copy()
search=jobs22.SEARCH
stats={}


def preview(i):
    point.co.z=original.z+.0001*i
    bpy.context.view_layer.update()
    start=time.monotonic()
    token=studio22.dispatch(dict(action='face_match',design=dict(head='Head',eyes=[],hair=[])))['job']
    job=jobs22.jobs[token]
    proc=job['process']
    size=sum(p.stat().st_size for p in job['folder'].iterdir() if p.name in
             ('snapshot.blend','request.json','input.npz','layout.json'))
    while proc.poll() is None:
        assert time.monotonic()-start<60
        time.sleep(.005)
    out=studio22.dispatch(dict(action='status',job=token,detail=True))
    assert out['state']=='ready',out
    return time.monotonic()-start,size,out['result']


try:
    for name in ('snapshot','stream'):
        # A custom module path uses the unchanged, single-use 0.2.2 transport.
        # Both workers resolve the same bundled implementation.
        jobs22.SEARCH=search+[str(Path(__file__).parent)] if name=='snapshot' else search
        runs=[preview(i) for i in range(3)]
        if name=='snapshot':
            expected=[r[2] for r in runs]
        else:
            assert expected==[r[2] for r in runs]
        stats[name]=dict(cold_s=runs[0][0],repeat_s=median(t for t,_,_ in runs[1:]),
                         total_s=sum(t for t,_,_ in runs),bytes=[s for _,s,_ in runs])
    stats['elapsed_savings_pct']=100*(1-stats['stream']['total_s']/stats['snapshot']['total_s'])
    print('BENCHMARK',json.dumps(stats))
finally:
    jobs22.SEARCH=search
    live.close()
