"""A local nonhuman contour study. No packaged art and no artist scene writes.

blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/bench_branch28.py -- reference.png out
"""
from pathlib import Path
import sys
import json
import base64
import math
sys.path.insert(0,str(Path(__file__).parent))
import boot26
import bpy
import numpy as np
from paintdrop import live,sculpt28
source,folder=map(Path,sys.argv[sys.argv.index('--')+1:][:2])
folder.mkdir(exist_ok=True,parents=True)
boot26.empty()
# This fragment deliberately starts too straight with few ridges.
# Top and bottom rings represent sleeve and wrist attachments.
verts=[]
faces=[]
N=36
H=81
for i in range(H):
    t=i/(H-1)
    z=.2-.4*t
    cx=.18*t-.09
    radius=.021-.007*t+.003*np.cos(3*math.pi*t)
    for j in range(N):
        a=2*math.pi*j/N
        r=radius*(1+.075*math.sin(5*a+12*t)+.035*math.sin(8*a-3*t))
        verts.append([cx+r*math.cos(a),r*math.sin(a),z])
        if i:
            u=(i-1)*N+j
            v=(i-1)*N+(j+1)%N
            faces.append([u,u+N,v+N,v])
faces.extend([list(range(N)),list(reversed(range((H-1)*N,H*N)))])
m=bpy.data.meshes.new('Branch draft')
m.from_pydata(verts,[],faces)
m.polygons.foreach_set('use_smooth',np.ones(len(faces),bool))
m.update()
o=bpy.data.objects.new('Leshra arm study',m)
bpy.context.scene.collection.objects.link(o)
g=o.vertex_groups.new(name='Terminals')
g.add(list(range(N))+list(range((H-1)*N,H*N)),1.,'REPLACE')
bpy.context.view_layer.update()
design=dict(character='Leshra',forward='-Y',views=['front','side','three_quarter'],size=240,
            material=False,protect='side',locked_groups=['Terminals'],max_mm=22,
            references=dict(front=dict(path=str(source.resolve()),crop=[.205,.29,.279,.527])))
def send(file,**kwargs):
    response=live.dispatch(kwargs)
    (folder/(file+'.png')).write_bytes(base64.b64decode(response['data']))
    info=json.loads(response['note'])
    (folder/(file+'.json')).write_text(json.dumps(info,indent=2))
    return info
first=send('Branch_draft',action='sculpt_review',object=o.name,design=design)
assert 'branch' in first['inspect'].lower()
# Bend in at elbow and out at the ridged lower branch. Side shape stays fixed.
steps=[]
for t,shift,radius in [(.40,-.012,.112),(.675,.013,.092)]:
    u=.5+(.18*t-.09)/.44
    v=.5+(.4*t-.2)/.44
    steps.append(dict(op='contour',tile='front',at=[[u,v]],targets=[[u+shift/.44,v]],radius=radius,lock='yz'))
steps.append(dict(op='profile',axis='z',center=[.024,-.017,-.034],origin=[.024,0,-.034],radius=.095,
            profile=[[-1,1],[0,1.22],[1,1]],lock='yz'))
findings=[dict(region='branch transition',observed='Straight taper obscures the fork-like elbow',
               cause='Uniform centerline',preserve='Wrist, shoulder, side and back depth',check='Front angles and bark flow')]
proof=send('Branch_preview',action='sculpt_preview',job=first['job'],design=dict(steps=steps,findings=findings))
assert proof['state']=='ready',proof
j=sculpt28.JOBS[proof['job']]['targets'][0]
assert np.array_equal(j['points'][:,1:],j['geo']['v'][j['ids'],1:])
assert j['ids'].min()>=N and j['ids'].max()<(H-1)*N
assert np.array_equal(live.array(m.vertices,'co',3),np.array(verts,dtype='f'))
print('PASS branch contour and radius profile',proof['changed'],proof['movement_mm'],proof['warnings'])
