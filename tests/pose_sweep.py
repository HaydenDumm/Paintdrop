"""Run in a fresh Blender background process on a saved comparison model."""
import bpy
import json
import math
import sys
import types
from pathlib import Path
import numpy as np
from mathutils import Matrix

base=Path(__file__).resolve().parents[1]
module=types.ModuleType('pd_sweep')
module.__path__=[str(base/'paintdrop')]
sys.modules[module.__name__]=module
from pd_sweep import forms,layers,motion

if not bpy.app.background:
    raise ValueError('Run against a test copy in the background')
folder=Path(bpy.data.filepath).parent
cfg=json.loads((folder/'settings.json').read_text())
body=bpy.data.objects[cfg['object']]
spec=cfg['design']
rig,bones=motion.rig_data(body,spec)
v,_=motion.local(body,rig)
edges=forms.field(body.data.edges,'vertices',2,'i')
a,b=edges.T
regions={}
for k in ('uarm','thigh'):
    area=np.maximum(*[motion.region(body,bones,v,k,s)[-1] for s in 'LR'])
    regions[k]=np.minimum(area[a],area[b])>.21

def sample():
    bpy.context.view_layer.update()
    graph=bpy.context.evaluated_depsgraph_get()
    pos=forms.field(body.evaluated_get(graph).data.vertices)
    assert np.isfinite(pos).all()
    return np.linalg.norm(pos[a]-pos[b],axis=1)

rest=sample()
saved={p.name:p.matrix_basis.copy() for p in rig.pose.bones}
def angle(k,value,axis):
    bone=bones[k]
    rotation=bone.matrix_local.to_3x3().normalized()
    rot=rotation.transposed() @ Matrix.Rotation(math.radians(value),3,axis) @ rotation
    rig.pose.bones[bone.name].matrix_basis=saved[bone.name] @ rot.to_4x4()

rows=[]
matched=[(0,0),(20,0),(40,0),(60,0),(75,0),(85,0),(95,0),(0,15),(0,25),(0,35),(0,43),(0,55),(56,31)]
alternate=[(70,0,0,0),(0,0,70,0),(10,40,0,-15),(0,-15,10,40),(75,0,12,33),(12,33,75,0)]
for left_arm,left_hip,right_arm,right_hip in [(a,b,a,b) for a,b in matched]+alternate:
    for s in 'LR':
        arms,hips=(left_arm,left_hip) if s=='L' else (right_arm,right_hip)
        sign=1 if bones['uarm'+s].head_local.x<0 else -1
        factor=1 if spec.get('forward','+Y')=='+Y' else -1
        angle('uarm'+s,sign*arms,'Y')
        angle('thigh'+s,hips*factor,'X')
        angle('shin'+s,-hips*67/43*factor,'X')
    error=np.abs(np.log((sample()+1.e-7)/(rest+1.e-7)))
    hits=layers.contacts(spec['checks'])
    counts={'/'.join(c['pair']):c['crossings'] for c in hits if c['crossings']}
    row=dict(arms=left_arm,hips=left_hip,right_arm=right_arm,right_hip=right_hip,
             crossings=sum(counts.values()),pairs=counts)
    for region,mask in regions.items():
        row[region]=dict(edges=int(mask.sum()),severe=int((error[mask]>.4).sum()),p99=round(float(np.percentile(error[mask],99)),4))
    rows.append(row)
    print('MEASURE',left_arm,left_hip,right_arm,right_hip,row['crossings'],row['uarm']['severe'],row['thigh']['severe'])
for p in rig.pose.bones:
    p.matrix_basis=saved[p.name]
bpy.context.view_layer.update()
print('SUMMARY',sum(i['crossings'] for i in rows),sum(i['uarm']['severe'] for i in rows),sum(i['thigh']['severe'] for i in rows))
(folder/'sweep.json').write_text(json.dumps(rows,indent=2))
