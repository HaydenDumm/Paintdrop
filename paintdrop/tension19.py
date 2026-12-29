"""Learn small corrective shapes from extreme edge strain in posed cages."""
import numpy as np
from . import forms, clearance
from .portrait import bounded


def response(key,rig,commands):
    # Match all driving rotations. Avoid triggering a running corrective when
    # only one thigh bends. Simple driver expressions work without autoexec.
    driver=key.driver_add('value').driver
    driver.type='SCRIPTED'
    terms=[]
    for bone,matrix in commands:
        q=matrix.to_quaternion()
        axis=np.array([q.x,q.y,q.z])
        i=int(np.argmax(abs(axis)))
        if abs(axis[i])<.03:continue
        var=driver.variables.new()
        var.type='TRANSFORMS'
        var.name='b'+str(len(terms))
        target=var.targets[0]
        target.id=rig
        target.bone_target=bone.name
        target.transform_type='ROT_'+'XYZ'[i]
        target.rotation_mode='QUATERNION'
        target.transform_space='LOCAL_SPACE'
        terms.append(f'{var.name}/{axis[i]:.7f}')
    if not terms:raise ValueError('Missing pose rotation')
    driver.expression='max(0,min(1,2*min(1,'+','.join(terms)+')-1))'


def correct(obj,rig,commands,label,edges,lengths,rest):
    def score(r):
        # Guard both kinds of failure, with most weight on the extremes.
        return int(((r<.5)|(r>2)).sum()), float(np.square(np.maximum(abs(np.log(r))-.42,0.)).sum())
    before=score(lengths()/rest)
    if not before[0] or not commands:return None
    posed=clearance.sample(obj)
    a,b=edges.T
    p=posed.copy()
    cap=.003/forms.cf._scale(obj)
    for _ in range(8):
        edge=p[b]-p[a]
        dist=np.maximum(np.linalg.norm(edge,axis=1),1.e-9)
        strain=dist/rest
        correction=edge*((1-np.clip(strain,.68,1.48)/strain)*.42)[:,None]
        active=abs(np.log(strain))>.38
        counts=np.bincount(edges[active].ravel(),minlength=len(p))
        change=np.zeros_like(p)
        np.add.at(change,a,correction)
        np.add.at(change,b,-correction)
        p+=change/np.maximum(counts,2)[:,None]
        p=posed+(p-posed)*np.minimum(1,cap/np.maximum(np.linalg.norm(p-posed,axis=1),1e-10))[:,None]
    f=forms.faces(obj)
    delta=clearance.unpose(obj,bounded(posed,f,p-posed))
    delta*=np.minimum(1,cap/np.maximum(np.linalg.norm(delta,axis=1),1e-10))[:,None]
    delta=bounded(forms.coords(obj),f,delta)
    layer=forms.key(obj,delta,'Strain '+label)
    key=obj.data.shape_keys.key_blocks[layer]
    try:
        response(key,rig,commands)
        obj.data.shape_keys.update_tag()
        after=score(lengths()/rest)
        if after[0]<before[0] and after[1]<before[1]:
            return dict(key=layer,extremes=[before[0],after[0]])
    except Exception:
        key.driver_remove('value')
        obj.shape_key_remove(key)
        raise
    key.driver_remove('value')
    obj.shape_key_remove(key)
    return None
