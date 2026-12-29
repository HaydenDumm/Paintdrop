"""Retarget corrective deltas onto nearby garments in the isolated rig copy."""
import numpy as np
from mathutils import Vector
from mathutils.geometry import barycentric_transform
from . import forms, motion
from .portrait import apply_keys, bounded


def transfer(parts,rig,spec):
    body=parts[0]
    objects={p.name:p for p in parts[1:]}
    labels=spec.get('response_parts',spec.get('harmonize',{}).get('parts',[]))
    if not labels:
        return {}
    if not set(labels)<=set(objects)|{body.name}:
        raise ValueError('Include all response_parts in the rigged copy')
    keys=body.data.shape_keys.key_blocks
    controls=[k for k in keys if k.name.startswith(('PD | Fold ','PD | Hip ','PD | Axilla '))]
    v,_=motion.local(body,rig)
    to_rig=np.array((rig.matrix_world.inverted() @ body.matrix_world).to_3x3())
    fields=np.stack([(forms.field(k.data)-forms.field(k.relative_key.data))@to_rig.T for k in controls])
    for key,d in zip(controls,fields):
        v-=key.value*d
    f=forms.faces(body)
    tree=forms.tree(v,f)
    dist=.042/motion.cf._scale(rig)
    report={}
    for name in labels:
        if name==body.name:
            continue
        part=objects[name]
        if motion.cf._rig(part)!=rig:
            raise ValueError('Check outfit armature on '+name)
        if part.data.shape_keys and any(k.name in part.data.shape_keys.key_blocks for k in controls):
            report[name]='already linked'
            continue
        q,inv=motion.local(part,rig)
        ids=[]
        w=[]
        tri=[]
        for i,p in enumerate(q):
            hit,normal,index,gap=tree.find_nearest(p,dist)
            if hit is None:
                continue
            face=f[index]
            if not fields[:,face].any():
                continue
            bary=barycentric_transform(hit,*(Vector(a) for a in v[face]),
                                       Vector((1,0,0)),Vector((0,1,0)),Vector((0,0,1)))
            if not np.isfinite(bary).all():
                continue
            ids.append(i)
            w.append(np.array(bary)*float(forms.ramp(dist,.48*dist,gap)))
            tri.append(face)
        if not ids:
            continue
        changes={}
        base=forms.coords(part)
        for key,values in zip(controls,fields):
            delta=np.zeros_like(q)
            delta[ids]=np.einsum('pij,pi->pj',values[np.array(tri)],np.array(w))@inv.T
            if np.max(abs(delta))>1.e-7:
                changes[key.name]=bounded(base,forms.faces(part),delta)
        if not changes:
            continue
        apply_keys(part,changes,False)
        for k in changes:
            shape=part.data.shape_keys.key_blocks[k]
            curve=shape.driver_add('value')
            driver=curve.driver
            driver.type='AVERAGE'
            var=driver.variables.new()
            var.type='SINGLE_PROP'
            target=var.targets[0]
            # Refer through the owner so Blender can copy the rig again without a Key loopback.
            target.id_type='OBJECT'
            target.id=body
            target.data_path='data.shape_keys.'+keys[k].path_from_id('value')
        report[name]=len(ids)
    return report
