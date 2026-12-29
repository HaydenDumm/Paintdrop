"""Local corrective fit on selected skinned fabrics. Worker-only, in trained poses."""
import math
import bpy
import numpy as np
from mathutils import Vector, Matrix
from . import forms, motion, clothing as cf
from .portrait import bounded, apply_keys


def sample(obj):
    bpy.context.view_layer.update()
    evaluated=obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    if len(evaluated.data.vertices)!=len(obj.data.vertices):
        raise ValueError('Resolve topology changes on '+obj.name)
    return forms.field(evaluated.data.vertices).astype(float)


def push(inner,outer,mm,limit,body):
    """Work around actual intersections only. Never shrink exposed skin."""
    base=sample(outer)
    posed=sample(inner)
    transform=np.array(outer.matrix_world.inverted()@inner.matrix_world)
    surface=posed@transform[:3,:3].T+transform[:3,3]
    src=forms.faces(inner)
    dst=forms.faces(outer)
    target=forms.tree(surface,src)
    # Closed clothing has an inner wall whose normals point into the body.
    # Orient the correction consistently with the underlying anatomy.
    guide=None
    if inner!=body:
        m=np.array(outer.matrix_world.inverted()@body.matrix_world)
        guide=forms.tree(sample(body)@m[:3,:3].T+m[:3,3],forms.faces(body))
    def hits(v):
        return target.overlap(forms.tree(v,dst))
    clashes=hits(base)
    if not clashes:
        return None
    points=base.copy()
    best=(len(clashes),points.copy())
    for step in range(7):
        if not clashes:
            break
        touched=np.unique(dst[[j for i,j in clashes]])
        # Diffuse one ring around every colliding triangle. No global offset.
        mask=np.zeros(len(base))
        mask[touched]=1.
        neighbors=np.flatnonzero(forms.smooth(mask,dst,2)>.018)
        offsets=np.zeros_like(base)
        for i in neighbors:
            hit,n,_,d=target.find_nearest(points[i],limit*1.7)
            if hit is None:
                continue
            normal=np.array(n)
            if guide:
                _,outward,_,_=guide.find_nearest(points[i])
                if normal@np.array(outward)<0:
                    normal=-normal
            distance=normal@(points[i]-np.array(hit))
            margin=(.68+.24*step)/mm
            if distance<margin:
                offsets[i]=normal*min(margin-distance,limit*.60)
        delta=points-base+np.column_stack([forms.smooth(t,dst,2) for t in offsets.T])*.76+offsets*.58
        delta*=np.minimum(1,limit/np.maximum(1.e-10,np.linalg.norm(delta,axis=1,keepdims=True)))
        points=base+delta
        clashes=hits(points)
        if len(clashes)<best[0]:
            best=(len(clashes),points.copy())
    return best[1]-base


def unpose(obj,delta,sampler=sample):
    """Measure the skinning Jacobian including bone rolls and blended weights."""
    n=len(delta)
    if not obj.data.shape_keys:
        obj.shape_key_add(name='Basis',from_mix=False)
    co=forms.field(obj.data.shape_keys.reference_key.data)
    step=.003/cf._scale(obj)
    original=sampler(obj)
    probe=obj.shape_key_add(name='PD | Probe',from_mix=False)
    try:
        probe.value=1.
        matrix=np.empty((n,3,3))
        for axis in range(3):
            p=co.copy()
            p[:,axis]+=step
            probe.data.foreach_set('co',p.ravel())
            obj.data.update()
            matrix[:,:,axis]=(sampler(obj)-original)/step
        active=np.any(delta!=0.,axis=1)
        result=np.zeros_like(delta)
        result[active]=np.einsum('nij,nj->ni',np.linalg.pinv(matrix[active],rcond=.15),delta[active])
        return result
    finally:
        obj.shape_key_remove(probe)


def correct(parts,rig,spec,layers,pose_set):
    """Accept only measured reductions in posed triangle contacts."""
    if not bpy.app.background:
        raise ValueError('Cloth correction requires the rig worker')
    objects={p.name:p for p in parts}
    pairs=spec.get('clearance_pairs',[])
    if len(pairs)>12:
        raise ValueError('Select at most twelve inner/outer pairs')
    body=parts[0]
    if not pairs:
        return {}
    for a,b in pairs:
        if a==b or b==body.name or cf._rig(objects[b])!=rig:
            raise ValueError('Use inside then outside mesh on the same rig')
    saved={b.name:b.matrix_basis.copy() for b in rig.pose.bones}
    report={}
    start=rig.data.pose_position
    try:
        rig.data.pose_position='REST'
        bpy.context.view_layer.update()
        for i,(a,b) in enumerate(pairs):
            src,dst=objects[a],objects[b]
            before=layers.contacts([[a,b]])[0]['crossings']
            if not before:
                continue
            mm=1000*cf._scale(dst)
            delta=push(src,dst,mm,3/mm,body)
            if delta is None or np.max(abs(delta))<1.e-7:
                continue
            name=f'PD | Rest clearance {i}'
            if dst.data.shape_keys and name in dst.data.shape_keys.key_blocks:
                continue
            apply_keys(dst,{name:bounded(forms.coords(dst),forms.faces(dst),delta)},True)
            bpy.context.view_layer.update()
            after=layers.contacts([[a,b]])[0]['crossings']
            if after>=before:
                dst.shape_key_remove(dst.data.shape_keys.key_blocks[name])
                after=before
            report['rest '+a+'/'+b]=[before,after]
        rig.data.pose_position='POSE'
        poses=['arms','crouch']
        if spec.get('extended'):
            poses+=['overhead','deep']
        for pose,commands,missing in pose_set(rig,dict(spec,poses=poses)):
            if missing:
                continue
            for b,r in commands:
                b.matrix_basis=r
            bpy.context.view_layer.update()
            keys=body.data.shape_keys.key_blocks
            prefix='PD | '+('Axilla ' if pose in ('arms','overhead') else 'Hip ')
            high=pose in ('overhead','deep')
            for i,(a,b) in enumerate(pairs*(4 if high else 3)):
                src,dst=objects[a],objects[b]
                mm=1000*cf._scale(dst)
                limit=(5.25 if high else 4.5)/mm
                before=layers.contacts([[a,b]])[0]['crossings']
                if not before:
                    continue
                offset=push(src,dst,mm,limit,body)
                if offset is None or np.max(abs(offset))<1.e-7:
                    continue
                delta=unpose(dst,offset)
                if high:
                    # Spread the high-angle lift over nearby cloth to avoid a pointed peak.
                    smoothed=np.column_stack([forms.smooth(t,forms.faces(dst),3) for t in delta.T])
                    delta=.76*delta+.50*smoothed
                delta*=np.minimum(1,limit/np.maximum(1.e-10,np.linalg.norm(delta,axis=1,keepdims=True)))
                v=forms.coords(dst)
                coords,_=motion.local(dst,rig)
                bones=motion.mapped(rig,spec)
                center=bones['hips'].head_local.x
                left=bones['thighL'].head_local.x-center
                mask=forms.ramp(-.5,.5,(coords[:,0]-center)/left)
                changes={}
                targets={}
                for s,w in [('L',mask),('R',1-mask)]:
                    driver=keys.get(prefix+s)
                    if not driver or driver.value<.3:
                        continue
                    name=f'PD | Clearance {i} {pose} {s}'
                    if name in dst.data.shape_keys.key_blocks:
                        continue
                    changes[name]=bounded(v,forms.faces(dst),delta*w[:,None])
                    targets[name]=driver
                if not changes:
                    continue
                apply_keys(dst,changes,False)
                for name,source in targets.items():
                    key=dst.data.shape_keys.key_blocks[name]
                    if pose in ('overhead','deep'):
                        if pose=='overhead':
                            joint=bones['uarm'+name[-1]]
                            axis=(0,-np.sign(joint.head_local.x-center),0)
                            motion.drive(key,rig,joint.name,100,axis,85)
                        else:
                            joint=bones['thigh'+name[-1]]
                            axis=(1 if spec.get('forward','+Y')=='+Y' else -1,0,0)
                            motion.drive(key,rig,joint.name,60,axis,43)
                        continue
                    d=key.driver_add('value').driver
                    d.type='SCRIPTED'
                    var=d.variables.new()
                    var.name='t'
                    var.type='SINGLE_PROP'
                    t=var.targets[0]
                    t.id_type='OBJECT'
                    t.id=body
                    t.data_path='data.shape_keys.'+source.path_from_id('value')
                    d.expression=f'min(1,t/{source.value:.6f})'
                bpy.context.view_layer.update()
                after=layers.contacts([[a,b]])[0]['crossings']
                if after>=before:
                    for name in changes:
                        k=dst.data.shape_keys.key_blocks[name]
                        k.driver_remove('value')
                        dst.shape_key_remove(k)
                    after=before
                key=pose+' '+a+'/'+b
                report[key]=[report.get(key,[before])[0],after]
            for b,r in commands:
                b.matrix_basis=saved[b.name]
    finally:
        rig.data.pose_position=start
        for b in rig.pose.bones:
            b.matrix_basis=saved[b.name]
        bpy.context.view_layer.update()
    return report
