"""Learn small corrective shapes from extreme edge strain in posed cages."""
import json
import numpy as np
from . import forms, clearance
from .portrait import bounded


def response(key,rig,commands):
    # Match all driving rotations. Avoid triggering a running corrective when
    # only one thigh bends. Simple driver expressions work without autoexec.
    driver=key.driver_add('value').driver
    driver.type='SCRIPTED'
    terms=[]
    target_axes={}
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
        target_axes[bone.name+':'+str(i)]=float(axis[i])
        terms.append(f'{var.name}/{axis[i]:.7f}')
    if not terms:raise ValueError('Missing pose rotation')
    keys=key.id_data
    samples=json.loads(keys.get('pd_strain_samples','{}'))
    samples={n:activations for n,activations in samples.items() if keys.key_blocks.get(n) and n!=key.name}
    # A corrective for a more extreme joint angle must not turn on while the
    # rig is still passing through an already measured pose.
    start=.5
    for axes in samples.values():
        ratio=min(axes.get(channel,0.)/v for channel,v in target_axes.items())
        if start<ratio<.999:start=ratio
    driver.expression=f"max(0,min(1,(min(1,{','.join(terms)})-{start:.7f})/{1.-start:.7f}))"
    samples[key.name]=target_axes
    return json.dumps(samples)


def _jacobian(obj,cap):
    """Sample local skinning maps, including any armature roll and scale."""
    if not obj.data.shape_keys:
        obj.shape_key_add(name='Basis',from_mix=False)
    co=forms.field(obj.data.shape_keys.reference_key.data)
    original=clearance.sample(obj)
    probe=obj.shape_key_add(name='PD | Strain probe',from_mix=False)
    try:
        probe.value=1.
        matrix=np.empty((len(co),3,3))
        for axis in range(3):
            p=co.copy()
            p[:,axis]+=cap*.5
            probe.data.foreach_set('co',p.ravel())
            obj.data.update()
            matrix[:,:,axis]=(clearance.sample(obj)-original)/(cap*.5)
        return matrix
    finally:
        obj.shape_key_remove(probe)


def _contacts(x,f):
    """Intersecting triangle pairs, excluding topological neighbours."""
    tree=forms.tree(x,f)
    return {(i,j) for i,j in tree.overlap(tree) if i<j and set(f[i]).isdisjoint(f[j])}


def _unsafe(posed,result,f,base):
    """Check the actual Blender-evaluated pose, including other modifiers."""
    def normals(q):
        a,b,c=q[f].transpose(1,0,2)
        return np.cross(b-a,c-a)
    initial=normals(posed)
    bad=np.flatnonzero((normals(result)*initial).sum(1)<.12*(initial*initial).sum(1))
    extra=_contacts(result,f)-base
    if extra:bad=np.r_[bad,np.asarray(list(extra)).ravel()]
    return np.unique(f[bad])


def _project(obj,rest,edges,posed,cap):
    """Alternating projection onto edge intervals and signed areas."""
    v=forms.coords(obj)
    f=forms.faces(obj)
    r=np.linalg.norm(posed[edges[:,1]]-posed[edges[:,0]],axis=1)/rest
    # Restrict work to strained joints plus three rings of support.
    # The stationary boundary is kept in the solve as an anchor.
    active=np.zeros(len(v),bool)
    active[edges[(r<.68)|(r>1.48)].ravel()]=True
    for _ in range(3):
        active[edges[active[edges].any(axis=1)].ravel()]=True
    keep=active[edges].any(axis=1)
    rest=rest[keep]
    f=f[active[f].any(axis=1)]
    edges=edges[keep]
    idx=np.unique(np.r_[f.ravel(),edges.ravel()])
    move=active[idx]
    faces=np.searchsorted(idx,f)
    a,b=np.searchsorted(idx,edges).T
    A,B,C=faces.T
    J=_jacobian(obj,cap)[idx]
    inverse=np.linalg.pinv(J,rcond=.15)
    def transform(m,d):return np.einsum('nij,nj->ni',m,d)
    def normal(x):
        return np.cross(x[B]-x[A],x[C]-x[A])
    def reference(x):
        norm=normal(x)
        return norm/np.maximum((norm*norm).sum(1),1e-27)[:,None]
    p=posed[idx]
    x=v[idx]
    np0=reference(p)
    nx0=reference(x)
    d=np.zeros_like(p)

    def restore_area(x,u):
        # Gradient of signed triangle area relative to its original normal.
        # Enforce a margin against collapse rather than shrinking every edge
        # correction when a single very thin triangle is near inversion.
        ratio=(normal(x)*u).sum(1)
        mask=(ratio<.34)&np.any(u!=0,axis=1)
        if not mask.any():return None
        i,j,k=A[mask],B[mask],C[mask]
        g1=np.cross(x[k]-x[i],u[mask])
        g2=np.cross(u[mask],x[j]-x[i])
        g0=-g1-g2
        denom=((g0*g0+g1*g1+g2*g2).sum(1))
        scale=((.34-ratio[mask])/np.maximum(denom,1e-15))[:,None]
        result=np.zeros_like(x)
        for indices,g in zip((i,j,k),(g0,g1,g2)):
            np.add.at(result,indices,g*scale)
        return result/np.maximum(1,np.bincount(faces[mask].ravel(),minlength=len(d)))[:,None]

    def constrain():
        d[~move]=0
        d[:]*=np.minimum(1,cap/np.maximum(np.linalg.norm(d,axis=1),1e-10))[:,None]

    for _ in range(80):
        y=p+transform(J,d)
        edge=y[b]-y[a]
        strain=np.maximum(np.linalg.norm(edge,axis=1),1.e-10)/rest
        high=(strain<.68)|(strain>1.48)
        if not high.any():break
        offset=edge[high]*(1-np.clip(strain[high],.68,1.48)/strain[high])[:,None]
        counts=np.bincount(np.r_[a[high],b[high]],minlength=len(d))
        change=np.zeros_like(d)
        np.add.at(change,a[high],offset)
        np.add.at(change,b[high],-offset)
        d+=transform(inverse,change/np.maximum(counts,1.35)[:,None])*.56
        for _ in range(2):
            posed_fix=restore_area(p+transform(J,d),np0)
            if posed_fix is not None:d+=transform(inverse,posed_fix)
            rest_fix=restore_area(x+d,nx0)
            if rest_fix is not None:d+=rest_fix
        constrain()

    # A new contact can occur without a triangle inversion. Find a separating
    # axis in the original pose, then project the two triangles apart along it.
    base=_contacts(posed,f)
    for _ in range(5):
        current=posed.copy()
        current[idx]+=transform(J,d)
        extra=_contacts(current,f)-base
        if not extra:break
        if len(extra)>64:
            # Bound cost for deeply overlapping surfaces.
            ids=np.unique(f[np.asarray(list(extra)).ravel()])
            d[np.isin(idx,ids)]*=.5
            continue
        add=np.zeros_like(posed)
        count=np.zeros(len(posed))
        for i,j in sorted(extra):
            A1,A2=f[i],f[j]
            V,W=posed[A1],posed[A2]
            l,r=np.roll(V,1,axis=0)-V,np.roll(W,1,axis=0)-W
            axes=np.vstack((np.cross(l[0],l[1]),np.cross(r[0],r[1]),
                            np.cross(l[:,None],r[None,:]).reshape(-1,3)))
            axes/=np.maximum(1e-12,np.linalg.norm(axes,axis=1)[:,None])
            axes=np.vstack((axes,-axes))
            gaps=(V@axes.T).min(0)-(W@axes.T).max(0)
            axis=axes[gaps.argmax()]
            if gaps.max()<=0:
                ids=np.r_[A1,A2]
                add[ids]+=.5*(posed[ids]-current[ids])
                count[ids]+=1
                continue
            bias=gaps.max()*.12
            a1,a2=current[A1]@axis,current[A2]@axis
            half=(a1.min()+a2.max())/2
            c1=np.maximum(0,half+bias-a1)
            c2=np.maximum(0,a2-half+bias)
            add[A1]+=axis*c1[:,None]
            add[A2]-=axis*c2[:,None]
            count[A1]+=c1>0
            count[A2]+=c2>0
        d+=transform(inverse,add[idx]/np.maximum(count[idx],1)[:,None])
        constrain()
    # Check the final shape in both rest and pose space.
    d=bounded(x,faces,d)
    d=transform(inverse,bounded(p,faces,transform(J,d)))
    d=bounded(x,faces,d)
    constrain()
    out=np.zeros_like(v)
    out[idx]=d
    return out


def correct(obj,rig,commands,label,edges,lengths,rest):
    def score(r):
        # Guard both kinds of failure, with most weight on the extremes.
        return int(((r<.5)|(r>2)).sum()), float(np.square(np.maximum(abs(np.log(r))-.42,0.)).sum())
    before=score(lengths()/rest)
    if not before[0] or not commands:return None
    posed=clearance.sample(obj)
    mixed_pose=posed
    cap=.006/forms.cf._scale(obj)
    keys=obj.data.shape_keys
    known=json.loads(keys.get('pd_strain_samples','{}')) if keys else {}
    earlier=[k for k in keys.key_blocks
             if k.name in known and k.name.startswith('PD | Strain ') and k.value>0 and not k.mute] if keys else []
    prior=np.zeros_like(posed)
    if earlier:
        # Solve the target once from the clean pose, then subtract the
        # contributions of weaker active samples before adding the new key.
        mixed=forms.coords(obj)
        try:
            for k in earlier:k.mute=True
            keys.update_tag()
            posed=clearance.sample(obj)
            rest_shape=forms.coords(obj)
            prior=mixed-rest_shape
            delta=_project(obj,rest,edges,posed,cap)-prior
            delta*=np.minimum(1,cap/np.maximum(np.linalg.norm(delta,axis=1),1e-10))[:,None]
        finally:
            for k in earlier:k.mute=False
            keys.update_tag()
            clearance.sample(obj)
    else:
        rest_shape=forms.coords(obj)
        delta=_project(obj,rest,edges,posed,cap)
    layer=forms.key(obj,delta,'Strain '+label)
    key=obj.data.shape_keys.key_blocks[layer]
    try:
        samples=response(key,rig,commands)
        obj.data.shape_keys.update_tag()
        f=forms.faces(obj)
        base=_contacts(posed,f)
        basis=forms.field(key.relative_key.data)
        # An earlier driver may itself fold the mesh when extrapolated. Judge
        # such an unsafe stack against its uncorrected pose, while retaining
        # the measured before/after scores for both in the report.
        limit=before
        if earlier and len(_unsafe(posed,mixed_pose,f,base)):
            a,b=edges.T
            limit=score(np.maximum(np.linalg.norm(posed[b]-posed[a],axis=1),1e-8)/rest)
        for _ in range(6):
            after=score(lengths()/rest)
            if after[0]>=limit[0] or after[1]>=limit[1]:break
            bad=_unsafe(posed,clearance.sample(obj),f,base)
            if not len(bad):
                key.id_data['pd_strain_samples']=samples
                return dict(key=layer,extremes=[before[0],after[0]],comparison=limit[0],
                            strain_energy=[round(before[1],5),round(after[1],5)])
            # Back off only where the final evaluated mesh actually touches
            # or flips. Keep the key stack within the original movement cap.
            delta[bad]=.4*(delta[bad]+prior[bad])-prior[bad]
            delta=bounded(rest_shape,f,prior+delta)-prior
            delta*=np.minimum(1,cap/np.maximum(np.linalg.norm(delta,axis=1),1e-10))[:,None]
            key.data.foreach_set('co',(basis+delta).astype('f').ravel())
            obj.data.update()
    except Exception:
        key.driver_remove('value')
        obj.shape_key_remove(key)
        raise
    key.driver_remove('value')
    obj.shape_key_remove(key)
    return None
