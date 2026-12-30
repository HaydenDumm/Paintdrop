"""Semantic skin weights for reconstructed upright figures.

Keep a limb's influence on that limb. Use measured pivot envelopes and a
surface diffusion step at shared joints. Never smooth through empty space,
e.g. from a fingertip into a nearby hip or from a scarf into the shoulder.
"""
import numpy as np

from . import forms, motion


def _labels(obj):
    ids = obj.data.attributes.get('part_id')
    if not ids or ids.domain!='POINT' or ids.data_type!='INT':
        raise ValueError('Inferred binding needs a vertex part_id attribute')
    parts = forms.field(ids.data,'value',1,'i').ravel()
    labels = np.array([g.name.removeprefix('PD region | ').lower() for g in obj.vertex_groups])
    if not len(parts) or parts.min()<0 or parts.max()>=len(labels):
        raise ValueError('Part labels changed. Regenerate the reconstruction or supply joint weights.')
    return labels[parts]


def _transition(lo,hi,x):
    # Linear center avoids a concentrated shear band at the pivot.
    t = np.clip((x-lo)/(hi-lo),0.,1.)
    return .72*t+.28*t*t*(3.-2.*t)


def _diffuse(obj,q,mask,values,iterations):
    """Inverse edge lengths damp the tiny edges left by quad pairing."""
    edges=forms.field(obj.data.edges,'vertices',2,'i')
    use=mask[edges].any(1)
    x,y=edges[use].T
    if not len(x): return values
    length=np.linalg.norm(q[x]-q[y],axis=1)
    floor=max(1.e-10,np.median(length)*.04)
    weights=1./np.maximum(length,floor)
    src,dst=np.r_[x,y],np.r_[y,x]
    weights=np.tile(weights,2)
    norm=np.bincount(dst,weights,minlength=len(q))
    indices=np.flatnonzero((norm>0)&mask)
    for _ in range(iterations):
        average=np.bincount(dst,weights*values[src],minlength=len(q))
        values[indices]+=.80*(average[indices]/norm[indices]-values[indices])
    return values


def _limit(obj,q,values,pivot,mask,gradient=.24):
    """Long moment arms magnify tiny weight jumps during a large rotation.
    Limit change per edge in proportion to chord length over lever radius.
    Preserve uniform interior and avoid bleeding across disconnected shells.
    """
    edge=forms.field(obj.data.edges,'vertices',2,'i')
    i,j=edge[mask[edge].any(1)].T
    if not len(i): return values
    r=np.linalg.norm(q-pivot,axis=1)
    chord=np.linalg.norm(q[i]-q[j],axis=1)
    limit=gradient*chord/np.maximum(1.e-9,.5*(r[i]+r[j]))
    local,indices=np.unique(np.stack((i,j)),return_inverse=True)
    i,j=indices.reshape(2,-1)
    active=mask[local]
    degree=np.bincount(np.r_[i,j],minlength=len(local))
    step=.46*active/np.maximum(1,degree)
    x=values[local]
    y=x.copy()
    for k in range(210):
        diff=y[j]-y[i]
        error=diff-np.clip(diff,-limit,limit)
        if np.max(abs(error))<1.e-5: break
        inc=np.bincount(i,error,minlength=len(x))-np.bincount(j,error,minlength=len(x))
        trial=np.clip(y+step*inc,0.,1.)
        y=trial+(trial-x)*(k/(k+3.))
        x=trial
    values[local]=x
    return values


def _finger_weights(matrix,indices,q,rig,names,side):
    """Nearest phalanx chain within this hand only. Ease out through the palm."""
    if not len(indices): return
    keys=['f'+side+str(i)+'_'+str(j) for i in range(5) for j in range(3)]
    if any(k not in names for k in keys): return
    bones=rig.data.bones
    points=q[indices]
    distances=[]
    starts=[]
    for i,key in enumerate(keys):
        bone=bones[key]
        root=np.array(bone.head_local)
        axis=np.array(bone.vector)
        t=((points-root)@axis)/(axis@axis)
        if not i%3: starts.append(t)
        d=points-root-axis*np.clip(t,0.,1.)[:,None]
        distances.append((d*d).sum(1)+.005*(axis@axis))
    distances=np.stack(distances,axis=1).reshape(-1,5,3)
    nearest=distances.min(2).argmin(1)
    take=np.arange(len(indices)),nearest
    odds=1./np.maximum(1.e-15,distances[take])**1.45
    power=_transition(-.225,.34,np.stack(starts,1)[take])
    palm=names.index('hand'+side)
    mass=power*matrix[indices,palm]
    matrix[indices,palm]-=mass
    cols=np.array([names.index(k) for k in keys]).reshape(5,3)
    matrix[indices[:,None],cols[nearest]]=odds*(mass/odds.sum(1))[:,None]


def _weights(obj,rig,names):
    q,_=motion.local(obj,rig)
    if len(q)>180000: raise ValueError('Use a rigging cage under 180k vertices')
    labels=_labels(obj)
    roots={b.name:np.array(b.head_local) for b in rig.data.bones}
    x,y,z=q.T
    matrix=np.zeros((len(q),len(names)),np.float32)
    def put(key,value):
        matrix[:,names.index(key)]=value
    def mask(*labels_):
        return np.isin(labels,labels_)
    def landmark(key):
        return roots[key][2]

    mid=roots['hips'][0]
    span=landmark('neck')-landmark('hips')
    if span<=1.e-6: raise ValueError('Check automatic pelvis and neck elevations')
    arm=mask('upper_arm','shoulder','forearm','hand','wrist','elbow','finger','arm')
    hand=mask('hand','finger')
    leg=mask('pelvis','glutes','thigh','shin','foot','knee','ankle','toe','leg')
    hair=np.char.startswith(labels,'hair')
    drape=mask('drape','cape','scarf','cloak')
    torso=mask('torso','chest','shoulder','ribs','pelvis','neck','upper_arm')
    # Short stylized characters can have a sleeve or even a palm fused
    # with the trunk in the source. A hard per-label split would tear it.
    edges=forms.field(obj.data.edges,'vertices',2,'i')
    distal=mask('hand','forearm','wrist')
    attached=distal[edges].any(1)&(torso&~arm)[edges].any(1)
    seams=edges[attached]
    warnings=[]
    short=[]
    if len(seams):
        affected=', '.join(np.unique(labels[seams][distal[seams]]))
        warnings.append(f'Arm contact ({affected}) spans {len(seams)} edges into the torso. Check separation before final rigging.')
    free=~(drape|hair)
    trunk=np.ones(len(q))
    for s in 'LR':
        def joint(key): return roots[key+s]
        sign=np.sign(joint('uarm')[0]-mid)
        if sign==0: raise ValueError('Arm pivot lies on the spine')
        xx=(x-mid)*sign
        own=xx>0

        # A continuous arc from the clavicle through the deltoid to the arm.
        shoulder=joint('uarm')
        breadth=abs(shoulder[0]-mid)
        width=np.linalg.norm(shoulder-joint('farm'))
        down=shoulder[2]-z
        t=_transition(.18,1.65,xx/breadth)*_transition(-1.04,-.13,down/breadth)
        # Bound the blend to actual surface contact. With a broad torso
        # and short sleeves, a shoulder-width envelope moves the waist
        # whenever the paw moves. Include a margin below the last seam.
        contact=seams[own[seams].any(1)]
        radius=min(breadth,.90*width)
        if len(contact):
            radius=min(breadth,max(radius,1.3*down[contact].max()))
        fade=_transition(.57,1.62,down/radius)
        weight=t*(1.-fade)+arm*fade
        weight*=own & (torso|arm)
        zone=own&(arm|torso)&(down<1.95*radius)&(down>-1.95*breadth)
        weight=_diffuse(obj,q,zone,weight,50)
        weight=_limit(obj,q,weight,shoulder,zone,.16 if len(contact) else .24)
        if len(contact):
            # Relax the anchored edge of the solve without changing the
            # cleanly separated hand or spreading through free space.
            rim=own&(torso|arm)&(down<2.4*radius)&(down>-1.95*breadth)
            weight=_diffuse(obj,q,rim,weight,4)
        elbow=_transition(-.38,.38,(joint('farm')[2]-z)/width)
        wrist=_transition(-.26,.26,(joint('hand')[2]-z)/width)
        if len(contact):
            wrist*=_transition(.15,.82,weight)
        put('uarm'+s,weight*(1.-elbow))
        put('farm'+s,weight*elbow*(1.-wrist))
        put('hand'+s,weight*elbow*wrist)
        _finger_weights(matrix,np.flatnonzero(own&hand),q,rig,names,s)
        trunk-=weight

        # The two legs share a pelvis. Taper across the center only near
        # the fork; below it, each thigh belongs to exactly one member.
        hip=joint('thigh')
        width=np.linalg.norm(hip-joint('shin'))
        down=(hip[2]-z)/width
        half_span=abs(roots['thighL'][0]-roots['thighR'][0])*.5
        # Short, wide-legged bipeds need broad transitions. Keep a firm
        # support area at the foot even when the pelvis is wider than a leg.
        stride=max(0.,hip[2]-joint('foot')[2])
        compact=max(1.,min(1.6*half_span,1.22*stride)/width)
        t=_transition(-.44,.46,down)
        if compact>1.:
            if compact>1.5:
                short.append(s)
            # Transfer support from hip to thigh before the calf bends.
            # Otherwise the back of a short leg caves in on deep flexion.
            t=_transition(-.225,.51,down/compact)
        separation=_transition(.0,.44*compact,down)
        share=_transition(-.42,.42,xx/(width*compact))
        weight=t*(share*(1.-separation)+own*separation)
        weight*=leg | (torso & ~arm)
        weight=_diffuse(obj,q,leg&(abs(down)<.62*compact),weight,10)
        knee_delta=joint('shin')[2]-z
        near=own&leg&(abs(knee_delta)<.14*width)
        # A broad knee (e.g. a greave) needs a wider transition.
        knee_band=(.32 if compact<=1. else .75)*width*compact
        if near.any() and compact<=1.:
            radius=np.percentile(abs(y[near]-joint('shin')[1]),91)
            knee_band=np.clip(2.05*radius,.32*width,.65*width)
        knee=_transition(-knee_band,knee_band,knee_delta)
        ankle=_transition(-.22,.17,(joint('foot')[2]-z)/width)
        put('thigh'+s,weight*(1.-knee))
        put('shin'+s,weight*knee*(1.-ankle))
        put('foot'+s,weight*knee*ankle)
        trunk-=weight

    # Hair stays with the head. A hanging drape follows the upper body
    # even where its silhouette passes in front of the lower limbs.
    # Disjoint blend intervals leave two slots for a nearby arm. Avoid
    # dropping a competing fifth weight abruptly at the four-bone limit.
    tail=mask('tail','tails')
    if tail.any():
        # A raised tail belongs to its root, even above the crown. Retain
        # smooth weights where it joins a backpack, skirt or pelvis.
        seam=edges[tail[edges[:,0]]!=tail[edges[:,1]]]
        root=np.max(z[seam]) if len(seam) else landmark('hips')
        z=np.where(tail,np.minimum(z,min(root,landmark('chest'))),z)
    levels=[landmark(k) for k in ('hips','spine','chest','neck','head')]
    knots=[.5*(a+b) for a,b in zip(levels,levels[1:])]
    knots.append(levels[-1]+.11*span)
    spine,chest,neck,head=(_transition(lo,hi,z) for lo,hi in zip(knots,knots[1:]))
    trunk=np.maximum(0.,trunk)*free
    put('hips',trunk*(1.-spine))
    put('spine',trunk*spine*(1.-chest))
    put('chest',trunk*spine*chest*(1.-neck)+drape)
    put('neck',trunk*spine*chest*neck*(1.-head))
    put('head',trunk*spine*chest*neck*head+hair)
    if short:
        warnings.append('Short thigh ('+'/'.join(short)+'). Check crouching and knee clearance.')
    if warnings: obj['pd_binding_warning']=' '.join(warnings)
    elif 'pd_binding_warning' in obj: del obj['pd_binding_warning']
    return matrix


def bind(obj,rig,names):
    m=_weights(obj,rig,names)
    # Four influences, exactly normalized even after quantizing for Blender.
    overflow=np.flatnonzero((m>1.e-7).sum(1)>4)
    if len(overflow):
        drop=np.argpartition(-m[overflow],4,axis=1)[:,4:]
        m[overflow[:,None],drop]=0.
    mass=m.sum(1)
    if not np.isfinite(m).all() or mass.min()<.5:
        raise ValueError('Check semantic bone assignments')
    units=np.rint(m*(4096./mass)[:,None]).astype(np.int32)
    units[np.arange(len(m)),m.argmax(1)]+=4096-units.sum(1)
    for name,row in zip(names,units.T):
        ids=np.flatnonzero(row)
        if not len(ids): continue
        group=obj.vertex_groups.new(name=name)
        order=ids[np.argsort(row[ids])]
        for cluster in np.split(order,np.flatnonzero(np.diff(row[order]))+1):
            group.add(cluster.tolist(),int(row[cluster[0]])/4096.,'REPLACE')
