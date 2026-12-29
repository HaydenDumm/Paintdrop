"""Smooth the forefoot on rigs without toe joints, without editing the Basis."""
import bpy
import numpy as np
from . import forms, clothing as cf
from .portrait import apply_keys

KEY='PD | Forefoot roll'
OWN='_pd_foot_roll'


def meshes(obj,rig,sole):
    result=[]
    for p in bpy.context.scene.objects:
        if p.type!='MESH' or p.get(cf.OWNER):continue
        if p not in (obj,sole) and not p.get(OWN) and not any(
                k in p.name.lower() for k in ('sole','shoe','boot','sandal','heel','foot','feet')):continue
        if not any(m.type=='ARMATURE' and m.object==rig for m in p.modifiers):continue
        result.append(p)
    return result


def source(p,rig):
    m=np.array(rig.matrix_world.inverted()@p.matrix_world)
    keys=p.data.shape_keys
    coords=forms.field(keys.reference_key.data if keys else p.data.vertices)
    return coords@m[:3,:3].T+m[:3,3],np.linalg.inv(m[:3,:3])


def plan(obj,rig,sole,bones,sides,forward,angle):
    edits=[]
    feet=[]
    if angle and sides:
        v,_=source(sole,rig)
        f=1 if forward=='+Y' else -1
        mid=np.mean([bones['foot'+s].head_local.x for s in 'LR'])
        for side in sides:
            b=bones['foot'+side]
            x,y,z=b.head_local
            values=v[((v[:,0]-mid)*(x-mid)>0)&(v[:,2]<z)]
            if len(values)<8:continue
            length=np.percentile((values[:,1]-y)*f,99.5)
            h=z-values[:,2].min()
            if h<=0 or not .55<length/h<5:continue
            pivot=np.array([x,y+f*.63*length,z-.84*h])
            feet.append((pivot,h,length,x-mid))
    for p in meshes(obj,rig,sole):
        keys=p.data.shape_keys
        key=keys and keys.key_blocks.get(KEY)
        if key and not p.get(OWN):raise ValueError('Reserved forefoot control on '+p.name)
        if key and (key.relative_key!=keys.reference_key or key.vertex_group or
                    any(other.relative_key==key for other in keys.key_blocks)):
            raise ValueError('Detach custom keys from the forefoot control first')
        delta=None
        if feet:
            v,inv=source(p,rig)
            total=np.zeros_like(v)
            for anchor,h,length,side in feet:
                d=v-anchor
                # Blend over the ball. A smooth hinge keeps the toe box level.
                w=forms.ramp(-.22,.17,d[:,1]*f/length)*forms.ramp(.94,.62,d[:,2]/h)
                w*=((v[:,0]-mid)*side>0)
                r=np.radians(-angle)*w
                c,s=np.cos(r),np.sin(r)
                total[:,1]+=(c-1)*d[:,1]-s*d[:,2]
                total[:,2]+=s*d[:,1]+(c-1)*d[:,2]
            if np.any(total):delta=total@inv.T
        if delta is None and not key:continue
        if p.library or p.data.library or not cf.single_source(p) or p.mode!='OBJECT' or (keys and not keys.use_relative):
            raise ValueError('Use local single-user shoes with relative keys in Object mode')
        edits.append((p,delta))
    return edits


def update(edits,history):
    for p,delta in edits:
        keys=p.data.shape_keys
        key=keys and keys.key_blocks.get(KEY)
        if not key:
            apply_keys(p,{KEY:delta},True)
            p[OWN]='existing' if keys else 'new'
            history.append((p,None))
            continue
        history.append((p,(forms.field(key.data),key.value)))
        if delta is None:
            key.value=0
        else:
            key.data.foreach_set('co',(forms.field(keys.reference_key.data)+delta).astype('f').ravel())
            key.value=1
        p.data.update()


def clear(p):
    keys=p.data.shape_keys
    if keys and KEY in keys.key_blocks and p.get(OWN):
        p.shape_key_remove(keys.key_blocks[KEY])
        if p[OWN]=='new' and len(keys.key_blocks)==1 and not keys.animation_data:
            p.shape_key_remove(keys.reference_key)
        del p[OWN]


def restore(history):
    for p,state in reversed(history):
        if state is None:
            clear(p)
        else:
            key=p.data.shape_keys.key_blocks[KEY]
            key.data.foreach_set('co',state[0].ravel())
            key.value=state[1]
            p.data.update()
