"""Anchor-based armatures, weighted secondary chains, and damped motion in worker copies."""
from contextlib import contextmanager
import math
import re
import bpy
import numpy as np
from mathutils import Vector
from . import forms, clothing as cf
from .motion import local, mapped
from .tailor import number


@contextmanager
def editing(rig):
    if not bpy.app.background:
        raise ValueError('Create bones in the isolated rig_copy process')
    bpy.ops.object.select_all(action='DESELECT')
    rig.hide_set(False)
    rig.select_set(True)
    bpy.context.view_layer.objects.active=rig
    bpy.ops.object.mode_set(mode='EDIT')
    try:
        yield rig.data.edit_bones
    finally:
        bpy.ops.object.mode_set(mode='OBJECT')
        rig.select_set(False)


def point(v):
    a=np.asarray(v,float)
    if a.shape!=(3,) or not np.isfinite(a).all():
        raise ValueError('Provide finite rig-local joint locations')
    return a


def bone(edit,name,parent,a,b):
    if name in edit or len(name.encode())>60 or not name or np.linalg.norm(b-a)<1.e-6:
        raise ValueError('Check bone length and unique name for '+name)
    entry=edit.new(name)
    entry.head=a
    entry.tail=b
    if parent:
        entry.parent=edit[parent]
    return entry


def chain(edit,name,parent,pts):
    if not 2<=len(pts)<=33:
        raise ValueError('Use 2–33 control points for each chain')
    names=[]
    for i,(a,b) in enumerate(zip(pts,pts[1:])):
        label=f'{name}_{i}'
        item=bone(edit,label,parent,point(a),point(b))
        item.use_connect=bool(i)
        names.append(label)
        parent=label
    return names


def assign(obj,key,values):
    ids=np.flatnonzero(values>0)
    group=obj.vertex_groups.get(key) or obj.vertex_groups.new(name=key)
    quantized=np.rint(1000*values[ids]).astype('i')
    for weight in np.unique(quantized):
        if weight>0:
            group.add(ids[quantized==weight].tolist(),weight/1000,'REPLACE')


def weights_from_segments(obj,rig,names,vertices):
    # Four nearest bone segments, with distances in rig space. Smooth over
    # connected vertices so a garment seam cannot diffuse across empty space.
    pts,_=local(obj,rig)
    if len(pts)>180000:
        raise ValueError('Use a rigging cage under 180k vertices')
    ids=np.flatnonzero(vertices)
    if not len(ids):
        raise ValueError('Empty chain mask on '+obj.name)
    scores=[]
    for name in names:
        b=rig.data.bones[name]
        a,d=np.array(b.head_local),np.array(b.vector)
        rel=pts[ids]-a
        axis=np.clip((rel@d)/(d@d),0,1)
        sq=np.sum((rel-axis[:,None]*d)**2,axis=1)
        scores.append((sq+.007*(d@d))**-2)
    matrix=np.stack(scores,1)
    matrix/=matrix.sum(1,keepdims=True)
    f=forms.faces(obj)
    if len(names)>1:
        for i in range(len(names)):
            weight=np.zeros(len(pts))
            weight[ids]=matrix[:,i]
            matrix[:,i]=forms.smooth(weight,f,2)[ids]
    if len(names)>4:
        threshold=np.argpartition(-matrix,4,axis=1)[:,4:]
        np.put_along_axis(matrix,threshold,0,axis=1)
    return matrix/np.maximum(1e-14,matrix.sum(1,keepdims=True))


def build(parts,spec):
    """A measured Z-up rest skeleton. Mirror missing right landmarks across the pelvis."""
    obj=parts[0]
    marks={k:point(v) for k,v in spec['joints'].items()}
    if 'hips' not in marks:
        raise ValueError('Set hips and other landmarks in body local coordinates')
    def mirror(p):
        return np.array([2*marks['hips'][0]-p[0],p[1],p[2]])
    for name,p in list(marks.items()):
        if name.endswith('L'):
            marks.setdefault(name[:-1]+'R',mirror(p))
    arm=bpy.data.armatures.new('Paintdrop | Skeleton')
    rig=bpy.data.objects.new(obj.name+' rig',arm)
    bpy.context.scene.collection.objects.link(rig)
    rig.matrix_world=obj.matrix_world.copy()
    with editing(rig) as edit:
        for seq,root in [(['hips','spine','chest','neck','head','crown'],None)]+[
                ([k+s for k in row],parent) for s in 'LR'
                for row,parent in ((('uarm','farm','hand','palm'),'chest'),(('thigh','shin','foot','toe'),'hips'))]:
            for a,b in zip(seq,seq[1:]):
                if a not in marks or b not in marks:
                    raise ValueError('Missing joint '+(a if a not in marks else b))
                bone(edit,a,root,marks[a],marks[b])
                root=a
        fingers=spec.get('fingers',{})
        for side in 'LR':
            tips=fingers.get(side)
            if tips is None and side=='R' and fingers.get('L'):
                tips=[[mirror(p) for p in row] for row in fingers['L']]
            if tips is not None:
                if len(tips)!=5 or any(len(row)!=4 for row in tips):
                    raise ValueError('Trace five fingers at four joints including the tip')
                for i,pts in enumerate(tips):
                    chain(edit,'f'+side+str(i),'hand'+side,pts)
    bpy.context.view_layer.update()
    names=list(arm.bones.keys())
    for o in parts:
        if spec.get('inferred') and not cf._rig(o) and 'part_id' in o.data.attributes:
            # Preserve semantic masks without treating them as bone influences.
            for k in names:
                if k in o.vertex_groups:o.vertex_groups[k].name='PD region | '+k
        if cf._rig(o) or any(k in o.vertex_groups for k in names):
            raise ValueError('New skeleton requires unbound meshes without conflicting groups')
        fixed=spec.get('rigid',{}).get(o.name)
        if fixed:
            if fixed not in names:
                raise ValueError('Unknown rigid parent '+fixed)
            assign(o,fixed,np.ones(len(o.data.vertices)))
        elif spec.get('inferred') and 'part_id' in o.data.attributes:
            from . import bind20
            bind20.bind(o,rig,names)
        else:
            weights=weights_from_segments(o,rig,names,np.ones(len(o.data.vertices),bool))
            for j,n in enumerate(names):
                assign(o,n,weights[:,j])
        mod=o.modifiers.new('PD | Skin','ARMATURE')
        mod.object=rig
        mod.use_deform_preserve_volume=True
    return rig


def redistribute(obj,rig,names,field):
    """Allocate a fraction of existing weights while retaining their relative mix."""
    ids=np.flatnonzero(field>.001)
    if not len(ids):
        return 0
    original={g.index:g for g in obj.vertex_groups if g.name in rig.data.bones and
              rig.data.bones[g.name].use_deform and g.name not in names}
    if any(n in obj.vertex_groups for n in names):
        raise ValueError('Group exists on '+obj.name)
    w=weights_from_segments(obj,rig,names,field>.001) if len(names)>1 else np.ones((len(ids),1))
    for idx in ids:
        vertex=obj.data.vertices[int(idx)]
        old=[(original[g.group],g.weight) for g in vertex.groups if g.group in original]
        mass=sum(v for g,v in old)
        if mass<1.e-5:
            raise ValueError('Bind the original rig before adding dynamics to '+obj.name)
        for group,value in old:
            group.add([int(idx)],float(value*(1-field[idx])/mass),'REPLACE')
    for j,name in enumerate(names):
        v=np.zeros(len(field))
        v[ids]=field[ids]*w[:,j]
        assign(obj,name,v)
    return len(ids)


def secondary(parts,rig,spec):
    """Create missing secondary bones and custom hair chains, never replace existing ones."""
    objects={p.name:p for p in parts}
    lookup=mapped(rig,spec)
    options=spec.get('secondary',{})
    if options is True:
        options={}
    body=parts[0]
    v,_=local(body,rig)
    assignments=[]
    created=[]
    defaults=[]
    for item in options.get('chains',[]):
        if item['object'] not in objects or item['parent'] not in rig.data.bones:
            raise ValueError('Select the target mesh and specify an existing chain parent')
        ob=objects[item['object']]
        group=forms.weights(ob,item['group'])
        if not (group>.01).any():
            raise ValueError('Select a populated lock mask')
        defaults.append((ob,item,group))
    if len(defaults)>32:
        raise ValueError('Use at most 32 lock chains per pass')
    for kind in options.get('regions',['breast','butt']):
        if kind not in ('breast','butt'):
            raise ValueError('Use breast or butt')
        for s in 'LR':
            name=kind+s
            if name in rig.data.bones:
                continue
            parent=lookup['chest' if kind=='breast' else 'hips']
            joint=lookup[('uarm' if kind=='breast' else 'thigh')+s]
            center=np.array(parent.head_local)
            anchor=np.array(joint.head_local)
            lateral=anchor[0]-center[0]
            reach=abs(lateral)
            if reach<1.e-5:
                raise ValueError('Check bilateral anchor placement')
            front=spec.get('forward','-Y' if lookup['thighL'].head_local.x>lookup['hips'].head_local.x else '+Y')
            axis=(1 if front=='+Y' else -1)*(1 if kind=='breast' else -1)
            chest=kind=='breast'
            center[0]+=lateral*(.46 if chest else .86)
            center[2]=anchor[2]-reach*(.61 if chest else .04)
            center[1]=anchor[1]
            radius=reach*np.array([.48,.57,.54] if chest else [.92,1.04,1.10])
            near=(((v-center)[:,[0,2]]/radius[[0,2]])**2).sum(1)<.52
            if near.sum()<8:
                raise ValueError('Insufficient surface near '+name)
            depth=np.percentile(axis*(v[near,1]-center[1]),92)
            if depth<=0:
                raise ValueError('Check forward axis for '+name)
            center[1]+=axis*depth*.82
            entry=options.get('anchors',{}).get(name,{})
            center=point(entry.get('center',center))
            radius=point(entry.get('radius',radius))
            if min(radius)<=0:
                raise ValueError('Use positive response radii')
            base=center.copy()
            base[1]-=axis*radius[1]*.78
            assignments.append((name,parent.name,base,center,radius))
    with editing(rig) as edit:
        for name,parent,a,b,r in assignments:
            bone(edit,name,parent,a,b)
            created.append(name)
        for ob,item,group in defaults:
            names=chain(edit,item['name'],item['parent'],item['points'])
            created+=names
    bpy.context.view_layer.update()
    counts={}
    for name,parent,a,b,r in assignments:
        for label in options.get('parts',[body.name]):
            o=objects[label]
            if cf._rig(o)!=rig:
                raise ValueError('Secondary layers must use the same rig')
            q,_=local(o,rig)
            w=forms.ramp(1.,.18,np.linalg.norm((q-b)/r,axis=1))
            w*=number(options,'weight',.38,.01,.80)
            counts[name+'/'+label]=redistribute(o,rig,[name],w)
            if o==body and not counts[name+'/'+label]:
                raise ValueError('No surface near '+name)
    for ob,item,group in defaults:
        labels=[item['name']+'_'+str(i) for i in range(len(item['points'])-1)]
        counts[ob.name+'/'+item['name']]=redistribute(ob,rig,labels,group*.97)
    for name in created:
        p=rig.pose.bones[name]
        p['pd_frequency']=number(options,'frequency',3.8,.5,10)
        p['pd_damping']=number(options,'damping',.68,.1,1)
        p['pd_limit_mm']=number(options,'limit_mm',12,1,35)
    return dict(added=created,affected=counts)


def springs(rig,options):
    """Bake a driven bone's inertial lag onto a fresh action in an isolated scene."""
    if not bpy.app.background:
        raise ValueError('Bake springs on a copy')
    scene=bpy.context.scene
    targets=[rig.pose.bones[n] for n in options.get('bones',[]) if n in rig.pose.bones]
    if not targets or len(targets)>64 or len(targets)!=len(set(options['bones'])) or len(targets)!=len(options['bones']):
        raise ValueError('Name 1–64 unique existing secondary bones')
    start=int(options.get('start',scene.frame_start))
    end=int(options.get('end',scene.frame_end))
    if not 1<=end-start<=600:
        raise ValueError('Choose a range of 2–601 frames')
    previous=scene.frame_current
    fps=scene.render.fps/scene.render.fps_base
    mm=cf._scale(rig)*1000
    base=rig.animation_data.action if rig.animation_data else None
    traces={b.name:[] for b in targets}
    try:
        for frame in range(start,end+1):
            scene.frame_set(frame)
            for b in targets:
                m=rig.matrix_world @ b.matrix
                traces[b.name].append((m.translation.copy(),m.to_3x3().inverted(),b.location.copy()))
        if base:
            rig.animation_data.action=base.copy()
        peaks={}
        for b in targets:
            trace=traces[b.name]
            position=trace[0][0].copy()
            velocity=Vector()
            omega=2*math.pi*number(options,'frequency',b.get('pd_frequency',3.8),.5,10)
            damping=number(options,'damping',b.get('pd_damping',.68),.1,1)
            cap=number(options,'limit_mm',b.get('pd_limit_mm',12),1,35)/mm
            sub=max(4,math.ceil(omega/fps*4))
            dt=1/(fps*sub)
            peak=0.
            if b.bone.use_connect or b.constraints or not b.bone.use_local_location:
                raise ValueError('Choose unconnected secondary roots without constraints')
            for i,(target,inv,loc) in enumerate(trace):
                prev=trace[max(0,i-1)][0]
                for j in range(sub):
                    goal=prev.lerp(target,(j+1)/sub)
                    velocity+=((goal-position)*omega**2-velocity*(2*damping*omega))*dt
                    position+=velocity*dt
                lag=inv@(position-target)
                if lag.length>cap:
                    lag=lag.normalized()*cap
                peak=max(peak,lag.length*mm)
                b.location=loc+lag
                b.keyframe_insert('location',frame=start+i,group=b.name)
            peaks[b.name]=round(peak,3)
        return peaks
    finally:
        scene.frame_set(previous)
