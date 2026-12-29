"""Rig-space landmarks, volume response and isolated rest-pivot adjustment."""
import re
import math
import bpy
import numpy as np
from mathutils import Vector
from . import forms, clothing as cf
from .tailor import mask, number
from .portrait import bounded, apply_keys

SMOOTH = 'PD | Joint response'


def local(obj,rig):
    mat=np.array(rig.matrix_world.inverted() @ obj.matrix_world)
    return forms.coords(obj)@mat[:3,:3].T+mat[:3,3], np.linalg.inv(mat[:3,:3])


def mapped(rig,spec):
    bones=rig.data.bones
    aliases=spec.get('bones',{})
    words={'uarm':['uarm','upperarm','arm'],'farm':['farm','forearm','lowerarm'],
           'thigh':['thigh','upleg','upperleg'],'shin':['shin','leg','lowerleg'],
           'hips':['hips','pelvis'],'chest':['chest','spine2','upperchest'],'head':['head'],
           'hand':['hand'],'foot':['foot']}
    index={re.sub('[._ -]','',b.name.lower().split(':')[-1].removeprefix('def-')):b for b in bones}
    result={}
    for prefix,names in words.items():
        for s in ([''] if prefix in ('hips','chest','head') else ['L','R']):
            key=prefix+s
            if key in aliases:
                result[key]=bones[aliases[key]]
                continue
            for name in names:
                trial=[name+s.lower()]
                if s:
                    trial.append(('left' if s=='L' else 'right')+name)
                match=next((index[n] for n in trial if n in index),None)
                if match:
                    result[key]=match
                    break
    return result


def rig_data(obj,spec):
    rig=cf._rig(obj)
    if not rig:
        raise ValueError('Choose the rigged body. Use the project rig stage for an unbound character')
    bones=mapped(rig,spec)
    required=['hips']+[k+s for s in 'LR' for k in ('uarm','farm','thigh','shin')]
    missing=[n for n in required if n not in bones]
    if missing:
        raise ValueError('Set design.bones for '+', '.join(missing))
    return rig,bones


def region(obj,bones,v,kind,s):
    b=bones[kind+s]
    tip=bones[('farm' if kind=='uarm' else 'shin')+s]
    pivot=np.array(b.head_local)
    length=np.linalg.norm(pivot-np.array(tip.head_local))
    side=float(np.sign(pivot[0]-bones['hips'].head_local.x))
    if not side or length<1.e-6:
        raise ValueError('Check paired shoulder or hip anchors')
    x,y,z=((v-pivot)/length).T
    x=x*side
    if kind=='uarm':
        # Inner upper arm and torso occupy the same band at rest. Bone weights
        # keep their normals distinct where the two surfaces nearly touch.
        envelope=forms.ramp(.62,.15,np.sqrt((1.12*x)**2+(.87*y)**2+(z+.21)**2))
    else:
        envelope=forms.ramp(.49,.10,np.sqrt((x*1.18)**2+(.91*y)**2+(z+.07)**2))
    envelope*=forms.ramp(-.04,.15,(v[:,0]-bones['hips'].head_local.x)*side/length)
    return b,length,side,x,y,z,envelope


def pivots(obj,rig,bones,spec):
    """Estimate thigh axes from robust bilateral cross sections below the crease."""
    v,_=local(obj,rig)
    unit=cf._scale(rig)*1000
    limit=number(spec,'max_shift_mm',6,0,15)/unit
    targets={}
    for s in 'LR':
        b,L,side,x,y,z,w=region(obj,bones,v,'thigh',s)
        if b.get('_pd_rest_fit') and not spec.get('refit',False):
            continue
        rows=[]
        for h in (.22,.30,.38):
            section=v[(abs(z+h)<.044)&(abs(x)<.27)&(abs(y)<.35)&
                      ((v[:,0]-bones['hips'].head_local.x)*side>.008*L)]
            if len(section)>=10:
                rows.append(np.percentile(section[:,:2],[4,96],axis=0).mean(0))
        if len(rows)<2:
            continue
        delta=np.median(rows,axis=0)-np.array(b.head_local)[:2]
        delta-=.3*(np.array(bones['shin'+s].head_local)-np.array(b.head_local))[:2]
        delta*=min(.65,limit/max(1.e-10,np.linalg.norm(delta)))
        targets[b.name]=[float(x) for x in delta]+[0.]
    return targets


def audit(obj,spec):
    rig=cf._rig(obj)
    if not rig:
        return dict(rig=None,next='rig_copy with design.skeleton and measured joints')
    bones=mapped(rig,spec)
    names=[b.name for b in rig.data.bones]
    def count(pattern):
        return sum(bool(re.search(pattern,k,re.I)) for k in names)
    tips=[]
    for b in rig.data.bones:
        if re.fullmatch('f[LR][0-4]_2',b.name) and b.parent:
            if b.vector.dot(b.parent.vector)<0:
                tips.append(b.name)
    targets={}
    if all(name in bones for name in ('hips','thighL','thighR','shinL','shinR')):
        unit=cf._scale(rig)*1000
        targets={k:np.round(np.array(d)*unit,2).tolist() for k,d in pivots(obj,rig,bones,spec).items()}
    ids={g.index for g in obj.vertex_groups if g.name in names and rig.data.bones[g.name].use_deform}
    support=[sum(g.weight for g in v.groups if g.group in ids) for v in obj.data.vertices]
    return dict(rig=rig.name,bones=len(names),fingers=count(r'^f[LR][0-4]_[012]$|thumb|index|middle|(?<!f)ring|pinky|little'),
                hair=count(r'hair|fringe|locks|nape|mane|ahoge'),secondary=count('breast|butt|glute|jiggle'),
                unweighted=sum(x<.001 for x in support),reverse_tips=tips,proposed_mm=targets)


def fit_rest(obj,spec):
    """Change edit bones only inside a disposable, noninteractive export worker."""
    if not bpy.app.background:
        raise ValueError('Rest fitting belongs to a rig_copy worker')
    rig,bones=rig_data(obj,spec)
    targets=pivots(obj,rig,bones,spec) if spec.get('hips',True) else {}
    reverse=audit(obj,spec)['reverse_tips'] if spec.get('tips',True) else []
    if not targets and not reverse:
        return dict(offsets={},tips=[])
    if any(b.use_connect for b in rig.data.bones if b.name in targets):
        raise ValueError('Connected hips need manual landmark placement')
    rig.hide_set(False)
    bpy.context.view_layer.objects.active=rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    try:
        edit=rig.data.edit_bones
        for name,shift in targets.items():
            b=edit[name]
            b.head+=Vector(shift)
            helper=edit.get('h_'+name)
            if helper and not helper.use_connect:
                helper.translate(Vector(shift))
        for name in reverse:
            b=edit[name]
            if b.parent and not b.children:
                b.tail=b.head+(b.parent.tail-b.parent.head)*.78
    finally:
        bpy.ops.object.mode_set(mode='OBJECT')
        rig.select_set(False)
    for name in targets:
        rig.data.bones[name]['_pd_rest_fit']=True
    return dict(offsets=targets,tips=reverse)


def drive(key,rig,bone,angle,axis,start=0):
    # Project quaternion vector onto the trained axis. Twisting the limb or
    # extending it in the opposite direction must not trigger the corrective.
    driver=key.driver_add('value').driver
    driver.type='SCRIPTED'
    local_axis=rig.data.bones[bone].matrix_local.to_3x3().normalized().transposed() @ Vector(axis)
    terms=[]
    for channel,k in zip('xyz',local_axis):
        var=driver.variables.new()
        var.name=channel
        var.type='TRANSFORMS'
        target=var.targets[0]
        target.id=rig
        target.bone_target=bone
        target.transform_type='ROT_'+channel.upper()
        target.transform_space='LOCAL_SPACE'
        target.rotation_mode='QUATERNION'
        terms.append(f'{channel}*{k:.7f}')
    lower=math.sin(math.radians(start)/2)
    span=math.sin(math.radians(angle)/2)-lower
    t='min(1,max(0,('+ '+'.join(terms)+f'-{lower:.7f})/{span:.7f}))'
    # The second range adds clearance before the end stop, then eases out.
    driver.expression=f'1-(1-{t})**2' if start else f'{t}**2'


def joints(obj,spec,apply):
    rig,bones=rig_data(obj,spec)
    if obj.modifiers.get(SMOOTH) or obj.get('_pd_joint_response'):
        raise ValueError('Already installed. Adjust the response keys or the joint modifier')
    if any(m.type not in ('ARMATURE','COLLISION') for m in obj.modifiers):
        raise ValueError('Apply to the underlying skinned body with stable topology')
    linked=any(cf.guide_for(o,obj) for o in bpy.data.objects)
    strength=number(spec,'strength',.72,0,1)
    if linked:
        strength*=number(spec,'linked_gain',.20,0,1)
    fold=number(spec,'fold',.65,0,1)
    v,inverse=local(obj,rig)
    faces=forms.faces(obj)
    coords=forms.coords(obj)
    brush=dict(spec)
    if isinstance(brush.get('protect'),list):
        brush.pop('protect')
    active=forms.bounds(obj,coords,dict(action='joints',design=brush))
    changes={}
    drivers={}
    area=np.zeros(len(v))
    front=spec.get('forward','auto')
    if front=='auto':
        front='+Y' if bones['thighL'].head_local.x<bones['hips'].head_local.x else '-Y'
    fy=1 if front=='+Y' else -1
    if front not in ('+Y','-Y'):
        raise ValueError('Use +Y or -Y')
    for side in 'LR':
        for kind in ('uarm','thigh'):
            b,L,sign,x,y,z,weight=region(obj,bones,v,kind,side)
            weight*=active
            if not np.any(weight>.05):
                continue
            area=np.maximum(area,weight)
            d=np.zeros_like(v)
            if kind=='uarm':
                # Two soft axillary folds wrap down from chest and lat to upper arm.
                # Follow the actual limb group, so the flank and arm move apart.
                if not obj.vertex_groups.get(b.name):
                    raise ValueError('Missing upper-arm group '+b.name)
                arm=forms.smooth(forms.weights(obj,b.name),faces,2)
                flank=1-forms.ramp(.06,.64,arm)
                foldline=z+.30-.47*x
                crease=np.exp(-(foldline/.066)**2-(y/.184)**2)
                edge=np.exp(-((foldline-.10)/.102)**2-((abs(y)-.134)/.088)**2)
                blend=crease*(.25+.75*flank)
                base=np.stack([sign*(.010*edge-.006*blend), y*.041*edge, .006*edge],1)
                d[:,0]=sign*(.018*edge-.011*blend+.012*arm)
                d[:,1]=y*.075*edge
                d[:,2]=(.047*edge+.019*blend)*(.3+.7*arm)
                name='Axilla '+side
                if fold:
                    changes['PD | Fold '+side]=bounded(coords,faces,(base*(weight*fold*L)[:,None])@inverse.T)
            else:
                # Round the outer femur over a wider zone and unload front compression.
                back=forms.ramp(.02,.24,-fy*y)
                outside=forms.ramp(-.04,.25,x)
                d[:,0]=sign*.014*outside
                d[:,1]=-fy*(.012*back+.006*forms.ramp(.07,.25,fy*y))
                d[:,2]=.012*back-.010*forms.ramp(.08,.22,fy*y)
                name='Hip '+side
            label='PD | '+name
            from .strain import solve
            axis='Y' if kind=='uarm' else 'X'
            angle=-sign*85 if kind=='uarm' else fy*48
            offset=solve(obj,b,axis,math.radians(angle),v,faces,weight,
                         d*(weight*L)[:,None],.084*L if kind=='uarm' else .048*L)
            changes[label]=bounded(coords,faces,(offset*strength)@inverse.T)
            drivers[label]=b.name
    if not drivers:
        raise ValueError('Mask misses joints')
    result=dict(vertices=int((area>.05).sum()),drivers=drivers,forward=front, strength=round(strength,3))
    if not apply:
        return result
    arm=next(m for m in obj.modifiers if m.type=='ARMATURE')
    previous=arm.use_deform_preserve_volume
    first=not obj.data.shape_keys
    group=mod=None
    apply_keys(obj,changes,False)
    try:
        keys=obj.data.shape_keys.key_blocks
        for name in changes:
            if name in drivers:
                axilla='Axilla' in name
                sign=np.sign(rig.data.bones[drivers[name]].head_local.x-bones['hips'].head_local.x)
                drive(keys[name],rig,drivers[name],85 if axilla else 48,(0,-sign,0) if axilla else (fy,0,0))
            else:
                keys[name].value=1.
        arm.use_deform_preserve_volume=bool(spec.get('preserve_volume',previous))
        group=mask(obj,'PD joint envelope',area)
        mod=obj.modifiers.new(SMOOTH,'CORRECTIVE_SMOOTH')
        mod.vertex_group=group
        mod.factor=strength*.15
        mod.smooth_type='LENGTH_WEIGHTED'
        mod.iterations=2
        mod.use_pin_boundary=True
        obj.modifiers.move(len(obj.modifiers)-1,obj.modifiers.find(arm.name)+1)
        obj['_pd_joint_response']=group
        bpy.context.view_layer.update()
    except Exception:
        arm.use_deform_preserve_volume=previous
        if mod:
            obj.modifiers.remove(mod)
        if group:
            obj.vertex_groups.remove(obj.vertex_groups[group])
        for name in reversed(changes):
            key=obj.data.shape_keys.key_blocks[name]
            key.driver_remove('value')
            obj.shape_key_remove(key)
        if first:
            obj.shape_key_clear()
        raise
    return result
