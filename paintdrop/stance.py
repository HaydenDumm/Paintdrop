"""Reversible accessory and joint offsets. Rest transforms and actions stay intact."""
import math
import bpy
import numpy as np
from mathutils import Matrix
from . import forms, clothing as cf, motion
from .tailor import number

TAG='_pd_pose_offset'
LABEL='PD | Offset '
LIFT='PD | Shoe lift'


def helpers(rig):
    for owner in (rig,*rig.pose.bones):
        for c in owner.constraints:
            if c.name.startswith((LABEL,LIFT)) and getattr(c,'target',None) and c.target.get(TAG):
                yield c.target


def stamp(rig):
    return (rig.data.pose_position,tuple(rig.matrix_world[:]),
            [(b.name, b.matrix[:]) for b in rig.pose.bones],
            sorted((p.name,tuple(p.rotation_quaternion),tuple(p.location)) for p in helpers(rig)))


def _existing(owner,label,kind):
    c=owner.constraints.get(label)
    if c and (c.type!=kind or not c.target or c.target.get(TAG)!=label or c.target.parent or
              c.mute or c.influence!=1. or c.target.animation_data or c.target.library):
        raise ValueError('Resolve the edited constraint '+label+' before adjusting it')
    return c


def _make(owner,label,kind):
    c=_existing(owner,label,kind)
    if c:return c
    target=bpy.data.objects.new(label,None)
    target[TAG]=label
    target.empty_display_size=.015
    target.rotation_mode='QUATERNION'
    try:
        bpy.context.scene.collection.objects.link(target)
        target.hide_render=True
        target.hide_set(True)
        c=owner.constraints.new(kind)
        c.name=label
        c.target=target
        if kind=='COPY_ROTATION':
            c.target_space='WORLD'
            c.owner_space='LOCAL'
            c.mix_mode='BEFORE'
        else:
            c.use_offset=True
            c.use_x=c.use_y=False
        return c
    except Exception:
        if c:owner.constraints.remove(c)
        bpy.data.objects.remove(target,do_unlink=True)
        raise


def _remove(owner,c):
    t=c.target
    owner.constraints.remove(c)
    if t.users<=1:
        bpy.data.objects.remove(t,do_unlink=True)


def _floor(mesh):
    bpy.context.view_layer.update()
    ev=mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
    m=np.array(ev.matrix_world)
    v=forms.field(ev.data.vertices)
    if not len(v) or not np.isfinite(v).all():
        raise ValueError('Choose a nonempty grounding mesh with finite positions')
    return float((v@m[2,:3]).min()+m[2,3])


def _target(rig,spec):
    name=spec.get('sole')
    if name:
        mesh=cf._mesh(name)
        if cf._rig(mesh)!=rig:raise ValueError('Use a shoe bound to the active rig')
        return mesh
    # Prefer the lowest visible sole on this rig, with a body fallback.
    meshes=[m for m in bpy.context.scene.objects if m.type=='MESH'
            and not (m.hide_viewport or m.hide_get() or m.hide_render)
            and any(k in m.name.lower() for k in ('sole','shoe','boot','heel','sandal'))
            and any(mod.type=='ARMATURE' and mod.object==rig for mod in m.modifiers)]
    return min(meshes,key=_floor) if meshes else None


def pose(obj,spec,apply):
    rig=cf._rig(obj)
    if not rig or rig.library or rig.data.library or rig.data.pose_position!='POSE':
        raise ValueError('Choose a local mesh with an armature displayed in Pose Position')
    shoes=spec.get('task')=='heels'
    degrees=number(spec,'degrees',18 if shoes else 0,0 if shoes else -120,42 if shoes else 120)
    bones=motion.mapped(rig,spec)
    from . import toe_roll
    commands={}
    roll=[]
    edits=[]
    if shoes:
        if not all('foot'+s in bones for s in 'LR'):
            raise ValueError('Map footL and footR in design.bones')
        forward=spec.get('forward','+Y' if bones['footL'].head_local.x<bones['footR'].head_local.x else '-Y')
        if forward not in ('-Y','+Y'):raise ValueError('Choose -Y or +Y forward')
        if (rig.matrix_world.to_3x3().normalized().col[2].z<.999 or
                rig.matrix_world.to_3x3().determinant()<=0):
            raise ValueError('Apply rig rotation and negative scale before fitting heels')
        cf._scale(rig)
        angle=degrees*(-1 if forward=='+Y' else 1)
        for side in 'LR':
            b=bones['foot'+side]
            commands[b.name]=angle
            # Some Paintdrop rigs weight a straight helper at the same joint.
            helper=rig.data.bones.get('h_'+b.name)
            if helper and helper.parent==b.parent and (helper.head_local-b.head_local).length<1e-4:
                commands[helper.name]=angle
            toe=spec.get('bones',{}).get('toe'+side)
            if not toe:
                toe=next((t.name for t in b.children if 'toe' in t.name.lower()),None)
            if toe:
                if toe not in rig.data.bones or rig.data.bones[toe].parent!=b:
                    raise ValueError('Toe must be a child of its foot')
                commands[toe]=-angle
            elif spec.get('roll',True):
                roll.append(side)
        axis='X'
        label=LABEL+'Heel'
        sole=_target(rig,spec) or obj
    else:
        key=spec.get('bone','')
        name=bones[key].name if key in bones else key
        if name not in rig.pose.bones:raise ValueError('Choose a pose bone')
        commands[name]=degrees
        axis=spec.get('axis','X')
        if axis not in ('X','Y','Z'):raise ValueError('Use an armature X, Y or Z axis')
        label=LABEL+'Joint'
    if len(commands)<2 and shoes:
        raise ValueError('Map two distinct feet')
    planned=[]
    for name,d in commands.items():
        pb=rig.pose.bones[name]
        existing=_existing(pb,label,'COPY_ROTATION')
        basis=pb.bone.matrix_local.to_3x3().normalized()
        q=(basis.transposed()@Matrix.Rotation(math.radians(d),3,axis)@basis).to_quaternion()
        planned.append((pb,existing,q))
    result=dict(degrees=degrees,bones=list(commands),axis=axis)
    if shoes:
        # A rig object offset cancels in the modifier for unparented skinned
        # meshes. Apply lift to the skeleton root so all bound clothes follow.
        roots=[pb for pb in rig.pose.bones if not pb.parent]
        root=roots[0] if len(roots)==1 else rig
        lift=_existing(root,LIFT,'COPY_LOCATION')
        result['sole']=sole.name
        floor=_floor(sole)
        edits=toe_roll.plan(obj,rig,sole,bones,roll,forward,angle)
        result['forefoot']=[p.name for p,d in edits if d is not None]
    if not apply:return result
    if not degrees:
        for pb,c,q in planned:
            if c:_remove(pb,c)
        if shoes and lift:_remove(root,lift)
        for p,_ in edits:toe_roll.clear(p)
        bpy.context.view_layer.update()
        return result
    rollback=[]
    records=[]
    try:
        toe_roll.update(edits,records)
        for pb,existing,q in planned:
            c=existing or _make(pb,label,'COPY_ROTATION')
            rollback.append((pb,c,c.target.rotation_quaternion.copy() if existing else None))
            c.target.rotation_quaternion=q
        if shoes:
            c=lift or _make(root,LIFT,'COPY_LOCATION')
            rollback.append((root,c,c.target.location.copy() if lift else None))
            diff=floor-_floor(sole)
            c.target.location.z+=diff
            unit=1000*bpy.context.scene.unit_settings.scale_length
            result.update(lift_mm=round(c.target.location.z*unit,3),ground_error_mm=round(abs(_floor(sole)-floor)*unit,4))
            if result['ground_error_mm']>.25 or result['lift_mm']<=0:
                raise ValueError('Check forward direction, sole weights and constraints. Fit heels in a neutral stance.')
        bpy.context.view_layer.update()
    except Exception:
        toe_roll.restore(records)
        for owner,c,value in reversed(rollback):
            if value is None:_remove(owner,c)
            elif c.type=='COPY_LOCATION':c.target.location=value
            else:c.target.rotation_quaternion=value
        bpy.context.view_layer.update()
        raise
    for p,d in edits:
        if d is None:toe_roll.clear(p)
    return result
