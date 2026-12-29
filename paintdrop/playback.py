"""Sample real joint rotations in an isolated copy. Never key the source action."""
import math
import bpy
import numpy as np
from mathutils import Quaternion,Matrix
from contextlib import contextmanager
from . import forms, motion

def decode(rig,record,forward='+Y',aliases=None):
    space=record.get('space','local')
    if space not in ('godot','local','model') or forward not in ('+Y','-Y'):
        raise ValueError('Specify godot, model or local space and a forward direction')
    frames=record['frames']
    if not 1<=len(frames)<=240:
        raise ValueError('Choose 1 to 240 motion samples')
    basis=Matrix.Rotation(math.pi/2,3,'X')
    if forward=='-Y':
        basis=Matrix.Rotation(math.pi,3,'Z')@basis
    poses=[]
    for i,frame in enumerate(frames):
        label=str(frame.get('label',i))
        angles={}
        for name,q in frame['rotation'].items():
            bone=rig.data.bones.get((aliases or {}).get(name,name))
            if not bone:
                raise ValueError('Map missing motion bone '+name)
            if len(q)!=4 or not np.isfinite(q).all() or not .95<np.linalg.norm(q)<1.05:
                raise ValueError('Provide unit WXYZ rotations')
            r=Quaternion(q).normalized().to_matrix()
            if space=='godot':
                r=basis@r@basis.transposed()
            if space!='local':
                local=bone.matrix_local.to_3x3().normalized()
                r=local.transposed()@r@local
            angles[bone.name]=r.to_4x4()
        if not angles:
            raise ValueError('Empty motion sample')
        poses.append((label,angles))
    return poses


def sweep(rig,spec):
    bones=motion.mapped(rig,spec)
    from .rig_review import pose_set
    forward=spec.get('forward','+Y')
    poses=[]
    for name,commands,missing in pose_set(rig,dict(spec,poses=['run','arms','crouch','twist','turn'])):
        if not missing:
            poses.append((name,{b.name:r for b,r in commands}))
    if 'hips' not in bones or not all(k+s in bones for s in 'LR' for k in ('uarm','thigh','shin')):
        return poses
    for degrees in (55,75,95):
        for axis in ('arms','legs'):
            if axis=='legs' and degrees>55:
                continue
            commands={}
            for side in 'LR':
                sign=1 if bones['uarm'+side].head_local.x<bones['hips'].head_local.x else -1
                hip=degrees*(1 if forward=='+Y' else -1)
                for what,d,a in ([('uarm',degrees*sign,'Y')] if axis=='arms' else [('thigh',hip,'X'),('shin',-hip*67/43,'X')]):
                    b=bones[what+side]
                    r=b.matrix_local.to_3x3().normalized()
                    commands[b.name]=(r.transposed()@Matrix.Rotation(math.radians(d),3,a)@r).to_4x4()
            poses.append((axis+str(degrees),commands))
    return poses


@contextmanager
def preview(rig):
    if not bpy.app.background:
        raise ValueError('Use a studio worker to test playback')
    mode=rig.data.pose_position
    original={b.name:b.matrix_basis.copy() for b in rig.pose.bones}
    identity=Matrix.Identity(4)
    try:
        rig.data.pose_position='POSE'
        previous=set(original)
        def pose(rotations):
            nonlocal previous
            for name in previous|set(rotations):
                rig.pose.bones[name].matrix_basis=rotations.get(name,identity)
            previous=set(rotations)
            bpy.context.view_layer.update()
        yield pose
    finally:
        rig.data.pose_position=mode
        for b in rig.pose.bones:
            b.matrix_basis=original[b.name]
        bpy.context.view_layer.update()


def measure(parts,pairs):
    graph=bpy.context.evaluated_depsgraph_get()
    trees={}
    def surface(name):
        if name not in trees:
            o=parts[name].evaluated_get(graph)
            v=forms.field(o.data.vertices)
            if not o.matrix_world.is_identity:
                mat=np.array(o.matrix_world)
                v=v@mat[:3,:3].T+mat[:3,3]
            if not np.isfinite(v).all():
                raise ValueError('Nonfinite geometry on '+name)
            if (o.matrix_world.is_identity and len(o.data.polygons)==len(o.data.loop_triangles)
                    and len(o.data.polygons)):
                # Native BVHs report polygon IDs. These are exactly triangle
                # IDs only for already triangulated geometry.
                from mathutils.bvhtree import BVHTree
                trees[name]=BVHTree.FromObject(parts[name],graph)
            else:
                trees[name]=forms.tree(v,forms.faces(o))
        return trees[name]
    return [len(surface(a).overlap(surface(b))) for a,b in pairs]


def evaluate(objects,pairs,poses,pose):
    result=[]
    for name,rotations in poses:
        pose(rotations)
        values=measure(objects,pairs)
        result.append(dict(label=name,crossings=sum(values),pairs={a+'/'+b:v for (a,b),v in zip(pairs,values) if v}))
    return result

def attach(key,rig,bone,q,radius):
    """Compact quaternion-distance falloff, invariant to quaternion sign."""
    d=key.driver_add('value').driver
    d.type='SCRIPTED'
    dot=[]
    for k,x in zip('wxyz',q):
        var=d.variables.new()
        var.name=k
        var.type='TRANSFORMS'
        t=var.targets[0]
        t.id=rig
        t.bone_target=bone
        t.transform_space='LOCAL_SPACE'
        t.rotation_mode='QUATERNION'
        t.transform_type='ROT_'+k.upper()
        dot.append(f'{k}*{x:.8f}')
    d.expression='min(1,max(0,1-(1-('+ '+'.join(dot)+f')**2)/{radius:.8f}))**2'


def drive_changes(obj,rig,changes,tag):
    from .portrait import apply_keys
    if not changes:
        return []
    names={f'PD | {tag} {i}':delta for i,(_,_,_,delta) in enumerate(changes)}
    apply_keys(obj,names,False)
    keys=[]
    for name,(bone,q,radius,delta) in zip(names,changes):
        key=obj.data.shape_keys.key_blocks[name]
        attach(key,rig,bone,q,radius)
        keys.append(key)
    bpy.context.view_layer.update()
    return keys


def undo(obj,keys):
    for k in keys:
        if obj.data.shape_keys.animation_data:
            k.driver_remove('value')
        obj.shape_key_remove(k)
    bpy.context.view_layer.update()


def joint_for(obj,rig,delta,rotations,bones,side):
    v,_=motion.local(obj,rig)
    w=np.linalg.norm(delta,axis=1)
    if w.max()<1e-6:
        return None
    p=np.average(v,axis=0,weights=w)
    choices=[]
    for name in ('uarm','thigh','farm','shin'):
        b=bones.get(name+side)
        if not b or b.name not in rotations:
            continue
        q=rotations[b.name].to_quaternion().normalized()
        amount=1-q.w*q.w
        if amount<.002:
            continue
        distance=np.linalg.norm(p-np.array(b.head_local))/max(.001,b.length)
        choices.append((distance+.1/math.sqrt(amount),b.name,q,amount))
    if not choices:
        return None
    _,name,q,amount=min(choices,key=lambda t:t[0])
    return name,q,min(.11,amount*.81)


def conform(objects,rig,pairs,poses,pose,body,spec):
    """Fit only on training frames. Recheck named pairs and neutral before retaining keys."""
    from . import clearance
    from .portrait import bounded
    from .tailor import number
    from . import clothing as cf
    bones=motion.mapped(rig,spec)
    if not all(k in bones for k in ('hips','thighL','thighR')):
        raise ValueError('Map the pelvis and both thighs before training')
    max_keys=int(number(spec,'samples',5,1,16))
    pose({})
    blocked={}
    for a,b in pairs:
        if a==body.name or not any(y==a for x,y in pairs):continue
        # A belt or adjacent fixed layer limits how far the layer below may lift.
        guard=objects[b]
        inner=objects[a]
        if b not in spec.get('anchors',[]):continue
        tree=forms.guide(inner,guard)
        mm=cf._scale(inner)*1000
        w=np.array([tree.find_nearest(p)[3]*mm for p in forms.coords(inner)])
        blocked[a]=np.minimum(blocked.get(a,1.),forms.ramp(19,38,w))
    mm_cap=number(spec,'clearance_mm',5,.1,12)
    plans=[]
    tried=set()
    rows=evaluate(objects,pairs,poses,pose)
    initial=sum(r['crossings'] for r in rows)
    created=[]
    for n in range(min(max_keys,len(rows))):
        i=max((i for i in range(len(rows)) if i not in tried),key=lambda i:rows[i]['crossings'])
        tried.add(i)
        label,rotations=poses[i]
        if not rows[i]['crossings']:break
        pose(rotations)
        total=rows[i]['crossings']
        count=0
        for j,(a,b) in enumerate(pairs):
            src,dst=objects[a],objects[b]
            if dst==body or cf._rig(dst)!=rig:
                raise ValueError('List inner surface first, then a garment on the body rig')
            if not measure(objects,[(a,b)])[0]:
                continue
            mm=1000*cf._scale(dst)
            cap=mm_cap/mm
            offset=clearance.push(src,dst,mm,cap,body)
            if offset is None or np.max(np.abs(offset))<1e-7:
                continue
            d=clearance.unpose(dst,offset)
            f=forms.faces(dst)
            relaxed=np.column_stack([forms.smooth(k,f,2) for k in d.T])
            d=.76*d+.4*relaxed
            d*=np.minimum(1,cap/np.maximum(1.e-9,np.linalg.norm(d,axis=1,keepdims=True)))
            if b in blocked:d*=blocked[b][:,None]
            v=forms.coords(dst)
            coords,_=motion.local(dst,rig)
            origin=bones['hips'].head_local.x
            left=bones['thighL'].head_local.x-origin
            mask=forms.ramp(-.5,.5,(coords[:,0]-origin)/left)
            changes=[]
            for side,w in (('L',mask),('R',1-mask)):
                delta=bounded(v,f,d*w[:,None])
                joint=joint_for(dst,rig,delta,rotations,bones,side)
                if joint:
                    changes.append((*joint,delta))
            keys=drive_changes(dst,rig,changes,'Cloth %02d.%02d'%(n,j))
            if not keys:continue
            created.append((dst,keys))
            count+=len(keys)
        if not count:continue
        new=sum(measure(objects,pairs))
        if new>=total:
            while count:
                o,keys=created.pop()
                count-=len(keys)
                undo(o,keys)
            continue
        plans.append(dict(sample=label,keys=count,contacts=[total,new]))
        # Select the next worst remaining pose with current corrections applied.
        rows=evaluate(objects,pairs,poses,pose)
    final=sum(r['crossings'] for r in rows)
    if final>=initial:
        for o,keys in reversed(created):undo(o,keys)
        created=[]
    return created,dict(training=[initial,min(initial,final)],steps=plans)


def review(parts,rig,spec,record=None):
    """Hold alternating clip samples out of fitting. Also guard rest and standard poses."""
    if not rig:
        raise ValueError('Motion review needs a rigged model')
    objects={p.name:p for p in parts}
    pairs=spec['checks']
    if not 1<=len(pairs)<=24 or any(a==b or a not in objects or b not in objects for a,b in pairs):
        raise ValueError('List 1–24 distinct inner and outer pairs in selected objects')
    guards=[('neutral',{})]+sweep(rig,spec)
    samples=decode(rig,record,spec.get('forward','+Y'),spec.get('bones')) if record else []
    poses=guards+samples
    train=guards[1:]+samples[::2]
    with preview(rig) as pose:
        before=evaluate(objects,pairs,poses,pose)
        result={'before':before,'guard_count':len(guards),'clip_count':len(samples)}
        if not spec.get('correct'):
            return result
        from .tailor import number
        mm=number(spec,'contact_lining_mm',0.,0.,3.)
        inset=lining(objects,parts[0],rig,pairs,train,pose,mm) if mm else []
        flex_mm=number(spec,'flex_mm',0.,0.,6.)
        flex=adaptive_lining(objects,parts[0],rig,pairs,train,pose,spec,flex_mm) if flex_mm else []
        created,fit=conform(objects,rig,pairs,train,pose,parts[0],spec)
        if flex:created.append((parts[0],flex))
        if inset:created.append((parts[0],inset))
        after=evaluate(objects,pairs,poses,pose)
        n=len(guards)
        def sums(rows):
            return [sum(r['crossings'] for r in chunk) for chunk in (rows[:1],rows[1:n],rows[n::2],rows[n+1::2])]
        def totals(rows):
            return {'/'.join(k):sum(t['pairs'].get('/'.join(k),0) for t in rows) for k in pairs}
        old,new=totals(before),totals(after)
        regressed=[k for k in old if new[k]>old[k]]
        result['pruned']=[]
        if regressed and spec.get('strict_pairs',True):
            # Remove only offending outer-layer keys before considering a full rollback.
            # No fitting on validation samples. Pruning is an acceptance guard.
            for depth in (1,0):
                targets={p[depth] for p in pairs if '/'.join(p) in regressed}
                if not targets:break
                removed=[(o,k) for o,k in created if o.name in targets]
                if not removed:continue
                created=[(o,k) for o,k in created if o.name not in targets]
                for o,k in reversed(removed):undo(o,k)
                after=evaluate(objects,pairs,poses,pose)
                new=totals(after)
                result['pruned'].extend(sorted({o.name for o,k in removed}))
                regressed=[k for k in old if new[k]>old[k]]
        a,b=sums(before),sums(after)
        result.update(pair_before=old,pair_proposed=new,regressed=regressed)
        worse=any(x<y for x,y in zip(a,b)) or (bool(regressed) and spec.get('strict_pairs',True))
        if worse or sum(b)>=sum(a):
            for o,keys in reversed(created):undo(o,keys)
            created=[]
            after=before
        result.update(fit=fit,accepted=bool(created),keys=sum(len(k) for o,k in created),
                      after=after,groups={'before':a,'proposed':b,'after':sums(after)})
        return result


def lining(objects,body,rig,pairs,train,pose,mm):
    """Accumulate inner faces that actually cross fabric in the training poses."""
    from .portrait import bounded,apply_keys
    from . import clothing as cf
    fs=forms.faces(body)
    weights=np.zeros(len(body.data.vertices))
    units=cf._scale(body)*1000
    outer=[objects[b] for a,b in pairs if a==body.name]
    if not outer:return []
    pose({})
    protected={o.name:forms.guide(body,o) for o in outer}
    basis=forms.coords(body)
    for _,rotations in train:
        pose(rotations)
        graph=bpy.context.evaluated_depsgraph_get()
        v=forms.field(body.evaluated_get(graph).data.vertices)
        if len(v)!=len(weights):
            raise ValueError('Lining requires stable topology')
        tree=forms.tree(v,fs)
        local=body.matrix_world.inverted()
        hits=set()
        for ob in outer:
            obj=ob.evaluated_get(graph)
            mat=np.array(local@obj.matrix_world)
            coord=forms.field(obj.data.vertices)@mat[:3,:3].T+mat[:3,3]
            # A hand passing through the jacket during an attack is an animation
            # problem. Exclude skin far from this garment in the neutral pose.
            for i,j in tree.overlap(forms.tree(coord,forms.faces(obj))):
                if i not in hits and protected[ob.name].find_nearest(basis[fs[i,0]],22/units)[0] is not None:
                    hits.add(i)
        if hits:
            weights[np.unique(fs[list(hits)])]+=1
    pose({})
    if not weights.any():return []
    weights=np.minimum(weights/2,1)
    weights=np.minimum(1,forms.smooth(weights,fs,4)*2.1)
    v=forms.coords(body)
    normal=forms.anatomy._field(v,fs)[0]
    delta=bounded(v,fs,-normal*(weights*mm/units)[:,None])
    name='PD | Motion lining'
    apply_keys(body,{name:delta},True)
    bpy.context.view_layer.update()
    return [body.data.shape_keys.key_blocks[name]]




def adaptive_lining(objects,body,rig,pairs,train,pose,spec,limit_mm):
    """Localized inward flex only where the relaxed skin already sits under a garment."""
    from .portrait import bounded
    from . import clothing as cf
    bones=motion.mapped(rig,spec)
    outer=[objects[b] for a,b in pairs if a==body.name]
    f=forms.faces(body)
    units=cf._scale(body)*1000
    pose({})
    v=forms.coords(body)
    inrig,_=motion.local(body,rig)
    near={}
    for cloth in outer:
        tree=forms.guide(body,cloth)
        near[cloth.name]=np.array([tree.find_nearest(q,.024*1000/units)[0] is not None for q in v])
    regions={}
    for b in ('thigh','shin','farm','uarm'):
        for side in 'LR':
            bone=bones.get(b+side)
            if not bone:continue
            radius=bone.length
            start=np.array(bone.head_local)
            axis=np.array(bone.tail_local)-start
            u=((inrig-start)@axis/max(.000001,radius**2)).clip(0,1)
            distance=np.linalg.norm(inrig-start-u[:,None]*axis,axis=1)/radius
            regions[bone.name]=forms.ramp(.52,.21,distance)
    normal=forms.anatomy._field(v,f)[0]
    active=forms.bounds(body,v,dict(action='studio',design=spec.get('lining_mask',{})))
    bank={}
    for label,rotations in train:
        pose(rotations)
        graph=bpy.context.evaluated_depsgraph_get()
        posed=forms.field(body.evaluated_get(graph).data.vertices)
        if len(posed)!=len(v):raise ValueError('Use stable topology to fit a lining')
        tree=forms.tree(posed,f)
        hit=np.zeros(len(v))
        for cloth in outer:
            p=cloth.evaluated_get(graph)
            m=np.array(body.matrix_world.inverted()@p.matrix_world)
            q=forms.field(p.data.vertices)@m[:3,:3].T+m[:3,3]
            indices=tree.overlap(forms.tree(q,forms.faces(p)))
            if indices:
                ids=np.unique(f[[k for k,_ in indices]])
                hit[ids[near[cloth.name][ids]]]=1
        if not hit.any():continue
        hit=np.clip(forms.smooth(hit,f,6)*2.35,0,1)*active
        for bone,w in regions.items():
            if bone not in rotations:continue
            q=rotations[bone].to_quaternion().normalized()
            amount=1-q.w*q.w
            if amount<.015:continue
            field=hit*w
            score=field@field
            if score<1.:continue
            bank.setdefault(bone,[]).append((score,q,min(.34,amount*.88),field,label))
    pose({})
    plan=[]
    for bone,rows in bank.items():
        picked=[]
        for _,q,radius,field,label in sorted(rows,key=lambda x:-x[0]):
            if any(1.-p.dot(q)**2<.7*radius for p in picked):continue
            # Include nearby samples to soften boundaries between two flexions.
            support=[w for _,r,_,w,_ in rows if 1-r.dot(q)**2<radius*.85]
            mean=np.mean(support,axis=0)
            weight=np.minimum(1,field*.6+mean*1.12)
            plan.append((bone,q,radius,weight))
            picked.append(q)
            if len(picked)==3:break
    if not plan:return []
    total=np.maximum(1.,sum(p[3] for p in plan))
    changes=[(bone,q,rad,bounded(v,f,-normal*(w/total*limit_mm/units)[:,None]))
             for bone,q,rad,w in plan]
    return drive_changes(body,rig,changes,'Flex')
