"""Detached rig fitting, IK controllers and evaluated animation diagnostics."""
import bpy
import numpy as np
from mathutils import Vector
from . import forms, motion, skeleton

POSES=('run','crouch','arms','twist','turn','jump','strike','deep','overhead')


def infer(body,spec):
    """Read the actual region centres from a classified upright reconstruction."""
    v=forms.coords(body)
    bins={g.name:[] for g in body.vertex_groups}
    by_index={g.index:bins[g.name] for g in body.vertex_groups}
    for q in body.data.vertices:
        for group in q.groups:
            if group.weight>.25 and group.group in by_index:
                by_index[group.group].append(q.index)
    def region(*names):
        use=np.unique(np.asarray([i for name in names for i in bins.get(name,())],dtype=int))
        if len(use)<8:
            raise ValueError('Automatic rig needs region '+names[0]+'. Provide skeleton.joints for a custom rig.')
        return v[use]
    trunk=region('torso','chest','ribs')
    leg=region('thigh','shin')
    arm=region('upper_arm','forearm')
    head=region('head')
    hand=region('hand')
    shoe=region('foot')
    mid=float(np.median(trunk[:,0]))
    def center(seq,level):
        z=seq[:,2]
        t=np.percentile(z,level)
        use=seq[abs(z-t)<max(.02*np.ptp(z),1e-6)]
        if len(use)<4:use=seq[np.argsort(abs(z-t))[:12]]
        lo,hi=np.percentile(use,[4,96],axis=0)
        return np.r_[(lo[:2]+hi[:2])*.5,t]
    points={}
    for key,arr,t in [('hips',leg,97),('spine',trunk,26),('chest',trunk,76),
                      ('neck',trunk,99),('head',head,12),('crown',head,99)]:
        points[key]=center(arr,t)
        points[key][0]=mid
    if np.min(np.diff([p[2] for p in points.values()]))<=0:
        raise ValueError('Check spine/head overlap. Supply custom skeleton.joints.')
    forward=1 if spec.get('forward','-Y')=='+Y' else -1
    for side,sign in [('L',-forward),('R',forward)]:
        def selected(q):
            pts=q[(q[:,0]-mid)*sign>0]
            if len(pts)<5:raise ValueError('Region missing on side '+side)
            return pts
        for key,arr,t in [('uarm',arm,98),('farm',arm,49),('hand',hand,96),
                          ('palm',hand,36),('thigh',leg,97),('shin',leg,47),('foot',shoe,91)]:
            points[key+side]=center(selected(arr),t)
        toe=selected(shoe)
        points['toe'+side]=np.median(toe[forward*toe[:,1]>=np.percentile(forward*toe[:,1],90)],axis=0)
    fingers=spec.get('fingers',{})
    if not fingers and 'pd_hand_joints' in body:
        import json
        fingers={'L' if forward<0 else 'R':json.loads(body['pd_hand_joints'])}
        if forward>0:
            tips=np.array(fingers['R'])
            tips[:,:,0]=2*mid-tips[:,:,0]
            fingers['L']=tips.tolist()
    return dict(joints={k:p.tolist() for k,p in points.items()},inferred=True,
                fingers=fingers,rigid=spec.get('rigid',{}))


def controls(rig,spec):
    """Create targets and pole controls without changing existing FK animations."""
    if not bpy.app.background:raise ValueError('Add IK on a worker copy')
    mapped=motion.mapped(rig,spec)
    rows=[]
    front=1 if spec.get('forward','+Y')=='+Y' else -1
    for kind,start,end in [('arm','uarm','farm'),('leg','thigh','shin')]:
        for side in 'LR':
            a,b=mapped.get(start+side),mapped.get(end+side)
            if not a or not b or b.parent!=a:continue
            name='PD IK '+kind+'.'+side
            if name in rig.data.bones:continue
            p,j,q=a.head_local.copy(),b.head_local.copy(),b.tail_local.copy()
            distance=(p-q).length
            if distance<.0001:continue
            # Follow the existing joint's bend. Straight limbs use a conventional pole.
            axis=(q-p).normalized()
            bend=j-p-axis*(j-p).dot(axis)
            if bend.length<.015*distance:
                bend=Vector((0,front if kind=='leg' else -front,0))
                bend-=axis*bend.dot(axis)
            if bend.length<.0001:continue
            pole=j+bend.normalized()*distance*.7
            project=axis.cross((q-p).cross(pole-p)).normalized()
            angle=a.x_axis.angle(project,0.)
            if a.x_axis.cross(project).dot(a.vector)<0:angle=-angle
            rows.append((name,b.name,q,pole,distance,angle))
    if not rows:return []
    with skeleton.editing(rig) as edit:
        for name,_,target,pole,distance,_ in rows:
            for key,pos in [(name,target),(name+' Pole',pole)]:
                handle=edit.new(key)
                handle.head=pos
                handle.tail=pos+Vector((0,0,distance*.11))
                handle.use_deform=False
    group=rig.data.collections.get('Paintdrop IK') or rig.data.collections.new('Paintdrop IK')
    for name,bone,_,_,_,angle in rows:
        for key in (name,name+' Pole'):
            group.assign(rig.data.bones[key])
            rig.data.bones[key].color.palette='THEME04'
        c=rig.pose.bones[bone].constraints.new('IK')
        c.name=name
        c.influence=0
        c.chain_count=2
        c.use_stretch=False
        c.target=c.pole_target=rig
        c.subtarget=name
        c.pole_subtarget=name+' Pole'
        c.pole_angle=angle
        prop=rig.pose.bones[name]
        prop['IK']=0.
        prop.id_properties_ui('IK').update(min=0.,max=1.,description='0 = FK, 1 = IK')
        driver=c.driver_add('influence').driver
        driver.type='AVERAGE'
        var=driver.variables.new()
        var.type='SINGLE_PROP'
        var.targets[0].id=rig
        var.targets[0].data_path=prop.path_from_id()+'["IK"]'
    bpy.context.view_layer.update()
    return [row[0] for row in rows]


def game_weights(parts,rig):
    """Limit only deform groups on a disposable game copy after decimation."""
    if not bpy.app.background:raise ValueError('Run on the game copy only')
    names={b.name for b in rig.data.bones if b.use_deform}
    report={}
    for p in parts:
        groups={g.index:g for g in p.vertex_groups if g.name in names}
        if not groups:continue
        if p.data.users>1:raise ValueError('Make the game mesh single-user before limiting influences')
        peak=unbound=count=0
        drop={}
        worst=0.
        for v in p.data.vertices:
            a=[(g.weight,g.group,g) for g in v.groups if g.group in groups]
            peak=max(peak,len(a))
            if not a:
                unbound+=1
                continue
            if len(a)<=4 and abs(sum(t[0] for t in a)-1.)<1.e-6:continue
            a.sort(key=lambda t:-t[0])
            total=sum(t[0] for t in a[:4])
            if total<1.e-8:
                unbound+=1
                continue
            worst=max(worst,sum(t[0] for t in a[4:]))
            for w,k,g in a[:4]:g.weight=w/total
            for w,k,g in a[4:]:drop.setdefault(k,[]).append(v.index)
            count+=1
        for k,vertices in drop.items():groups[k].remove(vertices)
        p.data.update()
        report[p.name]=dict(changed=count,previous_max=peak,unweighted=unbound,max_discarded=round(worst,5))
    return report


def stress(parts,rig,spec,diagnostics=None):
    from . import rig_review, playback
    if not rig:raise ValueError('Stress tests require a skeleton')
    if not bpy.app.background:raise ValueError('Run stress in the detached worker')
    if sum(len(o.data.vertices) for o in parts)>1300000:
        raise ValueError('Check fewer meshes per stress test')
    cfg=dict(spec,poses=POSES)
    rows={}
    def measure(obj,ref=None):
        mesh=obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        if len(mesh.vertices)>1500000:raise ValueError('Reduce viewport subdivision before testing')
        v=forms.field(mesh.vertices)
        if not np.isfinite(v).all():raise ValueError('Nonfinite positions on '+obj.name)
        edges=forms.field(mesh.edges,'vertices',2,'i')
        d=np.linalg.norm(v[edges[:,0]]-v[edges[:,1]],axis=1)
        if ref is None:
            if (diagnostics is not None and len(obj.data.vertices)==len(v)
                    and np.array_equal(forms.field(obj.data.edges,'vertices',2,'i'),edges)):
                diagnostics[obj.name]=np.zeros(len(v),'i')
            return edges,d
        if not np.array_equal(edges,ref[0]):return dict(topology_changed=True)
        use=ref[1]>1e-8
        ratio=d[use]/ref[1][use]
        bad=(ratio<.5)|(ratio>2)
        hits=edges[use][bad]
        if diagnostics is not None and obj.name in diagnostics and len(hits) and not missing:
            diagnostics[obj.name][np.unique(hits)]|=1<<POSES.index(label)
        return dict(extreme=len(hits),edges=len(ratio),examples=hits[:6].tolist())
    mode=rig.data.pose_position
    try:
        rig.data.pose_position='REST'
        bpy.context.view_layer.update()
        refs={o.name:measure(o) for o in parts}
        with playback.preview(rig) as pose:
            for label,commands,missing in rig_review.pose_set(rig,cfg):
                pose({b.name:q for b,q in commands})
                row={o.name:measure(o,refs[o.name]) for o in parts}
                incomplete=bool(missing) or any('extreme' not in p for p in row.values())
                rows[label]=dict(missing=missing,meshes=row,extreme=None if incomplete else sum(p['extreme'] for p in row.values()))
    finally:
        rig.data.pose_position=mode
        bpy.context.view_layer.update()
    return rows


def record(parts,flags,kind):
    """Persist a per-pose bitset only on a worker's editable copy."""
    counts={}
    for p in parts:
        if p.name not in flags or p.data.users!=1:continue
        data=flags[p.name]
        key='pd_review_'+kind
        attrs=p.data.attributes
        marker=attrs.get(p.get(key,'')) if p.get(key) else None
        if marker and (marker.domain!='POINT' or marker.data_type!='INT' or not marker.name.startswith('.pd_review_')):
            marker=None
        if not marker and not data.any():continue
        if not marker:marker=attrs.new('.'+key,'INT','POINT')
        marker.data.foreach_set('value',data)
        p[key]=marker.name
        counts[p.name]=int(np.count_nonzero(data))
        p.data.update()
    return counts


def validate(parts,rig,spec,details,result,exporting):
    flags={}
    tests=details['stress']=stress(parts,rig,spec,flags)
    details['pose_markers']=dict(viewport=record(parts,flags,'viewport'))
    result['strain']={name:r['extreme'] for name,r in tests.items()}
    if exporting:
        modifiers=[m for p in parts for m in p.modifiers if m.type=='ARMATURE' and m.use_deform_preserve_volume]
        if modifiers:
            try:
                for mod in modifiers:mod.use_deform_preserve_volume=False
                flags={}
                details['linear_blend']=stress(parts,rig,spec,flags)
                details['pose_markers']['linear']=record(parts,flags,'linear')
                result['linear_strain']={k:r['extreme'] for k,r in details['linear_blend'].items()}
            finally:
                for mod in modifiers:mod.use_deform_preserve_volume=True
                bpy.context.view_layer.update()
