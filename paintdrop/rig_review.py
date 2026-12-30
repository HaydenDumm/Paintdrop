"""Isolated rig snapshots for pose checks and a weight-preserving export."""
import json
from pathlib import Path
import bpy
import numpy as np
from mathutils import Matrix, Vector


def snapshot(body,job):
    from . import clothing as cf
    cfg=job['options']
    if bpy.context.mode!='OBJECT':
        raise ValueError("Check the rig in Object mode")
    parts=[cf._mesh(n) for n in dict.fromkeys([body.name]+cfg.get('parts',[]))]
    rig=cf._rig(body)
    building=cfg['action']=='rig_copy' and bool(cfg.get('design',{}).get('skeleton'))
    if building and rig:
        raise ValueError('Create a skeleton only for unbound meshes')
    if (not rig and not building and cfg['action']!='studio') or len(parts)>96 or any(cf._rig(p) not in (None,rig) for p in parts):
        raise ValueError('Select the rigged body and up to 95 pieces on the same rig')
    if any(p.library or p.data.library for p in parts):
        raise ValueError('Use local assets')
    keep=set(parts+([rig] if rig else []))
    if rig:
        from .stance import helpers
        keep.update(helpers(rig))
    for p in parts:
        mod=cf.modifier(p)
        if mod and (not mod.is_bound or not mod.target):
            raise ValueError('Refresh the link on '+p.name)
        if mod and mod.target.get(cf.OWNER,mod.target) not in parts:
            raise ValueError('List the supporting piece for '+p.name)
        if mod:
            keep.add(mod.target)
    path=job['path']
    bpy.data.libraries.write(str(path/'rig.blend'),keep,path_remap='ABSOLUTE')
    (path/'rig.json').write_text(json.dumps(dict(objects=[p.name for p in parts],rig=rig.name if rig else None,
                                                hidden=[p.name for p in parts if p.hide_get() or p.hide_viewport],
                                                scale=bpy.context.scene.unit_settings.scale_length,
                                                load=[p.name for p in keep])))


def pose_set(rig,opt):
    bones=rig.pose.bones
    override=opt.get('bones',{})
    def find(key):
        candidates={'thigh':['thigh','upperleg','upleg'],'shin':['shin','lowerleg','leg'],
                    'arm':['uarm','upperarm','arm'],'spine':['spine','spine1','chest'],
                    'head':['head']}
        side=key[-1] if key[-1] in 'LR' else ''
        if key in override:
            return bones[override[key]]
        if key.startswith('arm') and 'u'+key in override:
            return bones[override['u'+key]]
        for base in candidates[key.rstrip('LR')]:
            words=[base+side.lower()]
            if side:
                words.append(('left' if side=='L' else 'right')+base)
            for b in bones:
                name=b.name.split(':')[-1].lower().replace('def-','').replace('_','').replace('.','')
                if name in words:
                    return b
    standard={'run':{'thighL':(30,'X'),'thighR':(-24,'X'),'shinL':(-26,'X'),'armR':(18,'X'),'armL':(-16,'X')},
              'crouch':{'thighL':(43,'X'),'thighR':(43,'X'),'shinL':(-67,'X'),'shinR':(-67,'X'),'spine':(-14,'X')},
              'arms':{'armL':(-85,'Y'),'armR':(85,'Y')},
              'twist':{'spine':(27,'Z')},'turn':{'head':(34,'Z')}}
    defaults=list(standard)
    standard['jump']={'thighL':(64,'X'),'thighR':(25,'X'),'shinL':(-82,'X'),'shinR':(-43,'X'),
                      'armL':(-74,'Y'),'armR':(52,'Y'),'spine':(-8,'X')}
    standard['strike']={'armL':(-66,'Y'),'armR':(114,'Y'),'spine':(-33,'Z'),'thighL':(33,'X')}
    if opt.get('stress'):defaults.extend(('jump','strike','deep','overhead'))
    standard['overhead']={'armL':(-100,'Y'),'armR':(100,'Y')}
    standard['deep']={'thighL':(60,'X'),'thighR':(60,'X'),'shinL':(-93,'X'),'shinR':(-93,'X'),'spine':(-18,'X')}
    for name in opt.get('poses',defaults):
        commands=[]
        missing=[]
        for key,(degrees,axis) in standard[name].items():
            bone=find(key)
            if not bone:
                missing.append(key)
                continue
            if name in ('arms','overhead','jump','strike') and key.startswith('arm'):
                degrees=abs(degrees)*(-1 if bone.bone.head_local.x>0 else 1)
            if opt.get('forward','+Y')=='-Y' and axis=='X':
                degrees=-degrees
            # Rotate about a model-space axis expressed in the bone's rest frame.
            rot=bone.bone.matrix_local.to_3x3().normalized()
            local=rot.transposed()@Matrix.Rotation(float(np.deg2rad(degrees)),3,axis)@rot
            commands.append((bone,local.to_4x4()))
        yield name,commands,missing


def check(rig,parts,spec,layers):
    pairs=spec.get('checks',[])
    if not pairs:
        from pd_rig_tools import clothing as cf
        pairs=[]
        for p in parts[1:]:
            mod=cf.modifier(p)
            if mod and mod.target:
                pairs.append([p.name,mod.target.get(cf.OWNER,mod.target).name])
            elif 'cloth' in p.name.lower():
                pairs.append([p.name,parts[0].name])
        if not pairs:
            pairs=[[p.name,parts[0].name] for p in parts[1:]]
        if len(pairs)>48:
            raise ValueError('Supply up to 48 relevant contact checks')

    if any(n not in {p.name for p in parts} for pair in pairs for n in pair):
        raise ValueError('List all meshes used by contact checks in parts')
    rows={}
    def measure(name,missing):
        bpy.context.view_layer.update()
        rows[name]=dict(missing=missing,contacts=layers.contacts(pairs, detailed=True, occluders=spec.get('occluders', [])) if pairs else [])
    start=rig.data.pose_position
    channels={b.name:b.matrix_basis.copy() for b in rig.pose.bones}
    try:
        measure('current',[])
        rig.data.pose_position='REST'
        measure('rest',[])
        rig.data.pose_position='POSE'
        for name,commands,missing in pose_set(rig,spec):
            for b,r in commands:
                b.matrix_basis=channels[b.name]@r
            measure(name,missing)
            for b,r in commands:
                b.matrix_basis=channels[b.name]
    finally:
        rig.data.pose_position=start
        for b in rig.pose.bones:
            b.matrix_basis=channels[b.name]
        bpy.context.view_layer.update()
    expressions={}
    for p in parts:
        if not p.data.shape_keys:
            continue
        keys=p.data.shape_keys.key_blocks
        for k in keys:
            if not any(t in k.name.lower() for t in ['blink','open','smile','angry','grief','frown','squint','brow']):
                continue
            def position():
                bpy.context.view_layer.update()
                vv=p.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices
                v=np.empty(3*len(vv),'f')
                vv.foreach_get('co',v)
                return v.reshape(-1,3)
            old=k.value
            try:
                k.value=0
                v=position()
                k.value=1
                delta=position()-v
                if not np.isfinite(delta).all():
                    raise ValueError('Nonfinite expression '+k.name)
                expressions[p.name+'/'+k.name]=int((np.linalg.norm(delta,axis=1)>1.e-6).sum())
            finally:
                k.value=old
        bpy.context.view_layer.update()
    return dict(poses=rows,expressions=expressions)


def bake(parts,cf):
    guards=[]
    for p in parts:
        g=p.modifiers.get('Paintdrop | Outside guard')
        if g and g.type=='SHRINKWRAP' and cf.modifier(p):
            # The viewport guard depends on the posed support. Do not freeze
            # that pose onto rest vertices. Recheck contacts after removal.
            guards.append(p.name)
            p.modifiers.remove(g)

    pending=[p for p in parts if cf.modifier(p)]
    while pending:
        leaves=[p for p in pending if not any(cf.guide_for(g,p) for g in bpy.data.objects)]
        if not leaves:
            raise ValueError('Include the complete stack of dependent layers')
        for p in leaves:
            cf.finish(p,True)
            pending.remove(p)
    for p in parts:
        for m in list(p.modifiers):
            if m.type=='ARMATURE' or (m.type=='CORRECTIVE_SMOOTH' and m.name=='PD | Joint response'):
                continue
            if m.type=='COLLISION':
                p.modifiers.remove(m)
                continue
            if m.type not in ('SOLIDIFY','BEVEL','SUBSURF','WEIGHTED_NORMAL','TRIANGULATE') or p.data.shape_keys:
                raise ValueError('Finish simulation or unsupported modifiers first on '+p.name)
            # Bake generated fabric in rest space. Keep skinning as the last live step.
            p.modifiers.move(p.modifiers.find(m.name),0)
            with bpy.context.temp_override(object=p,active_object=p):
                if 'FINISHED' not in bpy.ops.object.modifier_apply(modifier=m.name):
                    raise ValueError("Cannot bake "+p.name)
    return guards



def lining(body,spec):
    # A small reversible clearance key, restricted to explicitly covered bands.
    # Never shrink exposed skin globally to hide bad skinning.
    if not spec:
        return None
    if body.data.shape_keys and 'PD | Lining clearance' in body.data.shape_keys.key_blocks:
        return 'already fitted'
    from pd_rig_tools import forms
    v=forms.coords(body)
    mm=forms.cf._scale(body)*1000
    normal,_,_,_=forms.anatomy._field(v,forms.faces(body))
    w=np.zeros(len(v))
    for band in spec:
        low,high=band['z']
        depth=float(band['mm'])
        if high<=low or not 0<depth<=5:
            raise ValueError('Use a covered local Z interval and up to 5 mm of clearance')
        u=(v[:,2]-low)/(high-low)
        amount=forms.ramp(0,.25,u)*forms.ramp(1,.75,u)
        if band.get('group'):
            amount*=forms.weights(body,band['group'])
        w=np.maximum(w,depth*amount)
    return forms.key(body,forms.safe(v,forms.faces(body),-normal*(w/mm)[:,None]),'Lining clearance')


def harmonize(parts,rig,spec):
    """Use one smooth spatial skinning envelope on both sides of a close fit.

    Opt-in named upright rig profile. Rest positions, UVs and all shape keys
    remain intact. Work only on an isolated export.
    """
    if not spec:
        return {}
    if set(spec.get('parts',[]))-{p.name for p in parts}:
        raise ValueError('Harmonize only included meshes')
    name_map=spec.get('bones',{})
    def named(k):
        return name_map.get(k,k)
    bones=rig.data.bones
    def pivot(k):
        return np.array(bones[named(k)].head_local)
    hips=pivot('hips')
    spine=pivot('spine')
    chest=pivot('chest')
    lh=pivot('thighL')
    knee=pivot('shinL')
    left=pivot('uarmL')
    side=np.sign(lh[0]-hips[0])
    height=spine[2]-lh[2]
    if not side or height<=0 or chest[2]<=spine[2] or knee[2]>=lh[2]:
        raise ValueError('Expected an upright Z-up rig with paired hips, shoulders and knees')
    used=['hips','spine','chest','thighL','thighR','shinL','shinR','uarmL','uarmR']
    def ramp(a,b,x):
        t=np.clip((x-a)/(b-a),0,1)
        return t*t*(3-2*t)
    result={}
    for obj in parts:
        if obj.name not in spec.get('parts',[]):
            continue
        g=obj.vertex_groups
        if any(not g.get(named(k)) for k in used):
            raise ValueError('Match names of deform groups on '+obj.name)
        mat=rig.matrix_world.inverted() @ obj.matrix_world
        data=obj.data
        if obj.type!='MESH' or data.users!=1:
            raise ValueError('Use a single mesh for skin weights on '+obj.name)
        # The very same weight function samples the actively fitted body
        # and the outer panels, even where their topology differs.
        v=np.array([t.co[:] for t in data.vertices])
        if data.shape_keys:
            for key in list(data.shape_keys.key_blocks)[1:]:
                if key.value and not key.mute and not key.vertex_group:
                    v+=key.value*np.array([(t.co-u.co)[:] for t,u in zip(key.data,key.relative_key.data)])
        q=v@np.array(mat.to_3x3()).T+np.array(mat.translation)
        x,y,z=q.T
        ax=abs(x-hips[0])
        region=(z-lh[2])/height
        reach=abs(left[0]-hips[0])
        # Leave hands, ankles and head weights untouched.
        active=(z>knee[2]-height*1.82)&(z<left[2]+height*.63)&(ax<reach*1.60)
        active &= (ax<reach*1.05) | (z>chest[2]-.12*height) | (z<spine[2]-.28*height)
        shoulder=(z>chest[2]-.12*height)&(ax>reach*.62)
        active|=shoulder&(z<left[2]+height*.75)&(ax<reach*2.22)
        leg=ramp(.05,-1.8,region)
        calf=ramp(knee[2]+height*1.82,knee[2]-height*1.80,z)
        core=ramp(spine[2]+.36*height,chest[2]+.50*height,z)
        upper=ramp(chest[2]-.15*height,chest[2]+.75*height,z)
        shoulder_y=(left[2]-z)/height
        arm=ramp(.55,1.60,ax/reach+.14*shoulder_y)*ramp(chest[2]-.5*height,chest[2]-.12*height,z)
        if spec.get('shoulders'):
            # Follow the upper-arm axis. Keep the torso fixed below the
            # armpit and avoid carrying a cuff into the collar at full lift.
            arm_bone=bones[named('uarmL')]
            shaft=np.array(arm_bone.tail_local)-left
            blend=np.clip((left[2]-z)/max(.001,-shaft[2]),0,1)
            bend=blend*shaft[0]*side/reach
            split=.82+.14*ramp(-.2,.46,blend)+.12*bend
            width=.5-.11*ramp(.02,.54,blend)
            adaptive=ramp(split-width,split+width,ax/reach)*ramp(chest[2]-.52*height,chest[2]-.18*height,z)
            arm=.55*arm+.45*adaptive
        ratio=ramp(-.36*height,.36*height,(x-hips[0])*side)
        groups={'hips':(1-leg)*(1-core)*(1-arm),
                'spine':core*(1-upper)*(1-arm),'chest':core*upper*(1-arm)}
        for suffix,t in [('L',ratio),('R',1-ratio)]:
            groups['thigh'+suffix]=leg*(1-calf)*(1-arm)*t
            groups['shin'+suffix]=leg*calf*(1-arm)*t
            groups['uarm'+suffix]=arm*t
        selected=np.flatnonzero(active)
        bone_names={b.name for b in bones if b.use_deform}
        extra={group.index for group in g if group.name in bone_names and
               (group.name.lower().startswith(('breast','butt','jiggle','glute')) or
                group.name in spec.get('retain',[]))}
        reserve=np.array([sum(w.weight for w in vertex.groups if w.group in extra)
                          for vertex in data.vertices]).clip(0,1)
        for group in g:
            if group.name in bone_names and group.index not in extra:
                group.remove(selected.tolist())
        for k,weights in groups.items():
            weights=weights*(1-reserve)
            idx=np.where(active & (weights>1e-6))[0]
            vals=weights[idx].round(4)
            group=g[named(k)]
            for w in np.unique(vals):
                if w>0:
                    group.add(idx[vals==w].tolist(),float(w),'REPLACE')
        result[obj.name]=len(selected)
    bpy.context.view_layer.update()
    return result


def budget(parts,goal,protect):
    def count(p):
        return len(p.data.loop_triangles)
    if not 100<=goal<=150000:
        raise ValueError("Choose a target between 100 and 150000 triangles")
    if set(protect)-{o.name for o in parts}:
        raise ValueError('Protect only listed pieces')
    before={p.name:count(p) for p in parts}
    def eligible(p):
        return (not p.data.shape_keys and p.name not in protect and p.data.users==1
                and count(p)>250 and not any(t in p.name.lower() for t in ('eye','face','lash')))
    donors=sorted([p for p in parts if eligible(p)],key=count,reverse=True)
    total=sum(before.values())
    for i,p in enumerate(donors):
        if total<=goal:
            break
        base=count(p)
        ratio=(total-goal)/sum(count(q) for q in donors[i:])
        # Avoid severe one-step reductions on small assets.
        fraction=min(.72,ratio+max(.002,2/base))
        mod=p.modifiers.new('Paintdrop export','DECIMATE')
        mod.ratio=1-fraction
        p.modifiers.move(len(p.modifiers)-1,0)
        with bpy.context.temp_override(object=p,active_object=p):
            if 'FINISHED' not in bpy.ops.object.modifier_apply(modifier=mod.name):
                raise ValueError('Cannot reduce '+p.name)
        total+=count(p)-base
    if total>150000:
        raise ValueError('Cannot meet the hard 150k limit with this protection list')
    return {p.name:[before[p.name],count(p)] for p in parts}


def process(root,cfg):
    # This entry point runs only in a dedicated factory-startup process.
    if not bpy.app.background:
        raise RuntimeError('Rig checks require the isolated worker')
    import sys,types
    pkg=types.ModuleType('pd_rig_tools')
    pkg.__path__=[str(Path(__file__).parent)]
    sys.modules[pkg.__name__]=pkg
    from pd_rig_tools import clothing as cf, layers
    spec=cfg.get('design',{})
    names=json.loads((root/'rig.json').read_text())
    scene=bpy.context.scene
    scene.unit_settings.scale_length=names.get('scale',1.)
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj,do_unlink=True)
    with bpy.data.libraries.load(str(root/'rig.blend'),link=False) as (src,dst):
        dst.objects=names['load'][:]
    mapping=dict(zip(names['load'],dst.objects))
    for name,p in mapping.items():
        if not p or p.name!=name:
            raise ValueError('Snapshot missing '+name)
        scene.collection.objects.link(p)
        if p.get('_pd_pose_offset'):
            p.hide_set(True)
        elif not p.get(cf.OWNER):
            p.hide_viewport=False
            p.hide_set(False)
    from pd_rig_tools import skeleton
    parts=[mapping[n] for n in names['objects']]
    bpy.context.view_layer.update()
    if cfg['action']=='studio':
        from pd_rig_tools import studio
        return studio.process(root,cfg,parts,mapping.get(names['rig']),names)
    from pd_rig_tools import rig20
    if not names['rig'] and spec.get('skeleton') in (True,'auto'):
        spec['skeleton']=rig20.infer(parts[0],spec)
    rig=mapping[names['rig']] if names['rig'] else skeleton.build(parts,spec['skeleton'])
    if 'forward' not in spec and (spec.get('skeleton') or spec.get('response') or spec.get('joint_fit')):
        from pd_rig_tools import motion
        bones=motion.mapped(rig,spec)
        if 'thighL' in bones and 'hips' in bones:
            spec['forward']='+Y' if bones['thighL'].head_local.x<bones['hips'].head_local.x else '-Y'
    details={'before':check(rig,parts,spec,layers)}
    result={}
    if cfg['action']=='rig_copy':
        if 'settle_frames' in spec:
            from pd_rig_tools import tailor
            details['frozen_panels']=tailor.freeze(parts,rig,spec['settle_frames'])
        details['removed_pose_guards']=bake(parts,cf)
        if spec.get('joint_fit'):
            from pd_rig_tools import motion
            options=dict(spec.get('bones') and {'bones':spec['bones']} or {})
            if isinstance(spec['joint_fit'],dict):
                options.update(spec['joint_fit'])
            details['pivots']=motion.fit_rest(parts[0],options)
        details['weights']=harmonize(parts,rig,spec.get('harmonize'))
        if spec.get('secondary'):
            details['secondary']=skeleton.secondary(parts,rig,spec)
        if spec.get('springs'):
            details['peak_lag_mm']=skeleton.springs(rig,spec['springs'])
        goal=int(spec.get('target',120000))
        details['lining']=lining(parts[0],spec.get('lining'))
        protected=list(spec.get('protect',[]))
        if spec.get('response'):
            protected.append(parts[0].name)
        stats=budget(parts,goal,protected)
        details['triangles']=stats
        if spec.get('response'):
            from pd_rig_tools import motion,follow_pose,clearance
            if not parts[0].get('_pd_joint_response'):
                details['response']=motion.joints(parts[0],dict({'strength':.47},**spec),True)
            details['response_transfer']=follow_pose.transfer(parts,rig,spec)
            details['clearance']=clearance.correct(parts,rig,spec,layers,pose_set)
        if spec.get('export'):
            from pd_rig_tools import flow19
            details['game_weights']=rig20.game_weights(parts,rig)
            if (not names['rig'] and len(parts)==1 and isinstance(spec.get('skeleton'),dict)
                    and spec['skeleton'].get('inferred') and spec.get('refine_weights',True)):
                from pd_rig_tools import linear20
                details['weight_refinement']=linear20.refine(parts[0],rig,spec)
            if not names['rig']:
                for part in parts:
                    if part.parent is None:
                        world=part.matrix_world.copy()
                        part.parent=rig
                        part.matrix_world=world
            export=details['game_export']=dict(target=goal)
            result['glb']=flow19.export(root,parts,rig,export)
        if spec.get('ik'):details['ik']=rig20.controls(rig,spec)
        details['after']=check(rig,parts,spec,layers)
        if spec.get('stress') or spec.get('export'):
            rig20.validate(parts,rig,spec,details,result,bool(spec.get('export')))
        warnings={p.name:p['pd_binding_warning'] for p in parts if 'pd_binding_warning' in p}
        if warnings:details['warnings']=result['warnings']=warnings
        for im in bpy.data.images:
            if im.users and im.source=='FILE' and not im.packed_file:
                im.pack()
                if not im.packed_file:
                    raise ValueError('Pack texture '+im.name)
        path=root/'rigged.blend'
        rig.hide_set(True)
        for name in names.get('hidden',[]):
            mapping[name].hide_set(True)
        bpy.context.view_layer.objects.active=parts[0]
        parts[0].select_set(True)
        # Save a real workspace in the isolated worker for interactive reopening.
        points=np.array([tuple(p.matrix_world @ Vector(v)) for p in parts for v in p.bound_box])
        for screen in bpy.data.screens:
            for area in screen.areas:
                if area.type!='VIEW_3D':
                    continue
                space=area.spaces.active
                view=space.region_3d
                view.view_distance=float(np.ptp(points,axis=0).max())*1.25
                view.view_location=(points.min(0)+points.max(0))*.5
                view.view_rotation=Vector((0,-1 if spec.get('forward','+Y')=='+Y' else 1,0)).to_track_quat('-Z','Y')
                view.view_perspective='ORTHO'
                space.shading.color_type='TEXTURE'
        if 'FINISHED' not in bpy.ops.wm.save_as_mainfile(filepath=str(path),copy=True,compress=True):
            raise ValueError('Could not save the isolated rig')
        result.update(copy=str(path),target=goal,triangles=sum(row[1] for row in stats.values()),
                      original=sum(row[0] for row in stats.values()))
    report=root/'validation.json'
    report.write_text(json.dumps(details,indent=2))
    chosen=details.get('after',details['before'])
    clashes={pose:sum(r['crossings'] for r in row['contacts']) for pose,row in chosen['poses'].items()}
    skip={pose:row['missing'] for pose,row in chosen['poses'].items() if row['missing']}
    pair_names=[item['pair'] for item in next(iter(chosen['poses'].values()))['contacts']]
    return dict(result,report=str(report),contacts=clashes,pairs=len(pair_names),pair_names=pair_names,guards=details.get('removed_pose_guards',[]),skipped=skip,
                expressions=chosen['expressions'],note='Temporary snapshot. Keep the output before job eviction. Synthetic poses, not clips.')
