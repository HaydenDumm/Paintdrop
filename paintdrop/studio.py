"""Recipe-driven character reviews. Only the isolated worker edits model data."""
import json
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector


def read(path):
    if not path.is_file() or path.suffix.lower()!='.json' or path.stat().st_size>4*1024*1024:
        raise ValueError('Choose a local JSON file up to 4 MiB')
    result=json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(result,dict):raise ValueError('Expected a JSON object')
    return result


def prepare(data,memory):
    cfg=dict(data)
    spec=dict(data.get('design',{}))
    base=Path(bpy.path.abspath('//'))
    if spec.pop('selected',False):
        if data.get('parts'):raise ValueError('Use selected or parts, not both')
        active=data.get('object') or bpy.context.active_object.name
        cfg['parts']=[p.name for p in bpy.context.selected_objects if p.type=='MESH' and p.name!=active]
    if spec.get('recipe'):
        path=Path(bpy.path.abspath(spec.pop('recipe'))).resolve()
        recipe=read(path)
        base=path.parent
        # Recipes cannot silently add objects to the requested selection.
        spec={**recipe.get('design',recipe),**spec}
    def path_for(s):
        return Path(bpy.path.abspath(s)) if s.startswith('//') else (base/s).resolve()
    if spec.get('motion_file'):
        spec['motion']=read(path_for(spec.pop('motion_file')))
    if 'views' in spec:
        spec['views']=[dict(v,reference=str(path_for(v['reference']))) for v in spec['views']]
    if spec.get('profile'):
        name=spec['profile']
        if not isinstance(name,str) or len(name)>64:raise ValueError('Short profile name required')
        entry=memory()[1].get('studio',{}).get(name,{})
        for key,value in entry.get('limits',{}).items():spec.setdefault(key,value)
    if spec.get('surface'):
        surface={} if spec['surface'] is True else dict(spec['surface'])
        if not spec.get('views'):
            raise ValueError('Surface matching needs reference views')
        style=surface.get('style') or data.get('style')
        if not style and __package__ in bpy.context.preferences.addons:
            from . import profile
            current=profile.current().get('style_skill')
            if current:style=str(profile.resolve(current))
        if style:surface['style']=str(path_for(style)) if isinstance(style,str) else style
        spec['surface']=surface or {'strength':.65}
    if spec.get('anatomy') is True:spec['anatomy']={'hips':True}
    if spec.get('drape') is True:spec['drape']={'tension':.55}
    if spec.get('production') is True:spec['production']={'rings':2}
    if not any(spec.get(k) for k in ('stress','ik','hair_depth','production','anatomy','drape','views','hair','hands','loops','volume','relax','checks','wrinkles')):
        raise ValueError('Choose a review recipe, mesh operation or gameplay checks')
    if spec.get('forward','-Y') not in ('-Y','+Y'):raise ValueError('Choose -Y or +Y forward')
    cfg['design']=spec
    return cfg


def approve(job,status,memory,confirmed):
    if not confirmed or status['state']!='ready' or job.get('rated'):
        raise ValueError('Approve a finished Studio copy once with confirmed=true')
    spec=job['options']['design']
    name=spec.get('profile')
    if not name:raise ValueError('Set a shared profile when starting the review')
    report=read(job['path']/'validation.json')
    v=report.get('sheet',{})
    limits={}
    if v.get('accepted'):
        limits['limit_mm']=max(.1,round(max(v['peak_mm'].values()),3))
    if v.get('tints'):
        limits['color_limit']=min(.3,round(max(abs(k-1) for t in v['tints'].values() for k in t),4))
    if report.get('motion',{}).get('accepted'):
        limits['clearance_mm']=spec.get('clearance_mm',5.)
    if not limits:raise ValueError('No measured gain to save')
    path,db=memory()
    entry=db.setdefault('studio',{}).setdefault(name,dict(count=0,limits={}))
    for key,value in limits.items():
        old=entry['limits'].get(key,value)
        entry['limits'][key]=round(old*.7+value*.3,4)
    entry['count']+=1
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.studio.tmp')
    temp.write_text(json.dumps(db,indent=2,allow_nan=False),encoding='utf8')
    temp.replace(path)
    job['rated']=True
    return dict(profile=name,**entry)


def save(root,parts,rig,hidden,forward):
    for im in bpy.data.images:
        if im.users and im.source=='FILE' and not im.packed_file:
            im.pack()
            if not im.packed_file:raise ValueError('Pack texture '+im.name)
    if rig:rig.hide_set(True)
    for o in parts:o.hide_set(o.name in hidden)
    active=next((o for o in parts if not o.hide_get()),parts[0])
    bpy.context.view_layer.objects.active=active
    active.select_set(True)
    pts=np.array([tuple(p.matrix_world@Vector(v)) for p in parts for v in p.bound_box])
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type!='VIEW_3D':continue
            space=area.spaces.active
            view=space.region_3d
            view.view_distance=float(np.ptp(pts,axis=0).max())*1.25
            view.view_location=(pts.min(0)+pts.max(0))*.5
            view.view_rotation=Vector((0,-1 if forward=='+Y' else 1,0)).to_track_quat('-Z','Y')
            view.view_perspective='ORTHO'
            space.shading.color_type='TEXTURE'
    path=root/'rigged.blend'
    if 'FINISHED' not in bpy.ops.wm.save_as_mainfile(filepath=str(path),copy=True,compress=True):
        raise ValueError('Cannot save Studio result')
    return str(path)


def process(root,cfg,parts,rig,names):
    if not bpy.app.background:raise ValueError('Studio requires a detached worker')
    from . import articulation,groom17,vision,playback,fabric,motion
    spec=cfg['design']
    hidden=names.get('hidden',[])
    count=lambda:sum(len(o.data.loop_triangles) for o in parts)
    result=dict(original=count())
    details={}
    if rig:
        original=rig.data.pose_position
        rig.data.pose_position='REST'
        bpy.context.view_layer.update()
        bones=motion.mapped(rig,spec)
        if 'hips' in bones and 'thighL' in bones:
            spec.setdefault('forward','+Y' if bones['thighL'].head_local.x<bones['hips'].head_local.x else '-Y')
    elif any(spec.get(k) for k in ('hands','loops','volume','relax','wrinkles','checks')):
        raise ValueError('Use a rigged body as the active object for joint operations')
    spec.setdefault('forward','-Y')
    record=spec.get('motion')
    if spec.get('loops'):details['loops']=articulation.cut(parts[0],rig,spec)
    if spec.get('hands'):details['hands']=articulation.hands(parts,rig,spec)
    if spec.get('volume'):details['volume_mm']=articulation.volume(parts[0],rig,spec)
    if spec.get('hair'):
        details['hair']=groom17.run(parts,rig,dict(spec['hair'],bones=spec.get('bones',{}),forward=spec['forward']))
        result['hair']=details['hair']['triangles']
    if spec.get('hair_depth'):
        from . import hair19
        opt=spec['hair_depth']
        lookup={p.name:p for p in parts}
        if opt['head_mesh'] not in lookup:raise ValueError('List the head in parts')
        details['hair_depth']=hair19.fit(lookup[opt.get('object',parts[0].name)],opt,True)
    if spec.get('views'):
        opts=dict(spec)
        opts.setdefault('show',[o.name for o in parts if not o.hide_render and o.name not in hidden])
        opts['checks']=spec.get('protect_pairs',[])
        def transfer(captures):
            from . import surface18
            return surface18.run(dict(parts=parts,spec=opts,root=root,hidden=hidden,captures=captures))
        sheet=details['sheet']=vision.match(parts,spec['views'],opts,root,
                                            refine=transfer if spec.get('surface') else None)
        result.update(iou=sheet['iou'],focus=len(sheet['focus']),next=sheet['next'][:3],
                      edits=len(sheet['accepted'])+len(sheet['tints']),proof=str(root/'proof.png'))
    if spec.get('surface'):
        details['surface']=sheet.pop('surface')
        result['materials']=details['surface']['changed']
        result['color_mae']=details['surface']['mae_255']
    if spec.get('wrinkles'):
        train=dict(record,frames=record['frames'][::2]) if record else None
        lookup={o.name:o for o in parts}
        details['strain']={name:fabric.strain(lookup[name],rig,
            dict(options,bones=spec.get('bones',{}),forward=spec['forward']),train)
            for name,options in spec['wrinkles'].items()}
    if spec.get('relax'):details['relax']=articulation.relax(parts[0],rig,spec)
    if spec.get('anatomy'):
        from . import anatomy18
        details['anatomy']=anatomy18.run(parts,rig,spec)
    if spec.get('checks') and (not spec.get('drape') or spec.get('correct')):
        review=details['motion']=playback.review(parts,rig,spec,record)
        result.update(frames=review['clip_count'],contacts=review.get('groups',{}),
                      adjustments=review.get('keys',0))
        if not result['contacts']:result['contacts']=sum(row['crossings'] for row in review['before'])
    if spec.get('drape'):
        from . import drape18
        if not rig:
            raise ValueError('Select a rigged body to review animated clothing')
        options=dict(spec)
        options.update(parts=parts,rig=rig)
        drape=details['drape']=drape18.run(options)
        result.update(frames=drape.get('clip_count',0),contacts=drape.get('groups',{}))
    from . import rig20
    if spec.get('ik'):
        if not rig:raise ValueError('Use a rigged mesh for IK')
        details['ik']=rig20.controls(rig,spec)
    if spec.get('production'):
        from . import flow19
        details['production']=flow19.run(parts,rig,spec)
        result['production']=details['production']['object']
        if details['production'].get('retained'):
            result['warning']='Original retained. Cage increased self-intersections.'
        if spec['production'].get('export'):
            if rig:details['game_weights']=rig20.game_weights(parts,rig)
            result['glb']=flow19.export(root,parts,rig,details['production'])
    if spec.get('stress') or (rig and spec.get('production') and spec['production'].get('export')):
        rig20.validate(parts,rig,spec,details,result,'glb' in result)
    if rig:
        rig.data.pose_position=original
        bpy.context.view_layer.update()
    result['triangles']=count()
    result['visible_triangles']=sum(len(o.data.loop_triangles) for o in parts if o.name not in hidden and not o.hide_render)
    if 'max_triangles' in spec and result['triangles']>int(spec['max_triangles']):
        raise ValueError('Exceeded the requested triangle budget. Adjust the source or reduction.')
    report=root/'validation.json'
    details['counts']={k:result[k] for k in ('original','triangles','visible_triangles')}
    report.write_text(json.dumps(details,allow_nan=False,indent=2))
    result.update(report=str(report),copy=save(root,parts,rig,hidden,spec['forward']),
                  note='Isolated snapshot. Save before eviction. Sheet scores use rest albedo, contacts count triangle pairs.')
    return result
