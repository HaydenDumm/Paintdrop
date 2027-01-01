"""Visual evidence and reversible, artist-directed edits. Never store RNA handles."""
import base64
import json
import tempfile
import time
import uuid
from collections import OrderedDict
from pathlib import Path

import bpy
import numpy as np

from . import after, brief22, live23
from .session import session

ACTIONS = ('sculpt_review', 'sculpt_preview', 'sculpt_rules', 'sculpt_note', 'sculpt_patch')
PREFIX = 'sr28-'
JOBS = OrderedDict()
MEMO = OrderedDict()
REVIEW = {'character','anatomy','include','references','material','views','size','crop','section',
          'wire','poses','expressions','focus','against','bones','forward','never_change','region',
          'eyes','motion_view','shared','protect','locked_groups','sample','max_mm'}
EDIT = {'steps','findings'}
NOTE = 'paintdrop_approved_sculpt_notes'
MAX_JOBS = 12


def close():
    JOBS.clear()
    MEMO.clear()
    from . import proof28
    proof28.clear()


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'),
                      default=lambda x: x.tolist() if isinstance(x,(np.ndarray,np.generic)) else str(x))


def names(mesh):
    return sorted(o.session_uid for o in bpy.data.objects if o.type=='MESH' and o.data==mesh)


def keys(mesh):
    return list(mesh.shape_keys.key_blocks) if mesh.shape_keys else []


def text(d, key, limit=240):
    s = d.get(key)
    if not isinstance(s,str) or not s.strip() or len(s)>limit:
        raise ValueError(f'Supply {key} in 1..{limit} characters')
    return s.strip()


def field(obj, name, count):
    from . import live
    attr = obj.data.attributes.get(name)
    return live.array(attr.data, 'value', 1, '?').ravel() if attr else np.zeros(count, bool)


def locked(obj, geo, d):
    n = len(geo['v'])
    mask = (geo['mask']>0) | field(obj,'.hide_vert',n)
    for group in d.get('locked_groups', []):
        g = obj.vertex_groups.get(group)
        if g is None:
            raise ValueError('Missing locked group '+group)
        for v in obj.data.vertices:
            if any(w.group==g.index and w.weight>0 for w in v.groups):
                mask[v.index] = True
    return mask


def snapshot(obj,d):
    from . import live, proof28, audit28
    mesh = obj.data
    if len(mesh.vertices)>650000 or len(mesh.loop_triangles)>1000000:
        raise ValueError('Isolate a smaller mesh for visual review')
    if live23.active(obj):
        raise ValueError('Review paused on this mesh or a linked user. Finish editing it first.')
    if not np.isfinite(float(d.get('max_mm', 1))) or float(d.get('max_mm',1))<=0:
        raise ValueError('max_mm must be positive')
    geo = live.geometry(mesh)
    if not np.isfinite(geo['mask']).all():
        raise ValueError('Invalid mask')
    geo['edges'] = live.array(mesh.edges,'vertices',2,'i')
    geo['locked'] = locked(obj,geo,d)
    key_state = [(k.name,k.value,k.mute,k.lock_shape,k.relative_key.name if k.relative_key else '',
                  live.digest(live.array(k.data,'co',3))) for k in keys(mesh)]
    context = [obj.session_uid,mesh.session_uid,names(mesh),live.topology(mesh),
               np.asarray(obj.matrix_world), bpy.context.scene.unit_settings.scale_length,
               key_state, obj.name, obj.data.name, mesh.users, bpy.context.scene.session_uid,
               [g.name for g in obj.vertex_groups], getattr(obj.find_armature(),'name',None),
               history(obj,d), bpy.context.scene.get('pd21_forward'),
               brief22.read(d['character']) if d.get('character') else None,
               [(o.name,[(m.type,m.show_viewport) for m in o.modifiers]) for o in
                (bpy.context.scene.objects[n] for n in d.get('include',[]))],
               [(m.name,m.type,m.show_viewport) for m in obj.modifiers],
               sorted(brief22.protected(d)),proof28.stamp(obj,d),audit28.stamp(obj,d)]
    if d.get('eyes'):
        # Portrait Studio anchors evaluate in the current armature pose.
        from . import core26
        for part in [obj]+[live.target(n) for n in d['eyes']]:
            if part.find_armature():
                context.append(live.digest(core26.skin_matrices(part)))
            if part!=obj and part.data.shape_keys:
                context.append(live.digest(live.array(part.data.shape_keys.reference_key.data,'co',3)))
    if d.get('motion_view') or 0<len(d.get('poses',[]))+len(d.get('expressions',[]))<=4:
        from . import motion28
        context.append(motion28.stamp(obj,dict(d,motion_view=d.get('motion_view','front'))))
    for other in d.get('against',[]):
        garment = live.target(other)
        context.append([garment.session_uid, np.asarray(garment.matrix_world),
                        live.topology(garment.data),live.digest(live.array(garment.data.vertices,'co',3))])
    # Include the mark record rather than just the number of marks.
    marks = [(m.uid,m.label,m.record) for m in getattr(bpy.context.scene,'pd_marks',[]) if m.target==obj]
    geo['stamp'] = live.digest(encode([context,marks]).encode(), geo['edges'])
    geo['revision'] = live.digest(geo['stamp'].encode(),geo['v'],geo['mask'],geo['locked'])
    return geo


def history(obj,d):
    return [r for r in json.loads(bpy.context.scene.get(NOTE,'[]'))
            if r['character']==d.get('character',obj.name)
            and (not d.get('region') or d['region']==r['region'])][-4:]


def notify(data):
    if data.get('confirmed') is not True:
        raise ValueError('Confirm only an artist-approved preference or deletion')
    scene = bpy.context.scene
    d = data.get('design',{})
    rows = json.loads(scene.get(NOTE,'[]'))
    if d.get('forget'):
        uid = text(d,'forget')
        kept = [r for r in rows if r['id']!=uid]
        if len(kept)==len(rows):
            raise ValueError('Unknown note')
        rows = kept
    else:
        row = dict(character=text(d,'character',80), region=text(d,'region',64),
                   preference=text(d,'preference'), source=text(d,'source'), date=int(time.time()),
                   id=uuid.uuid4().hex[:12])
        rows.append(row)
        uid = row['id']
    scene[NOTE] = encode(rows)
    after.changed()
    return dict(state='applied',note=uid,count=len(rows))


def present(job,detail=False):
    out = dict(state=job['state'],job=job['job'],object=job['object'],revision=job['revision'])
    if detail:
        out.update(json.loads(encode(job['report'])))
    return out


def reply(job, detail=False):
    from . import studio26
    report = job['report']
    out = present(job)
    if detail:
        out.update(report)
    else:
        audit = report['audit']
        out.update(rows=report['picture'].get('rows'),views=report['picture'].get('views'),
                   warnings=audit['warnings']+report['picture'].get('warnings',[]),
                   blockers=audit['blockers'])
        for k in ('next','changed','movement_mm','samples','bounds','notes','marks','scale_mm','protected',
                  'coordinate_space','linked','mode','cached','hints','landmarks','inspect','brief','surface','axes'):
            if report.get(k) is not None:
                out[k]=report[k]
        out['more']='status with job and detail=true'
    return dict(type='image',media_type='image/png',data=base64.b64encode(job['image']).decode(),
                note=encode(studio26.compact(out,6)))


def remember(job):
    if len(JOBS)>=MAX_JOBS:
        # Retain the most recent applied jobs preferentially.
        key = next((k for k,v in JOBS.items() if v['state']!='applied'),next(iter(JOBS)))
        del JOBS[key]
    JOBS[job['job']] = job


def sample(geo,points,frames=None):
    # Local ray casts give the model real anchor positions instead of guessed depth.
    from mathutils.bvhtree import BVHTree
    if not isinstance(points,list) or len(points)>48:
        raise ValueError('Up to 48 normalized sample points')
    v = geo['v']
    low,high = v.min(0),v.max(0)
    tree = BVHTree.FromPolygons(v.tolist(),geo['f'].tolist(),all_triangles=True)
    results = []
    for view,u,w in points:
        if not (0<=u<=1 and 0<=w<=1):
            raise ValueError('Samples are normalized within mesh bounds')
        tile=None
        if frames is not None:
            tile=frames.get(view)
            if tile is None:
                raise ValueError('Choose an orthographic view in the original proof')
            view=tile['view']
        ax,sgn = {'front':(1,1),'back':(1,-1),'left':(0,1),'right':(0,-1)}[view]
        origin = (low+high)*.5
        origin[ax] = low[ax]-1 if sgn>0 else high[ax]+1
        h = 1-ax
        origin[h] = low[h]+(high[h]-low[h])*(u if view in ('front','right') else 1-u)
        origin[2] = high[2]-w*(high[2]-low[2])
        if tile:
            x0,z0,x1,z1=tile['frame']
            origin[h]=(x0+u*(x1-x0))*(1 if view in ('front','right') else -1)
            origin[2]=z1-w*(z1-z0)
        direction = np.zeros(3)
        direction[ax] = sgn
        hit = tree.ray_cast(origin.tolist(),direction.tolist())[0]
        results.append(list(hit) if hit is not None else None)
    return results


def checks(obj,geo,after_xyz,d):
    from . import audit28
    # Only cache neutral diagnostics with no pose, material or clothing dependencies.
    can_cache = after_xyz is None and not (d.get('poses') or d.get('against') or obj.vertex_groups or obj.modifiers)
    key = (geo['revision'],encode(d))
    if can_cache and key in MEMO:
        return MEMO[key]
    result = audit28.audit(obj,geo['v'],after_xyz,d)
    if can_cache:
        MEMO[key]=result
        if len(MEMO)>6:
            MEMO.popitem(last=False)
    return result


def inspect(obj,geo,d):
    from . import live, markup
    v = geo['v']
    m = obj.data
    report = dict(bounds=[v.min(0),v.max(0)],scale_mm=1000*bpy.context.scene.unit_settings.scale_length,
                  coordinate_space='rest mesh, local XYZ, '+d.get('forward','-Y')+' front, Z up. Material approximate.',
                  surface=[len(v),len(geo['f'])],protected=int(geo['locked'].sum()),
                  linked=len(names(m)),groups=[g.name for g in obj.vertex_groups][:64],
                  modifiers=[(mod.name,mod.type) for mod in obj.modifiers],
                  expressions=[k.name for k in keys(m)][:64],
                  rig=getattr(obj.find_armature(),'name',None),materials=[s.name for s in obj.material_slots])
    if d.get('anatomy')!='nonhuman' and not d.get('eyes') and (len(v)<10000 or not obj.vertex_groups):
        report['regions']=live.regions(obj)
        report['hints']=[r['region'] for r in report['regions']][:12]
    else:
        report['hints']=report['groups'][:12]
    if d.get('character'):
        brief = brief22.read(d['character']) or {}
        if brief.get('decisions'):
            report['brief']=brief['decisions'][-3:]
    if history(obj,d):
        report['notes']=history(obj,d)
    if hasattr(bpy.context.scene,'pd_marks'):
        marks=markup.report(dict(object=obj.name))['marks']
        if marks:
            report['marks']=marks[:4]
    if d.get('sample'):
        report['samples']=sample(geo,d['sample'])
    return report


def editable(obj,d):
    if obj.library or obj.data.library or not obj.is_editable or not obj.data.is_editable:
        raise ValueError('Use a local editable mesh')
    if obj.data.users>1 and d.get('shared') is not True:
        raise ValueError('Shared mesh. Review with shared=true for an intentional shared change.')
    sk=obj.data.shape_keys
    if sk and (not sk.use_relative or sk.library or any(k.lock_shape for k in sk.key_blocks)):
        raise ValueError('Use unlocked local relative shape keys')
    for name in brief22.protected(d):
        other = bpy.data.objects.get(name)
        if other and other.data==obj.data:
            raise ValueError('Protected by character brief: '+name)


def resolve_steps(geo,steps,source):
    """Optional screen-space handles on the review card avoid a separate probing call."""
    out=[]
    frames=source['picture'].get('frames',{})
    for command in steps:
        step=dict(command)
        if 'landmark' in step:
            name=step.pop('landmark')
            anchors=source.get('face',{}).get('anchors',{})
            if name not in anchors or 'center' in step:
                raise ValueError('Choose a measured landmark instead of center')
            step['center']=anchors[name]
        if 'tile' in step:
            view=step.pop('tile')
            uv=step.pop('at',None)
            if not isinstance(uv,list) or not uv or view not in frames:
                raise ValueError('Supply orthographic tile + at=[[u,v],...]')
            hits=sample(geo,[[view,*point] for point in uv],frames)
            if None in hits:
                raise ValueError('Handle missed the target mesh. Move it inside the silhouette.')
            field={'move':'center','stroke':'points','profile':'center','contour':'anchors'}[step['op']]
            if field in step or 'frame' in step or 'view' in step or (field=='center' and len(hits)!=1):
                raise ValueError('Ambiguous surface handles')
            step[field]=hits[0] if field=='center' else hits
            if field=='anchors':
                step.update(frames[view])
        out.append(step)
    return out


def candidate(obj,geo,d,spec):
    from . import brush28, live, patches23
    editable(obj,d)
    findings=spec.get('findings')
    if not isinstance(findings,list) or not 1<=len(findings)<=3:
        raise ValueError('Give 1 to 3 observed findings before sculpting')
    for f in findings:
        for key in ('region','observed','cause','preserve','check'):
            text(f,key)
    steps=spec.get('steps')
    if not isinstance(steps,list) or not 1<=len(steps)<=12:
        raise ValueError('Batch 1 to 12 bounded steps')
    xyz=geo['v']
    out, report=brush28.solve(xyz,geo['edges'],steps,geo['locked'])
    out=np.ascontiguousarray(out,dtype='f')
    axes={'front':(0,2),'side':(1,2),'top':(0,1),'none':()}[d.get('protect','none')]
    if axes and not np.array_equal(out[:,axes],xyz[:,axes]):
        raise ValueError('Would change protected projection. Lock those axes on every step.')
    moved=(out!=xyz).any(1)
    if not moved.any() or (moved & geo['locked']).any():
        raise ValueError('Empty change or protected vertices')
    ids=np.flatnonzero(moved)
    mm=(out[ids]-xyz[ids]) @ np.asarray(obj.matrix_world.to_3x3()).T
    mm=float(np.linalg.norm(mm,axis=1).max()*1000*bpy.context.scene.unit_settings.scale_length)
    if 'max_mm' in d and mm>d['max_mm']+1e-4:
        raise ValueError('Exceeds max_mm. Reduce strength or offset.')
    patches23.validate(xyz,out,geo['f'],moved)
    region=np.unique(geo['f'][moved[geo['f']].any(1)])
    m=obj.data
    item=dict(name=obj.name,uid=obj.session_uid,mesh=m.session_uid,fields=[],brushes=steps,
              geo=geo,topo=live.topology(m),users=m.users,linked=names(m),
              ids=ids,points=out[ids],keys=tuple(k.name for k in keys(m)),
              guards=(region,[live.digest(live.array(k.data,'co',3)[region]) for k in keys(m)]))
    return out, item, dict(movement_mm=mm,changed=len(ids),solver=report,findings=findings)


def card(obj,xyz,out,d):
    from . import motion28, proof28
    renderer=motion28 if d.get('motion_view') else proof28
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'proof.png'
        picture=renderer.render(obj,xyz,out,d,path)
        return picture,path.read_bytes()


def make_job(obj,geo,d,spec=None):
    start=time.perf_counter()
    job=dict(job=PREFIX+uuid.uuid4().hex[:12],object=obj.name,revision=geo['revision'],
             design=d,state='awaiting_review',brief=d)
    out=None
    if spec:
        out,item,report=candidate(obj,geo,d,spec)
        job.update(targets=[item],state='ready')
        report['next']='Compare before/after. Apply only with confirmed=true and design.verdict stating what improved. Otherwise cancel.'
    else:
        report=inspect(obj,geo,d)
        report['next']='Inspect the proof. Use sculpt_preview with this job, findings and steps. For a clean region, sculpt_review with job and design.verdict.'
    report['audit']=checks(obj,geo,out,d)
    if report['audit']['blockers']:
        job['state']='blocked'
        report['next']='Inspect blockers. No commit available.'
    report['inspect']=report['audit'].get('inspect')
    if d.get('eyes') and report['audit'].get('anatomy')!='nonhuman':
        from . import portrait28
        report['face']=portrait28.describe(obj,geo['v'],out,d)
        report['landmarks']=list(report['face'].get('anchors',{}))
        for k in ('eyes_unavailable','landmarks_unavailable'):
            if k in report['face']:
                report['audit']['warnings'].append(report['face'][k])
    report['picture'],job['image']=card(obj,geo['v'],out,d)
    report['ms']=round(1000*(time.perf_counter()-start),1)
    job['report']=report
    remember(job)
    return job


def validate_design(d):
    if not isinstance(d,dict):
        raise ValueError('Design must be a dictionary')
    unknown=set(d)-REVIEW
    if unknown:
        raise ValueError('Unknown review fields: '+str(sorted(unknown)))
    if d.get('protect','none') not in ('front','side','top','none'):
        raise ValueError('Choose front, side, top or none for protect')
    if d.get('eyes'):
        if (not isinstance(d['eyes'],list) or not all(isinstance(n,str) and n for n in d['eyes'])
                or len(set(d['eyes']))!=2 or len(d['eyes'])!=2):
            raise ValueError('Name two distinct eye meshes')
        d['include']=list(dict.fromkeys(d.get('include',[])+d['eyes']))
    if d.get('character','').casefold()=='leshra':
        d.setdefault('anatomy','nonhuman')
    for key in ('include','locked_groups','against','poses','expressions'):
        if key in d and (not isinstance(d[key],list) or not all(isinstance(n,str) for n in d[key])):
            raise ValueError(key+' must be a list of names')
    if len(d.get('against',[]))>4:
        raise ValueError('At most four garments')


def get_job(data):
    j=JOBS.get(data.get('job'))
    if not j:
        raise ValueError('Unknown or expired Sculpt Review. Request a new sculpt_review.')
    if data.get('object') and j['object']!=data['object']:
        raise ValueError('Job targets a different object')
    return j


def dispatch(data):
    from . import brush28, live
    action=data['action']
    spec=data.get('design') or {}
    detail=data.get('detail',False)
    if action=='sculpt_rules':
        return dict(protocol=1,brush=brush28.schema(),review=sorted(REVIEW),
                    flow='sculpt_review -> sculpt_preview(job, design.findings, design.steps) -> apply(job, confirmed, design.verdict)',
                    findings=['region','observed','cause','preserve','check'],
                    handles='Use landmark=name or tile=front|side with at=[[u,v],...] on orthographic proof; normalized top-left. Targets in same tile.',
                    patch='sculpt_patch with review job and design center, radius, max_pairs. Preview then confirm to make an independent copy.',
                    proof='Use proof with job, design.focus local XYZ, crop [l,t,r,b] or motion_view to examine one proposal again.',
                    sample='[view,u,v] points inside local mesh bounds from top left, fixed front -Y and back +Y',
                    notes='sculpt_note confirmed with character, region, preference, source or forget=id')
    if action=='sculpt_note':
        return notify(data)
    if action=='sculpt_review' and not data.get('job'):
        obj=live.target(data.get('object'))
        d=json.loads(encode(spec))
        validate_design(d)
        if d.get('eyes') and 'forward' not in d:
            from . import portrait
            d['forward']='+Y' if portrait.eye_frame(obj,d)[2]>0 else '-Y'
        geo=snapshot(obj,d)
        # Match both evidence and settings. Do not copy verdicts, patches or edits.
        prev=next((j for j in reversed(JOBS.values()) if 'targets' not in j
                   and j['state'] in ('awaiting_review','reviewed_unchanged')
                   and j['revision']==geo['revision'] and j['design']==d),None)
        if prev:
            if data.get('since')==prev['revision'] and prev['state']=='awaiting_review':
                return dict(present(prev),unchanged=True)
            report=dict(prev['report'],cached=True)
            report.pop('verdict',None)
            j=dict(job=PREFIX+uuid.uuid4().hex[:12],object=obj.name,revision=geo['revision'],
                   design=d,state='awaiting_review',brief=d,report=report,image=prev['image'])
            remember(j)
            return reply(j,detail)
        return reply(make_job(obj,geo,d),detail)
    j=get_job(data)
    if action=='status':
        return present(j,detail)
    if action=='proof' and not spec:
        return reply(j,detail)
    if action=='cancel':
        del JOBS[j['job']]
        return dict(state='cancelled')
    obj=live.target(j['object'])
    if live23.active(obj) or session.stroke_pending():
        return dict(state='busy',job=j['job'],note='Waiting for the mesh to be released')
    d=j['design']
    if action=='rollback':
        if j['state']!='applied' or data.get('confirmed') is not True:
            raise ValueError('Rollback requires an applied preview and confirmation')
        editable(obj,d)
        item=j['targets'][0]
        if len(obj.data.vertices)!=len(item['geo']['v']) or locked(obj,live.geometry(obj.data),d)[item['ids']].any():
            raise ValueError('Artist protection or vertex count changed')
        if not live23.commit(j,True):
            return dict(state='busy',job=j['job'])
        return present(j)
    geo=snapshot(obj,d)
    if geo['revision']!=j['revision']:
        return dict(state='conflict',job=j['job'],next='New sculpt_review required. Keep artist edits and recheck the affected area.')
    if action=='proof' and j['state'] in ('awaiting_review','ready','blocked'):
        # Rerender a detail or motion strip from the same immutable proposal. Keep
        # camera, constraints and picks on the original ticket unchanged.
        if set(spec)-{'views','size','focus','crop','section','wire','motion_view'}:
            raise ValueError('Only framing may change. Request poses and expressions at review time.')
        options=dict(d,**spec)
        if options.get('motion_view') is None:
            options.pop('motion_view',None)
        after_xyz=None
        if 'targets' in j:
            item=j['targets'][0]
            after_xyz=geo['v'].copy()
            after_xyz[item['ids']]=item['points']
        picture,image=card(obj,geo['v'],after_xyz,options)
        return reply(dict(j,image=image,report=dict(j['report'],picture=picture)),detail)
    if action=='sculpt_review' and j['state']=='awaiting_review':
        j['report']['verdict']=text(spec,'verdict')
        j['state']='reviewed_unchanged'
        return present(j)
    if action=='sculpt_preview' and j['state']=='awaiting_review':
        if set(spec)-EDIT:
            raise ValueError('Set protections and views on the initial sculpt_review')
        if not isinstance(spec.get('steps'),list) or len(spec['steps'])>12:
            raise ValueError('Supply at most 12 brush steps')
        spec=dict(spec,steps=resolve_steps(geo,spec['steps'],j['report']))
        return reply(make_job(obj,geo,d,spec),detail)
    if action=='sculpt_patch' and j['state']=='awaiting_review':
        from . import topology28
        editable(obj,d)
        if set(spec)-{'center','radius','max_pairs'}:
            raise ValueError('Patch needs center, radius and optional max_pairs')
        config=dict(spec,protected=np.flatnonzero(geo['locked']).tolist())
        confirmed=data.get('confirmed') is True
        if confirmed and j.get('patch')!=spec:
            raise ValueError('Preview this exact patch before creating a copy')
        signature=topology28.stamp(obj)
        if confirmed and j.get('transfer_stamp')!=signature:
            return dict(state='conflict',next='Preview the patch again. Seams or transfer data changed.')
        result=topology28.patch(obj,config,confirmed)
        if not confirmed:
            j['patch']=dict(spec)
            j['transfer_stamp']=signature
        if result['state']=='applied':
            j['state']='copied'
            after.changed()
        return result
    if action!='apply' or j['state']!='ready' or data.get('confirmed') is not True:
        raise ValueError('Use a reviewed candidate job and confirmed=true to apply')
    editable(obj,d)
    verdict=text(spec,'verdict')
    if not live23.commit(j):
        return dict(state='busy',job=j['job'])
    j['report']['verdict']=verdict
    return dict(present(j),changed=len(j['targets'][0]['ids']),next='Verify final with sculpt_review or request rollback')
