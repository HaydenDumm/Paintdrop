"""Main-thread adapter. Never retain Blender objects across calls or file loads."""
import hashlib
import json
import math
import os
from pathlib import Path
import base64
import tempfile
import time
import uuid

import bpy
import numpy as np

from . import review, clothing, bridge, runner, anatomy, history, materials, follow, studio_watch
from .after import changed as landed

from . import sculpt28, wardrobe21, studio22, live23, workshop24, consistency25, look25, studio26
_jobs = {}
ACTIONS = ['pose_check','rig_copy','review','contour','groom','look','clothing','game_copy','budget','garment','hair','refit','silhouette','windows','select_window','face_grid','face_measure','face_fit','face_eyes','replace','inspect','polish','texture','status','apply','cancel','feedback','preview','stage','regions','rollback','proof','audit','repair','unfollow']
ACTIONS.extend(sculpt28.ACTIONS)
ACTIONS.extend(wardrobe21.ACTIONS)
ACTIONS.extend(studio22.ACTIONS)
ACTIONS.append('live')
ACTIONS.extend(workshop24.ACTIONS)
ACTIONS.extend(consistency25.ACTIONS)
ACTIONS.extend(studio26.ACTIONS)
ACTIONS.extend(['edit','quality','quick','studio','studio_watch','marks','palette'])
number = {'type':'number','minimum':0,'maximum':1}
schema = {'name':'paintdrop','description':
    'Sculpt Review: new builds are drafts. sculpt_review object + design returns image and job. Inspect it. sculpt_preview job + design.findings and steps, compare the picture before apply with job, confirmed and design.verdict. sculpt_rules for protocol. '
    'portrait: one call, design.steps is an ordered list of {op}, seen as one preview and applied as one undo step (apply, job, confirmed; rollback takes back only this). head, eyes, protect="front" and amount 0..1 may stand once beside steps. '
    'marks (view, reference, points) places landmarks in drawing coordinates, match, ear, jaw and lids refine the sculpt, eyes_check measures, mirror, mirror_copy and layers handle face paint, sync (source, target) carries shared anatomy to another persona, clearance (against, poses) tells contact from clipping. Hair locks: hair_crown(empty head), hair_layers(locks,forks,fit,tuck), hair_place, hair_set, hair_drape, hair_grow, hair_freeze, hair_fit_view, hair_bake, hair_list, hair_check, hair_depth, hair_shape, hair_group, hair_temple, hair_settle, hair_save, hair_versions, hair_compare, hair_restore, hair_bald, hair_cover, hair_paint(pictures or palette,shine,iridescence), hair_game(file,budget), layers_check, layers_share, lash_brow, scene_tidy(detail for IDs, remove + backup separately). picture=true returns before and preview. '
    'Sheets, all in design: place_sheets (sheets) puts reference sheets beside the model at its height, sheet_look (sheet, on) shows the model in the sheet\'s own light and colours, compare_sheet (sheet, shown, tune) says how far each material is off, guide (folder, change) writes pictures for an image generator, check_picture (folder, picture, may_change, restore) finds what a new picture changed. '
    'Workshop, all in design, one call each. picture (parts, angles, center+size, pose) returns the image from any side without touching the view. compare (sheet) puts the model beside a reference sheet with width differences. check (parts, poses, show) finds cloth poking through, inside-out faces and leftovers. '
    'bring_back (parts) restores single parts from the session backup. recipe (character, folder, steps) saves a rebuild list, rebuild (character, steps, check, picture) runs it. armor (name, around, bone, pieces) builds plates and bands from the body, slim (body, waist, legs) is a reversible fit underneath. '
    'live: design.steps is an ordered list of {op, object?}. inspect, validate, polish/move/scale (region or center+radius, strength, symmetry, offset XYZ or factor XYZ), material (slot, color RGB, roughness, metallic), translate (offset XYZ). Preview or confirmed=true for one call. '
    'Portrait, design.head names the mesh: face_check measures faults, hair_fit, hair_root, mouth, face_match, improve (up to four passes), contact, game_export, brief, lesson. Jobs land with only apply, job and confirmed. detail=true for full reports. '
    'Wardrobe design actions skin_link, apply_parts, poke, persona_profile, export_persona, review_sheet, garment_kit, accessory_kit, share_item, colour_match, model_versions. '
    'edit region="hands 5% wider" previews. Apply with only action=edit, confirmed and since. quality checks active mesh. palette reads boards, design.reference builds one. marks reads artist drawings, design.id returns curve. quick with region=goal suggests a call. design.task sketch, persona, hair_depth, heels, tilt, drape, face, expression, joints, rig_audit, shirt or lock. studio production bakes a retopology copy. Preview then confirmed with since. '
    'garment and hair build meshes from design. refit clears parts. silhouette fits transparent views using frame. budget counts parts. game_copy stages a static file. inspect gives a revision. polish or texture starts a job. '
    'studio takes body, parts (or design.selected=true), design.recipe or design.anatomy/surface/drape. studio_watch reports or stops optional reviews. '
    'pose_check and rig_copy take body and parts. contour and groom preview before confirmed shape keys. '
    'look adjusts materials. review and since compare strokes. clothing design.mode supports plan, layers, contacts, trim, guard, drape. '
    'clothing links parts to body object. design.mode is link, status, keep or release. thickness_mm is optional. '
    'status, apply and cancel take job. feedback saves accepted settings. preview adds reversible rounding. '
    'regions suggests brush bounds. views projects art. proof returns comparison if requested. rollback restores an applied patch. audit finds mesh defects. stage runs reconstruction.',
    'input_schema':{'type':'object','required':['action'],'properties':{
        'action':{'enum':ACTIONS},'object':{'type':'string'},'job':{'type':'string'},
        'design':{'type':'object'},'evaluated':{'type':'boolean'},'detail':{'type':'boolean'},'brief':{'type':'boolean'},'contact':{'type':'string'},'window':{'type':'integer'},'wait_ms':{'type':'integer','minimum':0,'maximum':15000},
        'slot':{'type':'integer','minimum':0},'since':{'type':'string'},
        'region':{'type':'string'},'strength':number,'relief':number,
        'center':{'type':'array','items':{'type':'number'},'minItems':3,'maxItems':3},
        'radius':{'type':'number','exclusiveMinimum':0},
        'reference':{'type':'string'},'crop':{'type':'array','items':number,'minItems':4,'maxItems':4,
            'description':'Reference swatch left,top,right,bottom fractions'},
        'stage':{'enum':['brief','guide','reconstruct','style','widths','check','sizes']},
        'weave':{'type':'boolean','description':'Add fine fabric relief to an existing normal map'},
        'views':{'type':'array','minItems':1,'maxItems':4,'items':{'type':'object',
            'required':['reference','crop','view'],'properties':{
                'visible':{'type':'array','items':number,'minItems':4,'maxItems':4},
                'frame':{'type':'array','items':{'type':'number'},'minItems':4,'maxItems':4},
                'reference':{'type':'string'},'view':{'enum':['front','back','left','right']},
                'crop':{'type':'array','items':number,'minItems':4,'maxItems':4}}}},
        'fabric':{'enum':['auto','denim','canvas','knit','satin','leather','metal','skin','hair','plain']},
        'follow':{'type':'boolean','description':'Offer fresh projection after sculpt changes'},
        'style':{'type':'string'},'maps':{'type':'boolean'},'symmetry':{'type':'boolean'},
        'symmetry_plane':{'type':'number'},'proof':{'enum':['front','back','left','right','three']},
        'zoom':{'type':'number'},'face':{'type':'object'},'trace':{'type':'string'},
        'features':{'type':'array','items':{'type':'string'}},'expression':{'type':'object'},
        'eyes':{'type':'object'},'confirmed':{'type':'boolean'},'parts':{'type':'array','items':{'type':'string'}},
        'distance':{'type':'number','exclusiveMinimum':0},'hint':{'type':'string'},
        'note':{'type':'string','maxLength':240}}}}


def digest(*arrays):
    h = hashlib.blake2b(digest_size=12)
    for a in arrays:
        h.update(np.ascontiguousarray(a))
    return h.hexdigest()


def target(name):
    obj = bpy.context.scene.objects.get(name) if name else bpy.context.active_object
    if not obj or obj.type!='MESH':
        raise ValueError('Select a mesh')
    if obj.mode=='SCULPT' and getattr(obj,'use_dynamic_topology_sculpting',False):
        raise ValueError('Finish dynamic topology before taking a mesh snapshot')
    if obj.mode not in ('OBJECT','SCULPT') or obj.is_evaluated:
        raise ValueError('Use Object or Sculpt mode')
    return obj


def array(items, field, size, dtype='f'):
    a = np.empty(len(items)*size,dtype)
    items.foreach_get(field,a)
    return a.reshape(-1,size)


def topology(mesh):
    # Quad tessellation can change after a sculpt without changing any binding.
    return digest(array(mesh.loops,'vertex_index',1,'i'),array(mesh.polygons,'loop_start',1,'i'))


def geometry(mesh):
    v = array(mesh.vertices,'co',3)
    f = array(mesh.loop_triangles,'vertices',3,'i')
    if not len(f) or not np.isfinite(v).all():
        raise ValueError('Expected a finite surface')
    mask = mesh.attributes.get('.sculpt_mask')
    return dict(v=v,f=f,mask=array(mask.data,'value',1).ravel() if mask else np.zeros(len(v),'f'))


def images(mat):
    if not mat or not mat.use_nodes:
        raise ValueError('Use a material with a linked base color image')
    bs = next((n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED' and n.outputs[0].is_linked),None)
    def source(node,key):
        if node and node.inputs[key].is_linked:
            return node.inputs[key].links[0].from_node
    base = source(bs,'Base Color')
    if not base or base.type!='TEX_IMAGE' or not base.image or base.image.colorspace_settings.name!='sRGB':
        raise ValueError('Expected an sRGB image connected directly to Principled Base Color')
    out = {'color':base}
    normal = source(bs,'Normal')
    n = source(normal,'Color') if normal and normal.type=='NORMAL_MAP' else None
    if n and n.type=='TEX_IMAGE' and n.image and n.image.colorspace_settings.name=='Non-Color':
        out['normal'] = n
    return out


def mapping(mesh,slot,spatial=False):
    layer = mesh.uv_layers.active
    if not layer or not 0<=slot<len(mesh.materials):
        raise ValueError('Select a UV-mapped material')
    uv = array(layer.data,'uv',2)[array(mesh.loop_triangles,'loops',3,'i')]
    sel = array(mesh.loop_triangles,'material_index',1,'i').ravel()==slot
    if not sel.any() or not np.isfinite(uv).all() or uv.min() < -.001 or uv.max() > 1.001:
        raise ValueError('Single 0-1 UV tile required')
    data = dict(uv=uv[sel],other=uv[~sel])
    if spatial:
        data['v'] = array(mesh.vertices,'co',3)
        data['all_f'] = array(mesh.loop_triangles,'vertices',3,'i')
        data['f'] = data['all_f'][sel]
        if not np.isfinite(data['v']).all():
            raise ValueError('Invalid vertices')
    return data


def regions(obj):
    geo = geometry(obj.data)
    groups = {}
    names = {g.index:g.name for g in obj.vertex_groups}
    if names:
        for v in obj.data.vertices:
            for g in v.groups:
                if g.weight>=.25 and g.group in names:
                    groups.setdefault(names[g.group],[]).append(v.index)
    return anatomy.classify(geo['v'],geo['f'],obj.name,groups)


def texture_revision(data):
    return digest(*(data[k] for k in sorted(data)))


def pixels(image):
    w,h = image.size
    if image.source not in ('FILE','GENERATED') or not 0<w*h<=4096**2 or image.is_float:
        raise ValueError('Use a byte image up to 16 megapixels')
    a = np.empty((h,w,4),'f')
    image.pixels.foreach_get(a.ravel())
    return a


def auxiliary(mat):
    return [(n.name,n.image.session_uid,digest(pixels(n.image))) for n in mat.node_tree.nodes
            if n.type=='TEX_IMAGE' and n.image and n.get('pd_map') in ('roughness','ao','wear','glow')]


def memory():
    path = bridge.INFO_FILE.parent/'preferences.json'
    return path, json.loads(path.read_text('utf8')) if path.exists() else {}


def forget(key):
    if key==follow.key:
        follow.stop()
    job = _jobs.pop(key)
    proc = job.get('proc')
    if proc:
        proc.cancel()
    job['tmp'].cleanup()


@bpy.app.handlers.persistent
def close(*args):
    wardrobe21.jobs21.close()
    studio22.jobs22.close()
    studio_watch.stop()
    review._seen.clear()
    follow.stop()
    runner.stop()
    live23.close()
    sculpt28.close()
    history._seen.clear()
    for key in list(_jobs):
        forget(key)


def submit(obj, config, key=None, retries=0, source=None):
    if key and any(k!=key and j['proc'].poll() is None for k,j in _jobs.items()):
        return dict(job=key,state='busy')
    if key and (_jobs[key]['path']/'base-color.npy').exists():
        source = _jobs[key]['path']
    if not retries and source is None and not config['action'].startswith('face_') and config['action'] not in ('replace','audit','garment','hair','refit','silhouette','game_copy','rig_copy','pose_check','studio'):
        for token,job in _jobs.items():
            if (job['uid']==obj.session_uid and job['mesh']==obj.data.session_uid
                    and job['options']==config and not job.get('applied')
                    and job['proc'].poll() in (None,0)):
                return dict(status(token),reused=True)
    if any(j['proc'].poll() is None for j in _jobs.values()):
        raise ValueError('A worker is busy. Finish or cancel it first.')
    if not key and len(_jobs)>=4:
        forget(next(k for k,j in _jobs.items() if j['path']!=source and k!=follow.key))
    key = key or uuid.uuid4().hex[:10]
    tmp = tempfile.TemporaryDirectory(prefix='paintdrop-',ignore_cleanup_errors=True)
    path = Path(tmp.name)
    mesh = obj.data
    if len(mesh.vertices)>650000 or len(mesh.loop_triangles)>1000000:
        raise ValueError('Isolate the part first. Live limit is 650k vertices and 1M triangles.')
    action = config['action']
    job = dict(tmp=tmp, path=path, name=obj.name, uid=obj.session_uid, mesh=mesh.session_uid,
               options=config, retries=retries, start=time.monotonic())
    if action=='texture':
        slot = config['slot']
        data = mapping(mesh,slot,job['options'].get('maps') or job['options'].get('views'))
        if obj.material_slots[slot].link!='DATA':
            raise ValueError('Select a mesh-linked material')
        mat = mesh.materials[slot]
        if not mat:
            raise ValueError('Empty material')
        job['material'] = mat.session_uid
        job['mat_name'] = mat.name
        if config.get('maps'):
            job['aux'] = auxiliary(mat)
        job['maps'] = {}
        for name,node in images(mat).items():
            value = pixels(node.image)
            if name=='color':
                job['size'] = value.shape[:2]
            elif job['size']!=value.shape[:2]:
                raise ValueError('Normal size must match base color')
            job['maps'][name] = (node.image.session_uid,digest(value))
            np.save(path/(name+'.npy'),value)
        job['revision'] = texture_revision(data)
        job['layout'] = digest(data['uv'],data['other'])
        if source:
            follow.baseline(source,path)
    elif action=='studio':
        # The isolated worker receives a complete Blender snapshot. Avoid a
        # second Python copy of this mesh and its triangles on every refresh.
        data={}
    else:
        data = geometry(mesh)
        job['revision'] = topology(mesh) if action in ('face_fit','refit','silhouette') else digest(data['f'])
    if action in ('rig_copy','pose_check','studio'):
        from . import rig_review
        rig_review.snapshot(obj,job)
    if action=='game_copy':
        from . import wardrobe
        wardrobe.bake_snapshot(obj,job)
    if action in ('garment','hair','refit','silhouette'):
        from . import wardrobe
        wardrobe.snapshot(obj,job,data)
    if action=='audit':
        from . import faults
        faults.collect(obj,config,data)
    if action in ('replace','face_eyes'):
        from . import parts
        parts.snapshot(obj,job)
    if action in ('face_measure','face_fit') and 'slot' in config:
        data['skin_faces'] = array(mesh.loop_triangles,'material_index',1,'i').ravel()==config['slot']
    if action in ('face_measure','face_fit') and mesh.uv_layers.active:
        try:
            im = images(mesh.materials[config.get('slot',0)])['color'].image
        except (ValueError,IndexError):
            pass
        else:
            data['paint'] = pixels(im)
            data['uv'] = array(mesh.uv_layers.active.data,'uv',2)[array(mesh.loop_triangles,'loops',3,'i')]
    np.savez(path/'input.npz',**data)
    (path/'options.json').write_text(json.dumps(config,allow_nan=False))
    # The worker never opens the user's file or imports project scripts.
    if key in _jobs:
        forget(key)
    job['proc'] = runner.launch(path,isolated=True) if action in ('rig_copy','pose_check','studio') else runner.launch(path)
    _jobs[key] = job
    return dict(job=key,state='rebasing' if retries else 'running',object=obj.name)


def status(key):
    job = _jobs[key]
    code = job['proc'].poll()
    path = job['path']
    if code is None:
        return dict(job=key,state='running')
    if code or not (path/'result.json').exists():
        return dict(job=key,state='failed',error=job['proc'].error)
    result = json.loads((path/'result.json').read_text())
    if job.get('reverted'):
        return dict(job=key,state='reverted')
    for field in ('refresh','paused'):
        if field in job:
            result[field] = job[field]
    if follow.key==key:
        result['following'] = True
    return dict(job=key,state='applied' if job.get('applied') else 'ready',warm=job['proc'].warm,**result)


def busy():
    return any(op.bl_idname.startswith(('SCULPT_OT_brush','TRANSFORM_OT','PAINT_OT','PAINTDROP_OT_draw_note','PAINTDROP_OT_mark_reference','PAINTDROP_OT_hair_place','PAINTDROP_OT_hair_style','PAINTDROP_OT_hair_wind'))
               for win in bpy.context.window_manager.windows for op in getattr(win,'modal_operators',()))


def apply(key,rollback=False):
    result = status(key)
    if result['state']!='ready' and not rollback:
        return result
    job = _jobs[key]
    obj = target(job['name'])
    mesh = obj.data
    if (obj.session_uid,mesh.session_uid)!=(job['uid'],job['mesh']):
        raise ValueError('Target replaced. Start a new job.')
    if not clothing.single_source(obj) or mesh.library or obj.library:
        raise ValueError('Make this mesh local and single-user first')
    if busy():
        return dict(job=key,state='busy')
    action = job['options']['action']
    if action=='face_fit' and not rollback and any('reversed normals' in x for x in result.get('warnings',[])):
        raise ValueError('Reduce fit strength before applying inverted triangles')
    if action in ('face_measure','face_grid','audit','game_copy','rig_copy','pose_check','studio'):
        raise ValueError('Read-only job')
    if bpy.context.mode=='SCULPT' and (action!='polish' or live23.active(obj)):
        return dict(job=key,state='waiting',reason='Target is in use')
    if action in ('garment','hair'):
        from . import wardrobe
        return wardrobe.commit(obj,job,result,rollback)
    if action in ('face_eyes','replace'):
        from . import parts
        return parts.commit(obj,job,rollback)
    if rollback:
        reverted = history.rollback(obj,job,geometry,digest,images,pixels)
        if follow.key==key:
            follow.stop()
        landed()
        return reverted
    options = job['options']
    path = job['path']
    def rebase():
        if job['retries']>=2:
            return dict(job=key,state='paused',reason='Source still changing. Restart when stable.')
        return submit(obj,options,key,job['retries']+1)
    if options['action']=='texture':
        slot = options['slot']
        data = mapping(mesh,slot,job['options'].get('maps') or job['options'].get('views'))
        mat = mesh.materials[slot]
        if obj.material_slots[slot].link!='DATA' or not mat or mat.session_uid!=job['material']:
            raise ValueError('Material replaced. Start a new job.')
        if texture_revision(data)!=job['revision']:
            return rebase()
        maps = images(mat)
        if set(maps)!=set(job['maps']):
            return rebase()
        if any(node.image.session_uid!=job['maps'][name][0] for name,node in maps.items()):
            return rebase()
        if options.get('maps') and job['aux']!=auxiliary(mat):
            raise ValueError('An auxiliary map changed. Kept your paint.')
        history.checkpoint(key,job)
        copy,kept = materials.install(mat,job,images,pixels,digest)
        job['installed'] = copy.session_uid
        job['painted'] = history.material_key(copy,digest,pixels)
        mesh.materials[slot] = copy
        result['protected_texels'] = kept
        if options.get('follow') and not kept:
            follow.track(key)
            result['following'] = True
    else:
        if obj.mode!='OBJECT':
            return dict(job=key,state='waiting',reason='Object mode needed to commit. Sculpt preserved.')
        if mesh.shape_keys:
            raise ValueError('Bake or isolate shape keys before polishing')
        now = geometry(mesh)
        if (topology(mesh) if action in ('face_fit','refit','silhouette') else digest(now['f']))!=job['revision']:
            if action in ('refit','silhouette'):
                raise ValueError('Topology changed. Recheck the fit with current geometry.')
            if action=='face_fit':
                raise ValueError('Topology changed. Check vertex bindings first.')
            return rebase()
        with np.load(path/'input.npz') as old:
            before = old['v']
            if before.shape!=now['v'].shape:
                return rebase()
            changed = (now['v']!=before).any(1)|(now['mask']!=old['mask'])
        delta = np.load(path/'delta.npy')
        # Recompute on current geometry if an edit enters the correction or its one-ring.
        f = now['f']
        touching = f[changed[f].any(1)]
        if action in ('silhouette','refit'):
            from . import wardrobe
            wardrobe.snapshot(obj,job,now)
        if action in ('silhouette','refit') and changed.any():
            raise ValueError('Sculpt changed. Recheck fit from current geometry.')
        if action=='face_fit' and np.any(delta[changed]):
            return dict(job=key,state='paused',reason='Artist edit overlaps face correction. Recheck trace before restarting.')
        if action!='face_fit' and np.any(delta[touching]):
            return rebase()
        ids = np.flatnonzero(np.any(delta!=0,axis=1))
        after = now['v'][ids]+delta[ids]
        if len(ids) and len(touching):
            # A moved separate shell may have entered the brush without sharing edges.
            corners = now['v'][touching]
            swept = np.concatenate([now['v'][ids],after])
            near = (corners.max(1)>=swept.min(0))&(corners.min(1)<=swept.max(0))
            if near.all(1).any():
                if action!='face_fit':
                    return rebase()
                # A single bounding box around both eyes and the jaw encloses
                # unrelated edits. Test individual swept triangles instead.
                adjacent = np.unique(touching)
                moving = f[np.any(delta[f]!=0,axis=(1,2)) & ~np.isin(f,adjacent).any(1)]
                def normals(q):
                    return np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
                if (np.sum(normals(corners)*normals(corners+delta[touching]),axis=1)<=0).any():
                    return dict(state='paused',reason='Sculpt would flip a face. Recheck landmarks.')
                if len(moving)>0:
                    from mathutils.bvhtree import BVHTree
                    coords = (now['v']+delta).tolist()
                    artist = BVHTree.FromPolygons(coords,touching.tolist(),all_triangles=True)
                    proposal = BVHTree.FromPolygons(coords,moving.tolist(),all_triangles=True)
                    if artist.overlap(proposal):
                        return dict(state='paused',reason='Sculpt intersects correction. Recheck landmarks.')
        history.checkpoint(key,job,ids,now['v'][ids],after)
        # Sparse brush edits avoid writing unrelated geometry.
        if len(ids)<1200 or (action=='polish' and len(ids)<len(mesh.vertices)):
            for i,point in zip(ids,after):
                mesh.vertices[int(i)].co = point
        else:
            now['v'][ids] = after
            mesh.vertices.foreach_set('co',now['v'].ravel())
        mesh.update()
        result['preserved'] = int(changed.sum())
    job['applied'] = True
    landed()
    result['state'] = 'applied'
    return result

def feedback(key, note):
    job = _jobs[key]
    if not job.get('applied') or job.get('rated') or job.get('reverted'):
        raise ValueError('Rate an applied job once')
    cfg = job['options']
    path,db = memory()
    if 'scope' not in cfg:
        raise ValueError('This job has no learnable settings')
    item = db.setdefault(cfg['scope'],{})
    if cfg['action'] in ('garment','hair'):
        from . import wardrobe
        item['design']=wardrobe.learn(job)
    strength = cfg['strength']
    if cfg['action']=='texture' and cfg.get('design'):
        item['design']={k:v for k,v in cfg['design'].items() if k in ('wear','paint','roughness','hem_px')}
    if cfg['action'] in ('polish','silhouette','refit'):
        # Project the artist's subsequent correction onto the original brush pass.
        obj = target(job['name'])
        current = geometry(obj.data)
        if (obj.session_uid!=job['uid'] or obj.data.session_uid!=job['mesh']
                or (digest(current['f']) if cfg['action']=='polish' else topology(obj.data))!=job['revision']):
            raise ValueError('Cannot compare a replaced mesh')
        delta = np.load(job['path']/'delta.npy')
        with np.load(job['path']/'input.npz') as old:
            if cfg['action']=='polish':
                item['learned'] = anatomy.learn(old['v'],old['f'],old['v']+delta,current['v'],cfg)
            elif not np.any(delta):
                raise ValueError('No displacement to learn from')
            scale = ((current['v']-old['v'])*delta).sum()/max(float((delta*delta).sum()),1e-16)
        strength = float(np.clip(strength*scale,.05,1))
    count = item.get('count',0)
    for name,value in [('strength',strength),('relief',cfg['relief'])]:
        item[name] = round((item.get(name,0)*min(4,count)+value)/(min(4,count)+1),4)
    item['count'] = count+1
    if note:
        item['note'] = note[:240]
    path.parent.mkdir(exist_ok=True,parents=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(db,indent=2),encoding='utf8')
    temp.replace(path)
    job['rated'] = True
    return item


def dispatch(data):
    if data['action'] in sculpt28.ACTIONS or str(data.get('job','')).startswith(sculpt28.PREFIX):
        return sculpt28.dispatch(data)
    if data['action'] in ('export_persona','game_export') and look25.is_on(bpy.context.scene.objects):
        raise ValueError('The sheet look is still on, so an export would carry its materials. First: sheet_look with on=false')
    if data['action']=='live' or str(data.get('job','')).startswith('ls-'):
        return live23.dispatch(data)
    if data['action'] in studio26.ACTIONS or str(data.get('job','')).startswith('pt26-'):
        return studio26.dispatch(data)
    if data['action'] in workshop24.ACTIONS:
        return workshop24.dispatch(data)
    if data['action'] in consistency25.ACTIONS:
        return consistency25.dispatch(data)
    if studio22.handles(data):
        return studio22.dispatch(data)
    if (data['action'] in wardrobe21.ACTIONS or
        (data['action']=='clothing' and (data.get('design') or {}).get('mode')=='skin_link') or
        (data['action'] in ('apply','status','cancel') and str(data.get('job')).startswith('wd-'))):
        return wardrobe21.dispatch(data)
    action = data['action']
    key = data.get('job')
    if action in ('status','apply','feedback','cancel','rollback','proof') and key not in _jobs:
        raise ValueError('Unknown or expired job')
    if action=='palette':
        from . import swatches
        opts=data.get('design') or {}
        if opts.get('reference') and busy():return dict(state='busy')
        return dict(palette=swatches.build(opts))
    if action=='marks':
        from . import markup
        return markup.report(data)
    if action=='studio_watch':
        return studio_watch.stop() if data.get('design',{}).get('mode')=='stop' else studio_watch.info()
    if action=='unfollow':
        follow.stop()
        return {'state':'stopped'}
    if action=='cancel':
        forget(key)
        return {'state':'cancelled'}
    if action=='status':
        result=status(key)
        if not data.get('brief') or result['state']!='ready' or _jobs[key]['options']['action']!='studio':
            return result
        # Keep every warning and handoff path. Large numeric reports remain
        # available through ordinary status, without running another job.
        short={k:v for k,v in result.items() if k not in ('iou','contacts','warm','note','next','original','focus')}
        if result.get('next'):short['next']=result['next']
        if result.get('iou'):short['overlap']=[row[-1] for row in result['iou']]
        groups=result.get('contacts')
        if isinstance(groups,dict) and 'before' in groups and 'after' in groups:
            short['contacts']=[sum(groups[k]) for k in ('before','after')]
        elif groups is not None:short['contacts']=groups
        return short
    if action in ('apply','rollback'):
        return apply(key,action=='rollback')
    if action=='proof':
        focus=data.get('design',{}).get('focus')
        path = _jobs[key]['path']/('proof.png' if focus is None else f'focus-{int(focus)}.png')
        if status(key)['state'] not in ('ready','applied') or not path.exists():
            raise ValueError('Request proof when submitting, then wait until ready.')
        return dict(type='image',media_type='image/png',data=base64.b64encode(path.read_bytes()).decode(),
                    note=('Reference, proposed, overlay' if focus is not None else 'Reference, before, after, overlay') if _jobs[key]['options']['action']=='studio' else 'Sheet, model, overlay' if _jobs[key]['options']['action'].startswith('face_') else 'Left original, right proposed. Mesh clay or UV color comparison.')
    if action=='feedback':
        if _jobs[key]['options']['action']=='studio':
            from . import studio
            return studio.approve(_jobs[key],status(key),memory,data.get('confirmed') is True)
        return feedback(key,data.get('note',''))
    if action=='stage':
        from .sculpt import ui
        stage = data['stage']
        if stage not in schema['input_schema']['properties']['stage']['enum']:
            raise ValueError('Unsupported stage')
        if bpy.context.mode!='OBJECT':
            raise ValueError('Open a character project in Object mode')
        with bpy.context.temp_override(window=bpy.context.window_manager.windows[0]):
            if 'FINISHED' not in bpy.ops.dotsculpt.run(what=stage):
                raise ValueError('Stage did not start')
        review = stage=='reconstruct' and not (data.get('design') or {}).get('draft_only')
        return dict(started=stage, **({'next':'Awaiting visual review after import. Use sculpt_review on the draft.'} if review else {}))
    if action=='edit':
        from . import copilot20
        if busy() or bpy.context.mode!='OBJECT':
            return dict(state='busy',note='Finish the stroke in Object Mode')
        if data.get('confirmed') is True and bpy.ops.ed.undo_push.poll():
            bpy.ops.ed.undo_push(message='Before Paintdrop edit')
        result=copilot20.edit(data)
        if result.get('state')=='applied':
            if bpy.ops.ed.undo_push.poll():bpy.ops.ed.undo_push(message='Paintdrop edit')
            landed()
        return result
    obj = target(data.get('object'))
    if action=='quality' or (action=='quick' and (data.get('design') or {}).get('task')=='quality'):
        from . import inspector20
        if busy():return dict(state='busy',note='Finish the stroke first')
        if data.get('confirmed') is True and (data.get('region') or data.get('design',{}).get('repair_copy')):
            out=wardrobe21.change(lambda:inspector20.review(obj,data))
            return out.get('result',out)
        return inspector20.review(obj,data)
    if action=='quick':
        from . import quick
        if busy() or bpy.context.mode!='OBJECT':
            return dict(state='busy',note='Finish the stroke in Object Mode')
        writing=data.get('confirmed') is True and data.get('design',{}).get('task') in quick.TASKS
        if writing and bpy.ops.ed.undo_push.poll():
            bpy.ops.ed.undo_push(message='Before Paintdrop character edit')
        result=quick.run(obj,data)
        if writing and result.get('state')=='applied':
            if bpy.ops.ed.undo_push.poll():
                bpy.ops.ed.undo_push(message='Paintdrop character edit')
            landed()
        return result
    if action in ('rig_copy','pose_check','studio'):
        if busy() or bpy.context.mode!='OBJECT':
            raise ValueError('Finish editing before taking a rig snapshot')
        if action=='studio':
            from . import studio
            data=studio.prepare(data,memory)
            if data['design'].get('watch'):
                if not data['design'].get('views'):
                    raise ValueError('Watch requires reference views')
                config=dict(data,object=obj.name)
                result=submit(obj,config)
                studio_watch.start(config,result['job'])
                return dict(result,watching=True)
        return submit(obj,dict(data,object=obj.name))
    if action=='review':
        if bpy.context.mode!='OBJECT' or busy():
            raise ValueError('Finish the stroke in Object mode before comparing edits')
        return review.review(obj,data,memory)
    if action in ('contour','groom','look'):
        from . import forms, looks
        if bpy.context.mode!='OBJECT' or busy() or not clothing.single_source(obj):
            raise ValueError('Finish editing a single-source object before refinement')
        clothing._mesh(obj.name)
        cfg=dict(data)
        spec=cfg.setdefault('design',{})
        if cfg.get('hint'):
            hint=next((r for r in regions(obj) if r['region']==cfg['hint']),None)
            if not hint:
                raise ValueError('Choose an available region')
            cfg.update(center=hint['center'],radius=hint['radius'])
        preview=not cfg.get('confirmed')
        if action=='look' and preview:
            return dict(state='confirmation',note='Copies the current material for a non-destructive variant')
        if not preview and bpy.ops.ed.undo_push.poll():
            bpy.ops.ed.undo_push(message='Before Paintdrop refinement')
        if action=='look':
            result=looks.apply(obj,cfg)
        elif action=='contour' and spec.get('mode')=='replay':
            result=review.replay(obj,cfg,memory)
        else:
            result=forms.run(obj,cfg)
        if result.get('state') in ('painted','shaped'):
            if len(obj.data.vertices)<=150000:
                result['since']=review.capture(obj,cfg)
            if bpy.ops.ed.undo_push.poll():
                bpy.ops.ed.undo_push(message='Paintdrop refinement')
            landed()
        return result
    if action == 'clothing':
        if busy():
            return dict(state='busy')
        if data.get('design', {}).get('mode') in ('status','plan','contacts'):
            return clothing.run(obj, data)
        if bpy.ops.ed.undo_push.poll():
            bpy.ops.ed.undo_push(message='Before clothing fit')
        result = clothing.run(obj, data)
        if bpy.ops.ed.undo_push.poll():
            bpy.ops.ed.undo_push(message='Paintdrop clothing fit')
        landed()
        return result
    mesh = obj.data
    if action in ('replace','game_copy'):
        return submit(obj,dict(data,object=obj.name))
    if action.startswith('face_'):
        cfg = dict(data)
        trace = cfg.get('trace')
        if trace:
            path = Path(bpy.path.abspath(trace)).resolve()
            if path.suffix.lower()!='.json':
                raise ValueError('Use a project JSON trace')
            if 'face' in cfg:
                path.parent.mkdir(parents=True,exist_ok=True)
                with path.open('x',encoding='utf8') as stream:
                    json.dump(cfg['face'],stream,allow_nan=False)
            cfg['face'] = json.loads(path.read_text(encoding='utf-8-sig'))
            for view in ('front','side','three','costume'):
                value = cfg['face'].get(view,{})
                if value.get('image'):
                    value['image'] = str((path.parent/value['image']).resolve())
        if 'face' not in cfg:
            raise ValueError('Supply face or trace path')
        front=cfg['face'].get('front',{})
        if front.get('landmark_file'):
            from .landmarks import read
            location=front['landmark_file']
            source=(path.parent/location) if trace else bpy.path.abspath(location)
            cfg['face']=dict(cfg['face'],front=dict(front,landmarker=read(source)))
        if action=='face_eyes' and not cfg.get('confirmed'):
            return dict(state='confirmation',warning='Cuts openings in the head and changes topology. Review traces before confirming.')
        return submit(obj,cfg)
    if action=='regions':
        return dict(object=obj.name,regions=regions(obj))
    if action=='audit' and data.get('detail'):
        return submit(obj,dict(data,object=obj.name))
    if action in ('audit','repair'):
        from . import seams
        result = seams.run(obj,data)
        if result.get('state')=='applied':
            landed()
        return result
    if data.get('hint'):
        hint = next((h for h in regions(obj) if h['region']==data['hint']),None)
        if not hint or action!='polish':
            raise ValueError('Select a listed polish region')
        data = dict(data,center=hint['center'],radius=hint['radius'],region=hint['region'])
    scope = str(data.get('region') or obj.name)[:80]
    _,db = memory()
    if action=='budget':
        from . import wardrobe
        return wardrobe.budget(obj,data)
    if action in ('garment','hair'):
        from . import wardrobe
        return submit(obj,wardrobe.prepare(obj,data,scope,db))
    if action=='inspect':
        from .sculpt import ui
        geo = geometry(mesh)
        if mesh.shape_keys and not obj.show_only_shape_key and mesh.shape_keys.use_relative:
            geo['v']=review.active(obj).astype('f')
        slots = [(m.name,m.session_uid) if m else None for m in mesh.materials]
        meta = (obj.session_uid,mesh.session_uid,digest(geo['f']),len(geo['v']),slots,obj.mode,scope,db)
        rev = digest(geo['v'],geo['mask'],np.frombuffer(repr(meta).encode(),dtype='u1'))
        if rev==data.get('since'):
            return dict(mesh='unchanged',revision=rev)
        diff = history.changes(obj,geo,rev,data.get('since'),meta)
        if diff is not None:
            return diff
        return dict(object=obj.name,mode=obj.mode,revision=rev,vertices=len(mesh.vertices),dependents=review.linked(obj),
                    triangles=len(geo['f']),slots=[m.name if m else None for m in mesh.materials][:12],
                    stage=ui.JOB.what if ui.JOB else None,
                    preferences={k:db[k+':'+scope] for k in ('polish','texture') if k+':'+scope in db})
    if action=='preview':
        if obj.mode!='OBJECT':
            raise ValueError('Use Object mode for modifiers')
        if len(mesh.loops)>750000:
            raise ValueError('Preview too dense for automatic subdivision')
        existing = next((m for m in obj.modifiers if m.type in ('SUBSURF','MULTIRES')),None)
        if existing:
            return dict(existing=existing.name)
        mod = obj.modifiers.new('Paintdrop rounded preview','SUBSURF')
        mod.levels = 2 if len(mesh.loops)<60000 else 1
        mod.show_render = False
        mod.show_only_control_edges = True
        landed()
        return dict(viewport_levels=mod.levels,base_preserved=True)
    if action not in ('polish','texture','silhouette','refit'):
        raise ValueError('Unknown action')
    cfg = dict(data,scope=action+':'+scope,object=obj.name)
    prefs = db.get(cfg['scope'],{})
    cfg['learned'] = prefs.get('learned',{})
    if 'symmetry_plane' in cfg and not math.isfinite(cfg['symmetry_plane']):
        raise ValueError('Invalid mirror plane')
    for k,default in [('strength',.52),('relief',.6)]:
        value = float(data.get(k,prefs.get(k,default)))
        if not 0<=value<=1:
            raise ValueError('Expected strength and relief between 0 and 1')
        cfg[k] = value
    if ('center' in cfg)!=('radius' in cfg):
        raise ValueError('Specify both center and radius')
    if 'center' in cfg and (len(cfg['center'])!=3 or not all(map(math.isfinite,cfg['center'])) or not cfg.get('radius',0)>0):
        raise ValueError('Use a local XYZ center and positive radius')
    if action=='refit':
        cfg.setdefault('design',{})
        if not cfg.get('parts'):
            raise ValueError('Name the inner layer meshes in parts')
        cfg['inward']=sum(abs(m.thickness)*.5*(1-np.sign(m.thickness)*m.offset)
                          for m in obj.modifiers if m.type=='SOLIDIFY' and m.show_viewport)
    if action=='silhouette':
        cfg.setdefault('design',{})
        if not cfg.get('views') or not all(len(v.get('frame',[]))==4 for v in cfg['views']):
            raise ValueError('Supply calibrated transparent views')
        cfg['views']=[dict(v,reference=str(Path(bpy.path.abspath(v['reference'])).resolve())) for v in cfg['views']]
    if action=='texture':
        if 'design' in cfg:
            cfg['design']=dict(prefs.get('design',{}),**cfg['design'])
        if cfg.get('design'):
            cfg['maps']=True
        cfg.setdefault('slot',obj.active_material_index)
        slot = cfg['slot']
        if not 0<=slot<len(mesh.materials):
            raise ValueError('Choose a valid material')
        mat = mesh.materials[slot]
        bs = materials.shader(mat)
        if not bs:
            raise ValueError('Select a Principled material')
        if cfg.get('follow'):
            if not (cfg.get('views') or cfg.get('maps')):
                raise ValueError('Follow requires projected views or geometry maps')
            if np.prod(images(mat)['color'].image.size)>2048**2 or len(mesh.vertices)>200000:
                raise ValueError('Follow currently supports up to 2K maps and 200k vertices')
        cfg['default_roughness'] = float(bs.inputs['Roughness'].default_value)
        cfg['labels'] = [scope,mat.name,obj.name]
        if not cfg.get('style'):
            from . import profile
            if __package__ in bpy.context.preferences.addons:
                style = profile.current().get('style_skill')
                if style:
                    cfg['style'] = str(profile.resolve(style))
        if cfg.get('style'):
            cfg['style'] = str(Path(bpy.path.abspath(cfg['style'])).resolve())
        def source(item):
            ref = Path(bpy.path.abspath(item['reference']))
            if not ref.is_file() or ref.suffix.lower() not in ('.png','.jpg','.jpeg','.webp','.bmp','.tif','.tiff'):
                raise ValueError('Choose a local reference image')
            x,y,u,v = item['crop']
            if not (0<=x<u<=1 and 0<=y<v<=1):
                raise ValueError('Use normalized left,top,right,bottom')
            return dict(item,reference=str(ref.resolve()),stamp=ref.stat().st_mtime_ns)
        if cfg.get('reference'):
            cfg = source(cfg)
        if 'views' in cfg:
            views = cfg['views']
            directions = {v['view'] for v in views}
            if not 1<=len(views)<=4 or len(views)!=len(directions) or not directions<={'front','back','left','right'}:
                raise ValueError('Choose one to four unique views')
            cfg['views'] = [source(item) for item in views]
    return submit(obj,cfg)


def call(data):
    result = dispatch(data)
    if data.get('action') in ('apply','rollback','preview','repair','stage','feedback'):
        result['file'] = bpy.data.filepath or '<unsaved>'
    if result.get('type')=='image':
        return result
    return json.dumps(result,separators=(',',':'),ensure_ascii=data.get('action') not in workshop24.ACTIONS+consistency25.ACTIONS+studio26.ACTIONS)
