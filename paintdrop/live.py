"""Main-thread adapter. Never retain Blender objects across calls or file loads."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
import uuid

import bpy
import numpy as np

from . import bridge

_jobs = {}
ACTIONS = ['inspect','polish','texture','status','apply','cancel','feedback','preview','stage']
number = {'type':'number','minimum':0,'maximum':1}
schema = {'name':'paintdrop','description':
    'Active mesh or object name. inspect gives a revision. polish or texture starts an isolated job. '
    'status, apply and cancel take job. feedback saves accepted settings. preview adds reversible rounding. '
    'stage runs the open reconstruction project.',
    'input_schema':{'type':'object','required':['action'],'properties':{
        'action':{'enum':ACTIONS},'object':{'type':'string'},'job':{'type':'string'},
        'slot':{'type':'integer','minimum':0},'since':{'type':'string'},
        'region':{'type':'string'},'strength':number,'relief':number,
        'center':{'type':'array','items':{'type':'number'},'minItems':3,'maxItems':3},
        'radius':{'type':'number','exclusiveMinimum':0},
        'reference':{'type':'string'},'crop':{'type':'array','items':number,'minItems':4,'maxItems':4,
            'description':'Reference swatch left,top,right,bottom fractions'},
        'stage':{'enum':['brief','guide','reconstruct','style','widths','check','sizes']},
        'weave':{'type':'boolean','description':'Add fine fabric relief to an existing normal map'},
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


def mapping(mesh,slot):
    layer = mesh.uv_layers.active
    if not layer or not 0<=slot<len(mesh.materials):
        raise ValueError('Select a UV-mapped material')
    uv = array(layer.data,'uv',2)[array(mesh.loop_triangles,'loops',3,'i')]
    sel = array(mesh.loop_triangles,'material_index',1,'i').ravel()==slot
    if not sel.any() or not np.isfinite(uv).all() or uv.min() < -.001 or uv.max() > 1.001:
        raise ValueError('Single 0-1 UV tile required')
    return dict(uv=uv[sel],other=uv[~sel])


def pixels(image):
    w,h = image.size
    if image.source not in ('FILE','GENERATED') or not 0<w*h<=4096**2 or image.is_float:
        raise ValueError('Use a byte image up to 16 megapixels')
    a = np.empty((h,w,4),'f')
    image.pixels.foreach_get(a.ravel())
    return a


def memory():
    path = bridge.INFO_FILE.parent/'preferences.json'
    return path, json.loads(path.read_text('utf8')) if path.exists() else {}


def forget(key):
    job = _jobs.pop(key)
    proc = job.get('proc')
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(.4)
        except subprocess.TimeoutExpired:
            proc.kill()
    job['tmp'].cleanup()


@bpy.app.handlers.persistent
def close(*args):
    for key in list(_jobs):
        forget(key)


def submit(obj, config, key=None, retries=0):
    if key and any(k!=key and j['proc'].poll() is None for k,j in _jobs.items()):
        return dict(job=key,state='busy')
    if key:
        forget(key)
    if not retries:
        for token,job in _jobs.items():
            if (job['uid']==obj.session_uid and job['mesh']==obj.data.session_uid
                    and job['options']==config and not job.get('applied')
                    and job['proc'].poll() in (None,0)):
                return dict(status(token),reused=True)
    if any(j['proc'].poll() is None for j in _jobs.values()):
        raise ValueError('A worker is busy. Finish or cancel it first.')
    while len(_jobs)>=4:
        forget(next(iter(_jobs)))
    key = key or uuid.uuid4().hex[:10]
    tmp = tempfile.TemporaryDirectory(prefix='paintdrop-',ignore_cleanup_errors=True)
    path = Path(tmp.name)
    mesh = obj.data
    action = config['action']
    job = dict(tmp=tmp, path=path, name=obj.name, uid=obj.session_uid, mesh=mesh.session_uid,
               options=config, retries=retries, start=time.monotonic())
    if action=='texture':
        slot = config['slot']
        data = mapping(mesh,slot)
        if obj.material_slots[slot].link!='DATA':
            raise ValueError('Select a mesh-linked material')
        mat = mesh.materials[slot]
        if not mat:
            raise ValueError('Empty material')
        job['material'] = mat.session_uid
        job['maps'] = {}
        for name,node in images(mat).items():
            value = pixels(node.image)
            job['maps'][name] = (node.image.session_uid,digest(value))
            np.save(path/(name+'.npy'),value)
        job['revision'] = digest(data['uv'],data['other'])
    else:
        data = geometry(mesh)
        job['revision'] = digest(data['f'])
    np.savez(path/'input.npz',**data)
    (path/'options.json').write_text(json.dumps(config,allow_nan=False))
    # The worker never opens the user's file or imports project scripts.
    args = [bpy.app.binary_path,'-b','--factory-startup','--disable-autoexec','-t','3',
            '--python-exit-code','1','-P',str(Path(__file__).with_name('worker.py')),'--',str(path),str(path)]
    with (path/'log').open('wb') as log:
        job['proc'] = subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=log,stderr=log,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    _jobs[key] = job
    return dict(job=key,state='rebasing' if retries else 'running',object=obj.name)


def status(key):
    job = _jobs[key]
    code = job['proc'].poll()
    path = job['path']
    if code is None:
        return dict(job=key,state='running')
    if code or not (path/'result.json').exists():
        return dict(job=key,state='failed',error=(path/'log').read_text(errors='replace')[-300:])
    result = json.loads((path/'result.json').read_text())
    return dict(job=key,state='applied' if job.get('applied') else 'ready',**result)


def apply(key):
    result = status(key)
    if result['state']!='ready':
        return result
    job = _jobs[key]
    obj = target(job['name'])
    mesh = obj.data
    if (obj.session_uid,mesh.session_uid)!=(job['uid'],job['mesh']):
        raise ValueError('Target replaced. Start a new job.')
    if mesh.users!=1 or mesh.library or obj.library:
        raise ValueError('Make this mesh local and single-user first')
    if any(op.bl_idname.startswith(('SCULPT_OT_brush','TRANSFORM_OT','PAINT_OT'))
           for win in bpy.context.window_manager.windows for op in getattr(win,'modal_operators',())):
        return dict(job=key,state='busy')
    options = job['options']
    path = job['path']
    def rebase():
        if job['retries']>=2:
            return dict(job=key,state='paused',reason='Source still changing. Restart when stable.')
        return submit(obj,options,key,job['retries']+1)
    if options['action']=='texture':
        slot = options['slot']
        data = mapping(mesh,slot)
        mat = mesh.materials[slot]
        if obj.material_slots[slot].link!='DATA' or not mat or mat.session_uid!=job['material']:
            raise ValueError('Material replaced. Start a new job.')
        if digest(data['uv'],data['other'])!=job['revision']:
            return rebase()
        maps = images(mat)
        if set(maps)!=set(job['maps']):
            return rebase()
        for name,node in maps.items():
            if job['maps'].get(name)!=(node.image.session_uid,digest(pixels(node.image))):
                return rebase()
        # A single slot swap preserves all sculpt edits made during the bake.
        copy = mat.copy()
        copy.name = mat.name.split(' | PD')[0]+' | PD'
        for name,node in images(copy).items():
            source = path/('paint.npy' if name=='color' else 'relief.npy')
            if not source.exists():
                continue
            img = node.image.copy()
            img.name = node.image.name.split(' | PD')[0]+' | PD'
            img.pixels.foreach_set(np.load(source).ravel())
            img.update()
            img.pack()
            node.image = img
        mesh.materials[slot] = copy
    else:
        if obj.mode!='OBJECT':
            return dict(job=key,state='waiting',reason='Object mode needed to commit. Sculpt preserved.')
        if mesh.shape_keys:
            raise ValueError('Bake or isolate shape keys before polishing')
        now = geometry(mesh)
        if digest(now['f'])!=job['revision']:
            return rebase()
        with np.load(path/'input.npz') as old:
            changed = (now['v']!=old['v']).any(1)|(now['mask']!=old['mask'])
        delta = np.load(path/'delta.npy')
        # Recompute on current geometry if an edit enters the correction or its one-ring.
        f = now['f']
        touching = f[changed[f].any(1)]
        if np.any(delta[touching]):
            return rebase()
        new = now['v'] + delta
        mesh.vertices.foreach_set('co',new.ravel())
        mesh.update()
        result['preserved'] = int(changed.sum())
    job['applied'] = True
    result['state'] = 'applied'
    return result

def feedback(key, note):
    job = _jobs[key]
    if not job.get('applied') or job.get('rated'):
        raise ValueError('Rate an applied job once')
    cfg = job['options']
    path,db = memory()
    item = db.setdefault(cfg['scope'],{})
    strength = cfg['strength']
    if cfg['action']=='polish':
        # Project the artist's subsequent correction onto the original brush pass.
        obj = target(job['name'])
        current = geometry(obj.data)
        if obj.session_uid!=job['uid'] or digest(current['f'])!=job['revision']:
            raise ValueError('Cannot compare a replaced mesh')
        delta = np.load(job['path']/'delta.npy')
        with np.load(job['path']/'input.npz') as old:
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
    action = data['action']
    key = data.get('job')
    if action in ('status','apply','feedback','cancel') and key not in _jobs:
        raise ValueError('Unknown or expired job')
    if action=='cancel':
        forget(key)
        return {'state':'cancelled'}
    if action=='status':
        return status(key)
    if action=='apply':
        return apply(key)
    if action=='feedback':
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
        return {'started':stage}
    obj = target(data.get('object'))
    mesh = obj.data
    scope = str(data.get('region') or obj.name)[:80]
    _,db = memory()
    if action=='inspect':
        from .sculpt import ui
        geo = geometry(mesh)
        slots = [(m.name,m.session_uid) if m else None for m in mesh.materials]
        rev = digest(geo['v'],geo['f'],geo['mask'],np.frombuffer(repr((obj.session_uid,slots,obj.mode,scope,db)).encode(),dtype='u1'))
        if rev==data.get('since'):
            return dict(mesh='unchanged',revision=rev)
        return dict(object=obj.name,mode=obj.mode,revision=rev,vertices=len(mesh.vertices),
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
        return dict(viewport_levels=mod.levels,base_preserved=True)
    if action not in ('polish','texture'):
        raise ValueError('Unknown action')
    cfg = dict(data,scope=action+':'+scope)
    prefs = db.get(cfg['scope'],{})
    for k,default in [('strength',.52),('relief',.6)]:
        value = float(data.get(k,prefs.get(k,default)))
        if not 0<=value<=1:
            raise ValueError('Expected strength and relief between 0 and 1')
        cfg[k] = value
    if ('center' in cfg)!=('radius' in cfg):
        raise ValueError('Specify both center and radius')
    if 'center' in cfg and (len(cfg['center'])!=3 or not all(map(math.isfinite,cfg['center'])) or not cfg.get('radius',0)>0):
        raise ValueError('Use a local XYZ center and positive radius')
    if action=='texture':
        cfg.setdefault('slot',obj.active_material_index)
        if cfg.get('reference'):
            ref = Path(bpy.path.abspath(cfg['reference']))
            if not ref.is_file():
                raise ValueError('Missing reference')
            cfg['reference'] = str(ref.resolve())
            x,y,u,v = cfg['crop']
            if not (0<=x<u<=1 and 0<=y<v<=1):
                raise ValueError('Choose a material swatch')
    return submit(obj,cfg)


def call(data):
    return json.dumps(dispatch(data),separators=(',',':'))
