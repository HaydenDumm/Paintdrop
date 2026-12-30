"""Portrait workers: geometry streams for rest poses, snapshots for complex changes.

The worker signs every mesh before and after a tool ran, so tools need not say
what they touched and the live scene is only read, never locked.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time
import uuid

import bpy
import numpy as np

MODULES=dict(face_check='check22',contact='check22',hair_fit='scalp22',hair_root='scalp22',
             mouth='face22',face_match='face22',game_export='export22',improve='passes22')
READ_ONLY=('face_check','contact','game_export')
SEARCH=[str(Path(__file__).parent)]  # Folders the worker may import tools from.
LIMIT=300
jobs={}

_FIELDS={'FLOAT':('value',1,'f'),'INT':('value',1,'i'),'INT8':('value',1,'i'),'BOOLEAN':('value',1,'?'),
         'FLOAT2':('vector',2,'f'),'FLOAT_VECTOR':('vector',3,'f'),'FLOAT_COLOR':('color',4,'f'),
         'BYTE_COLOR':('color',4,'f'),'INT32_2D':('value',2,'i'),'INT16_2D':('value',2,'i')}


# ---- signatures, equal in the worker and in the live file ----

def read(items,field,size,dtype='f'):
    a=np.empty(len(items)*size,dtype)
    items.foreach_get(field,a)
    return a


def signature(obj):
    mesh=obj.data
    keys=mesh.shape_keys.key_blocks if mesh.shape_keys else ()
    shape,rest=hashlib.blake2b(digest_size=12),hashlib.blake2b(digest_size=12)
    shape.update(read(mesh.vertices,'co',3))
    for key in keys:
        shape.update(read(key.data,'co',3))
    rest.update(read(mesh.loops,'vertex_index',1,'i'))
    rest.update(read(mesh.polygons,'loop_start',1,'i'))
    for a in sorted(mesh.attributes,key=lambda a:a.name):
        if a.name=='position' or a.name.startswith('.') or a.data_type not in _FIELDS:
            continue
        rest.update((a.name+a.domain+a.data_type).encode())
        rest.update(read(a.data,*_FIELDS[a.data_type]))
    rest.update(repr(([k.name for k in keys],[g.name for g in obj.vertex_groups],
                      [m and m.name for m in mesh.materials])).encode())
    if obj.vertex_groups and len(mesh.vertices)<=200000:
        rest.update(repr([[(g.group,round(g.weight,5)) for g in v.groups] for v in mesh.vertices]).encode())
    return dict(shape=shape.hexdigest(),rest=rest.hexdigest(),count=len(mesh.vertices),
                place=[x for row in obj.matrix_world for x in row],
                modifiers=[[m.name,m.type] for m in obj.modifiers])


def moved(a,b):
    return max(abs(x-y) for x,y in zip(a['place'],b['place']))>1e-5


def meshes(scene):
    return [o for o in scene.objects if o.type=='MESH' and o.data and not o.library and not o.data.library]


def named(d,action=''):
    """Every object a design speaks about. For mouth and game_export, parts are no object names."""
    out=[]
    for key in ('head','hair','eyes','teeth','parts','names','follow'):
        if key=='parts' and action in ('mouth','game_export'):
            continue
        value=d.get(key)
        out.extend([value] if isinstance(value,str) else
                   [v for v in value if isinstance(v,str)] if isinstance(value,(list,tuple)) else [])
    return list(dict.fromkeys(out))


# ---- small descriptions of what a mesh file cannot carry ----

def owner(block):
    """A driver target by name. Shape keys are found through their object."""
    if block is None:
        return None
    if isinstance(block,bpy.types.Key):
        obj=next((o for o in bpy.data.objects if o.type=='MESH' and o.data.shape_keys==block),None)
        return ['KEY',obj.name] if obj else None
    return [block.id_type,block.name]


def resolve(ref):
    if not ref:
        return None
    kind,name=ref
    if kind=='KEY':
        obj=bpy.data.objects.get(name)
        return obj.data.shape_keys if obj and obj.type=='MESH' else None
    group={'OBJECT':'objects','ARMATURE':'armatures','SCENE':'scenes','MATERIAL':'materials','MESH':'meshes'}.get(kind)
    return getattr(bpy.data,group).get(name) if group else None


def drivers(block):
    out=[]
    for fc in (block.animation_data.drivers if block and block.animation_data else ()):
        rows=[]
        for v in fc.driver.variables:
            rows.append(dict(name=v.name,type=v.type,targets=[dict(id=owner(t.id),path=t.data_path,
                bone=t.bone_target,kind=t.transform_type,space=t.transform_space) for t in v.targets]))
        out.append(dict(path=fc.data_path,index=fc.array_index,type=fc.driver.type,
                        expression=fc.driver.expression,variables=rows))
    return out


def drive(block,rows):
    have={(f.data_path,f.array_index) for f in block.animation_data.drivers} if block.animation_data else set()
    for row in rows:
        if (row['path'],row['index']) in have:
            continue
        try:
            fc=block.driver_add(row['path'])
        except TypeError:
            continue
        fc=fc[row['index']] if isinstance(fc,list) else fc
        for old in list(fc.driver.variables):
            fc.driver.variables.remove(old)
        for spec in row['variables']:
            v=fc.driver.variables.new()
            v.name,v.type=spec['name'],spec['type']
            for t,s in zip(v.targets,spec['targets']):
                if v.type=='SINGLE_PROP' and s['id']:
                    t.id_type=s['id'][0]
                t.id=resolve(s['id'])
                if v.type=='SINGLE_PROP':
                    t.data_path=s['path']
                else:
                    t.bone_target=s['bone']
                    t.transform_type,t.transform_space=s['kind'],s['space']
        fc.driver.type=row['type']
        if row['type']=='SCRIPTED':
            fc.driver.expression=row['expression']


def modifier(m):
    out=dict(name=m.name,type=m.type,values={},objects={})
    for p in m.bl_rna.properties:
        if p.identifier in ('name','type') or p.is_readonly:
            continue
        if p.type=='POINTER':
            value=getattr(m,p.identifier)
            if isinstance(value,bpy.types.Object):
                out['objects'][p.identifier]=value.name
        elif p.type in ('BOOLEAN','INT','FLOAT','STRING','ENUM') and not getattr(p,'is_array',False):
            value=getattr(m,p.identifier)
            if isinstance(value,(bool,int,float,str)):
                out['values'][p.identifier]=value
    return out


def add_modifier(obj,spec):
    m=obj.modifiers.new(spec['name'],spec['type'])
    for name,value in spec['objects'].items():
        setattr(m,name,bpy.data.objects.get(value))
    for name,value in spec['values'].items():
        try:
            setattr(m,name,value)
        except (AttributeError,TypeError,ValueError):
            pass


# ---- jobs ----

def store(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False),encoding='utf8')
    tmp.replace(path)


def tidy(value):
    """Numpy values and infinities would otherwise cost the whole result."""
    if isinstance(value,dict):
        return {str(k):tidy(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,set,np.ndarray)):
        return [tidy(v) for v in value]
    if isinstance(value,np.generic):
        value=value.item()
    if isinstance(value,float) and not np.isfinite(value):
        return None
    return value if isinstance(value,(bool,int,float,str,type(None))) else str(value)


def absolute(value):
    if isinstance(value,str):
        return bpy.path.abspath(value) if value.startswith('//') else value
    if isinstance(value,dict):
        return {k:absolute(v) for k,v in value.items()}
    return [absolute(v) for v in value] if isinstance(value,(list,tuple)) else value


def start(action,d):
    from . import jobs21
    scene=bpy.context.scene
    d=absolute(d)
    for name in named(d,action):
        if name not in scene.objects:
            raise ValueError('Not in this scene: '+name)
    active=[j for j in list(jobs.values())+list(jobs21.jobs.values()) if j['process'].poll() is None]
    if len(active)>=2:
        raise ValueError('Two workers are already running')
    key='pt-'+uuid.uuid4().hex[:12]
    folder=Path(tempfile.mkdtemp(prefix='paintdrop-'+key))
    store(folder/'request.json',dict(action=action,design=d,scene=scene.name,layer=bpy.context.view_layer.name,
          module=MODULES[action],search=SEARCH,read_only=action in READ_ONLY))
    from . import portrait23, runner23
    if portrait23.supported(action):
        try:
            p,marker=portrait23.start(folder,action,d)
        except (ValueError,RuntimeError,OSError) as exc:
            # Linked, unusual or incompatible meshes retain the original route.
            if bpy.context.mode!='OBJECT':
                raise ValueError('Portrait input unavailable while sculpting') from exc
            (folder/'input.npz').unlink(missing_ok=True)
        else:
            jobs[key]=dict(process=p,folder=folder,action=action,design=d,scene=scene.session_uid,
                           start=time.monotonic(),marker=marker)
            return dict(job=key,state='running')
    if bpy.context.mode!='OBJECT':
        raise ValueError('Use Object Mode for scene snapshots')
    # A saved copy keeps shape keys and drivers whole and leaves the open file alone.
    snapshot=folder/'snapshot.blend'
    if 'FINISHED' not in bpy.ops.wm.save_as_mainfile(
            filepath=str(snapshot),copy=True,compress=False,relative_remap=True):
        raise RuntimeError('Could not snapshot the scene')
    p=None
    if action!='game_export' and SEARCH==[str(Path(__file__).parent)]:
        try:
            p=runner23.launch('snapshot',folder)
        except OSError:
            pass
    if p is None:
        with (folder/'worker.log').open('wb') as log:
            p=subprocess.Popen([bpy.app.binary_path,'-b','--factory-startup','--disable-autoexec',
                '--threads','4',str(snapshot),'--python-exit-code','1',
                '--python',str(Path(__file__).with_name('worker22.py')),'--',str(folder)],
                stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    jobs[key]=dict(process=p,folder=folder,action=action,design=d,scene=scene.session_uid,start=time.monotonic())
    return dict(job=key,state='running')


def stale(j):
    """Name the first object that no longer is what the worker saw."""
    if bpy.context.scene.session_uid!=j['scene']:
        return 'another scene is open'
    if 'marker' in j:
        from . import portrait23
        return portrait23.check(j)
    result=j['result']
    before=result.get('before',{})
    changes=result.get('changes',[])
    scene=bpy.context.scene
    for c in changes:
        if c['mode']=='new' and c['object'] in bpy.data.objects:
            return c['object']
    for name in dict.fromkeys([c['object'] for c in changes if c['mode']!='new']+named(j['design'],j['action'])):
        old,obj=before.get(name),scene.objects.get(name)
        if not obj:
            return name
        if not old or obj.type!='MESH':
            continue
        now=signature(obj)
        if any(now[k]!=old[k] for k in ('shape','rest','modifiers')) or moved(now,old):
            return name
    return ''


def state(key):
    """Progress without reading any geometry."""
    j=jobs[key]
    p,folder=j['process'],j['folder']
    if j.get('cancelled') or j.get('applied'):
        return 'cancelled' if j.get('cancelled') else 'applied'
    if p.poll() is None:
        if time.monotonic()-j['start']<=LIMIT:
            return 'running'
        p.terminate()
        j['error']='Worker exceeded five minutes'
    if 'result' not in j and 'error' not in j:
        path=folder/'result.json'
        if path.exists() and not p.returncode:
            j['result']=json.loads(path.read_text(encoding='utf8'))
            if j['result'].get('error'):
                j['error']=j['result']['error']
        else:
            log=folder/'worker.log'
            text=log.read_text(errors='replace').strip() if log.is_file() else ''
            j['error']=text[-400:] or 'Worker stopped'
        (folder/'snapshot.blend').unlink(missing_ok=True)
        (folder/'input.npz').unlink(missing_ok=True)
    return 'failed' if 'error' in j else 'ready'


def cancel(key):
    j=jobs[key]
    if j.get('applied'):
        return
    if j['process'].poll() is None:
        j['process'].terminate()
        try:
            j['process'].wait(timeout=.5)
        except subprocess.TimeoutExpired:
            pass
    j['cancelled']=True
    clean(j)


def clean(j):
    for name in ('snapshot.blend','changes.blend','input.npz','output.npz'):
        try:
            (j['folder']/name).unlink(missing_ok=True)
        except OSError:
            pass


def close():
    from . import runner23
    import shutil
    for key in list(jobs):
        cancel(key)
        # User-facing artifacts such as contact.png outlive their tasks.
        if 'marker' in jobs[key]:
            shutil.rmtree(jobs[key]['folder'],ignore_errors=True)
    jobs.clear()
    runner23.close('portrait')
    runner23.close('snapshot')


# ---- bringing the result home ----

def slots(mesh,names,known):
    """Reuse the materials of this file. Only really new ones stay from the worker's file."""
    extra=[]
    for i,name in enumerate(names):
        if name in known:
            if mesh.materials[i] and mesh.materials[i]!=known[name]:
                extra.append(mesh.materials[i])
            mesh.materials[i]=known[name]
    return extra


def copy_shape(source,mesh):
    mesh.vertices.foreach_set('co',read(source.vertices,'co',3))
    if source.shape_keys:
        for a,b in zip(source.shape_keys.key_blocks,mesh.shape_keys.key_blocks):
            b.data.foreach_set('co',read(a.data,'co',3))
    mesh.update()


def swap(obj,mesh):
    old=obj.data
    held=[(s.link,s.material) for s in obj.material_slots]
    index=obj.active_shape_key_index
    if old.shape_keys and mesh.shape_keys and mesh.shape_keys.animation_data is None:
        a,b=old.shape_keys,mesh.shape_keys
        for key in b.key_blocks:
            if key.name in a.key_blocks:
                key.value,key.mute=a.key_blocks[key.name].value,a.key_blocks[key.name].mute
        b.eval_time=a.eval_time
        if a.animation_data:
            data=b.animation_data_create()
            for fc in a.animation_data.drivers:
                data.drivers.from_existing(src_driver=fc)
            if a.animation_data.action:
                data.action=a.animation_data.action
                if a.animation_data.action_slot:
                    data.action_slot=a.animation_data.action_slot
    obj.data=mesh
    for slot,(link,mat) in zip(obj.material_slots,held):
        if link=='OBJECT':
            slot.link,slot.material=link,mat
    if mesh.shape_keys:
        obj.active_shape_key_index=min(index,len(mesh.shape_keys.key_blocks)-1)
    return old


def retarget(old,new):
    """Drivers anywhere in the file that read the replaced shape keys."""
    count=0
    for group in ('objects','shape_keys','meshes','armatures','materials','node_groups','curves','scenes','lights','cameras','worlds'):
        for block in getattr(bpy.data,group):
            for item in (block,getattr(block,'node_tree',None)):
                data=getattr(item,'animation_data',None)
                for fc in (data.drivers if data else ()):
                    for v in fc.driver.variables:
                        for t in v.targets:
                            if t.id==old:
                                t.id=new
                                count+=1
    return count


def link(change,mesh,head):
    obj=bpy.data.objects.new(change['object'],mesh)
    for name,value in change['properties'].items():
        obj[name]=value
    scene=bpy.context.scene
    homes=[scene.collection if name=='' else bpy.data.collections.get(name) for name in change['collections']]
    homes=[h for h in homes if h] or list(head.users_collection if head else ()) or [scene.collection]
    for home in homes:
        home.objects.link(obj)
    return obj


def place(obj,change):
    parent=bpy.data.objects.get(change['parent'] or '')
    if parent:
        obj.parent=parent
        if change['parent_type'] in ('OBJECT','BONE','ARMATURE'):
            obj.parent_type=change['parent_type']
        if change['parent_bone']:
            obj.parent_bone=change['parent_bone']
        obj.matrix_parent_inverse=[change['inverse'][i:i+4] for i in range(0,16,4)]
    obj.rotation_mode=change['rotation_mode']
    obj.matrix_basis=[change['basis'][i:i+4] for i in range(0,16,4)]
    obj.hide_render=change['hide_render']


def apply(j):
    """Runs inside one undo step. Everything is checked before the first write."""
    result=j['result']
    changes=result['changes']
    if 'marker' in j:
        from . import portrait23
        conflict=portrait23.check(j,apply=True)
        if conflict:
            raise ValueError('Changed meanwhile: '+conflict)
        return dict(changed=[c['object'] for c in changes],created=[])
    file=j['folder']/'changes.blend'
    objects=bpy.data.objects
    known={m.name:m for m in bpy.data.materials if not m.library}
    names=list(dict.fromkeys(c['mesh'] for c in changes))
    with bpy.data.libraries.load(str(file),link=False) as (source,target):
        if set(names)-set(source.meshes):
            raise ValueError('The result file is incomplete')
        target.meshes=list(names)
    loaded=dict(zip(names,target.meshes))
    for mesh in loaded.values():
        mesh.use_fake_user=False
    spare=[m for mesh in loaded.values() for m in mesh.materials if m]
    try:
        for c in changes:
            mesh=loaded[c['mesh']]
            if c['mode']!='new' and c['object'] not in objects:
                raise ValueError('Missing object: '+c['object'])
            if (len(mesh.shape_keys.key_blocks) if mesh.shape_keys else 0)!=c['keys'] or len(mesh.vertices)!=c['vertices']:
                raise ValueError('Shape keys were lost for '+c['object'])
            if c['mode']=='copy' and len(objects[c['object']].data.vertices)!=len(mesh.vertices):
                raise ValueError('Topology differs: '+c['object'])
        for c in changes:
            spare.extend(slots(loaded[c['mesh']],c['materials'],known))
        replaced,created={},[]
        head=objects.get(j['design'].get('head') or '')
        for c in changes:
            mesh=loaded[c['mesh']]
            if c['mode']=='new':
                obj=link(c,mesh,head)
                mesh.name=c['data']
                created.append(obj.name)
            else:
                obj=objects[c['object']]
                if c['mode']=='copy':
                    copy_shape(mesh,obj.data)
                elif c['mode']=='swap' and obj.data!=mesh:
                    old=swap(obj,mesh)
                    replaced[old]=(mesh,old.name)
        for c in changes:
            obj=objects[c['object']]
            if c['mode']=='new':
                place(obj,c)
            elif c['moved']:
                obj.matrix_world=[c['world'][i:i+4] for i in range(0,16,4)]
            for spec in c['modifiers']:
                add_modifier(obj,spec)
        for old,(mesh,name) in replaced.items():
            if old.users-int(old.use_fake_user)<=0:
                if old.shape_keys and mesh.shape_keys:
                    retarget(old.shape_keys,mesh.shape_keys)
                if not old.use_fake_user:
                    bpy.data.meshes.remove(old)
            mesh.name=name
        for c in changes:
            obj=objects[c['object']]
            drive(obj,c['drivers'])
            if obj.data.shape_keys:
                drive(obj.data.shape_keys,c['key_drivers'])
        return dict(changed=[c['object'] for c in changes if c['mode']!='new'],created=created)
    finally:
        for mesh in loaded.values():
            if mesh.users==0:
                bpy.data.meshes.remove(mesh)
        for mat in dict.fromkeys(spare):
            if mat.users==0:
                bpy.data.materials.remove(mat)
