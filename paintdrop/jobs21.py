"""Wardrobe workers operate on an isolated scene snapshot, never on the artist file."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time
import uuid

import bpy
from . import parts21

TASKS=('poke','export_persona','review_sheet','garment_kit','accessory_kit')
jobs={}


def fingerprint(d):
    keys=('body','garment','rig','curve','belt','head','source','emblem','name','target')
    names={d[k] for k in keys if isinstance(d.get(k),str)}
    for k in ('names','protected','remove','neighbours','occluders'):
        names.update(d.get(k,[]))
    if d.get('name'):
        names.update(d['name']+suffix for suffix in (' Trim',' Rig',' Tail',' Emblem'))
    col=bpy.data.collections.get(d.get('collection',''))
    if col and d.get('_all'):
        names.update(x.name for x in col.all_objects)
    objects=bpy.data.objects
    for name in list(names):
        obj=objects.get(name)
        if obj:
            if obj.parent:
                names.add(obj.parent.name)
            if obj.type=='MESH' and obj.find_armature():
                names.add(obj.find_armature().name)
    scene=bpy.context.scene
    mark=[scene.session_uid,scene.frame_current_final,scene.unit_settings.scale_length]
    mark.extend((n,parts21.signature(objects.get(n))) for n in sorted(names))
    for key in ('material','trim_material'):
        if d.get(key):
            mark.append(parts21.material_signature(bpy.data.materials.get(d[key])))
    for name in d.get('materials',[]):
        mark.append(parts21.material_signature(bpy.data.materials.get(name)))
    if 'regions' in d:
        for k in ('reference','render','board'):
            name=d.get(k,'')
            obj=objects.get(name)
            im=obj.data if obj and obj.type=='EMPTY' else bpy.data.images.get(name)
            if im:
                mark.append((im.session_uid,tuple(im.size),im.is_dirty))
            if obj:
                mark.append(parts21.signature(obj))
    mark.append(json.dumps(d,sort_keys=True,allow_nan=False))
    if col:
        mark.append(('collection',col.session_uid))
    if d.get('file'):
        file=Path(bpy.path.abspath(d['file']))
        mark.append((str(file),file.stat().st_mtime_ns,file.stat().st_size))
    return hashlib.sha256(repr(mark).encode()).hexdigest()[:24]


def profile_path(name,kind):
    root=Path(bpy.utils.user_resource('CONFIG',path='paintdrop/profiles',create=True))
    return root/(hashlib.sha256(name.encode()).hexdigest()+'.'+kind+'.json')


def store(path,data):
    tmp=path.with_suffix('.'+uuid.uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False),encoding='utf8')
    tmp.replace(path)


def profile(d,write):
    name=d['profile'].strip()
    if not name:
        raise ValueError('Name the persona profile')
    path=profile_path(name,'settings')
    if write:
        if not d.get('collection'):
            raise ValueError('Specify collection')
        if d['collection'] not in bpy.data.collections:
            raise ValueError('Choose a known persona collection')
        store(path,d)
    return json.loads(path.read_text(encoding='utf8'))


def start(action,d):
    from . import jobs22, runner23
    if sum(j['process'].poll() is None for j in (*jobs.values(),*jobs22.jobs.values()))>=2:
        raise ValueError('Two workers are already running')
    if action in ('garment_kit','accessory_kit') and not d.get('collection'):
        raise ValueError('Name the target collection')
    if action in ('garment_kit','accessory_kit') and d['collection'] not in bpy.data.collections:
        raise ValueError('Choose an existing destination collection')
    if action in ('export_persona','review_sheet'):
        if d.get('profile'):
            d={**profile(d,False),**d}
        if not d.get('collection') or d['collection'] not in bpy.data.collections:
            raise ValueError('Specify persona collection')
        d['_all']=True
    if action=='review_sheet':
        scene=bpy.context.scene
        d.setdefault('forward',scene.get('pd21_forward','-Y'))
        if 'action_frame' not in d and scene.get('pd21_action'):
            d.setdefault('action_pose',json.loads(scene['pd21_action']))
        history=profile_path(d.get('profile') or d['collection'],'review')
        if history.exists():
            d={**json.loads(history.read_text(encoding='utf8')),**d}
    rev=fingerprint(d)
    key='wd-'+uuid.uuid4().hex[:12]
    folder=Path(tempfile.mkdtemp(prefix='paintdrop-'+key))
    scene=bpy.context.scene
    payload=dict(action=action,design=d,scene=scene.name,layer=bpy.context.view_layer.name)
    store(folder/'request.json',payload)
    snapshot=str(folder/'snapshot.blend')
    roots={scene}
    roots.update(bpy.data.materials[d[k]] for k in ('material','trim_material') if d.get(k))
    if any(o.type=='MESH' and o.data.shape_keys for o in scene.objects):
        # Partial library writes lose loopback references on some 5.3 shape keys.
        # Save Copy leaves filepath, mode and in-memory selection untouched.
        if 'FINISHED' not in bpy.ops.wm.save_as_mainfile(
                filepath=snapshot,copy=True,compress=False,relative_remap=True):
            raise RuntimeError('Could not snapshot shape keys')
    else:
        bpy.data.libraries.write(snapshot,roots,path_remap='ABSOLUTE')
    p=None
    if action in ('poke','garment_kit','accessory_kit'):
        try:
            p=runner23.launch('wardrobe',folder)
        except OSError:
            pass
    if p is None:
        with (folder/'worker.log').open('wb') as log:
            p=subprocess.Popen([bpy.app.binary_path,'-b','--factory-startup','--disable-autoexec',
                '--threads','4',str(folder/'snapshot.blend'),'--python-exit-code','1',
                '--python',str(Path(__file__).with_name('worker21.py')),'--',str(folder)],
                stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    jobs[key]=dict(process=p,folder=folder,action=action,design=d,revision=rev,start=time.monotonic())
    return dict(job=key,state='running',since=rev)


def status(key,cancel=False):
    j=jobs[key]
    p=j['process']
    folder=j['folder']
    if cancel and p.poll() is None:
        p.terminate()
        j['cancelled']=True
        try:
            p.wait(timeout=.2)
        except subprocess.TimeoutExpired:
            pass
    if j.get('cancelled'):
        if p.poll() is not None:
            (folder/'snapshot.blend').unlink(missing_ok=True)
        return dict(job=key,state='cancelled')
    if p.poll() is None and time.monotonic()-j['start']>300:
        p.terminate()
        return dict(job=key,state='failed',error='Worker exceeded five minutes')
    if p.poll() is None:
        return dict(job=key,state='running',seconds=round(time.monotonic()-j['start'],2))
    if 'result' not in j:
        (folder/'snapshot.blend').unlink(missing_ok=True)
        path=folder/'result.json'
        if p.returncode or not path.exists():
            return dict(job=key,state='failed',log=str(folder/'worker.log'),
                        error=(folder/'worker.log').read_text(errors='replace')[-700:])
        j['result']=json.loads(path.read_text(encoding='utf8'))
    result=j['result']
    if result.get('status')=='failed':
        return dict(job=key,state='failed',result=result)
    if j.get('applied'):
        return dict(job=key,state='applied')
    d=j['design']
    if fingerprint(d)!=j['revision']:
        return dict(job=key,state='stale',note='Targets changed. Rebuild from current scene.')
    if j['action']=='review_sheet' and not j.get('recorded'):
        store(profile_path(d.get('profile') or d['collection'],'review'),
              dict(cameras=result['cameras'],previous=result['hashes']))
        j['recorded']=True
    return dict(job=key,state='ready',since=j['revision'],result=result)


def close():
    for j in jobs.values():
        if j['process'].poll() is None:
            j['process'].terminate()
        try:
            j['process'].wait(timeout=.2)
            (j['folder']/'snapshot.blend').unlink(missing_ok=True)
        except (OSError,subprocess.TimeoutExpired):
            pass
    jobs.clear()
    from . import runner23
    runner23.close('wardrobe')
