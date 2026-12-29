"""Guarded static mesh swaps. Never unlink an artist's object to replace a mesh."""
import json
import re
from pathlib import Path

import bpy
import numpy as np


def signature(o):
    from .live import geometry,digest,array
    if o.type!='MESH' or o.library or o.data.library or o.data.users!=1 or o.data.shape_keys:
        raise ValueError('Use local single-user static meshes')
    if any(m.type in ('MULTIRES','ARMATURE') for m in o.modifiers):
        raise ValueError('Isolate a static copy before replacing rigged or multires data')
    g = geometry(o.data)
    attrs = [array(layer.data,'uv',2) for layer in o.data.uv_layers]
    return (o.session_uid,o.data.session_uid,digest(g['v'],g['f'],g['mask'],*attrs),
            tuple(m.session_uid if m else 0 for m in o.data.materials),
            tuple(tuple(row) for row in o.matrix_world),tuple(g.name for g in o.vertex_groups))


def selected(name):
    o = bpy.context.scene.objects.get(name)
    if not o or any(re.fullmatch(re.escape(name)+r'\.\d{3,}',x.name) for x in bpy.context.scene.objects):
        raise ValueError('Missing or duplicate object: '+name)
    return o


def snapshot(obj,job):
    cfg = job['options']
    names = cfg.get('parts') or [obj.name]
    if obj.name not in names or len(set(names))!=len(names):
        raise ValueError('Include target once in parts')
    job['original'] = {n:signature(selected(n)) for n in names}
    if cfg['action']=='replace':
        src = Path(bpy.path.abspath(cfg['reference'])).resolve()
        if src.suffix.lower()!='.blend' or not src.is_file():
            raise ValueError('Choose a local .blend')
        cfg.update(reference=str(src),parts=names)
    else:
        if names!=[obj.name]:
            raise ValueError('Choose just the head')
        bpy.data.libraries.write(str(job['path']/'source.blend'),{obj.data})


def stage(opt,root):
    """Import and pack images away from the UI. Only selected mesh data is staged."""
    names = opt['parts']
    existing = set(bpy.data.images)
    with bpy.data.libraries.load(opt['reference'],link=False) as (src,dst):
        if not set(names)<=set(src.objects):
            raise ValueError('Source lacks a requested object')
        dst.objects = names.copy()
    try:
        meshes = {}
        for name,o in zip(names,dst.objects):
            if not o or o.type!='MESH' or o.data.shape_keys or o.modifiers:
                raise ValueError('Supply baked static mesh objects')
            meshes[name] = o.data
        for im in set(bpy.data.images)-existing:
            if im.source=='FILE' and not im.packed_file:
                if im.filepath.startswith('//'):
                    im.filepath=str(Path(opt['reference']).parent/im.filepath[2:])
                im.pack()
                if not im.packed_file:
                    raise ValueError('Missing image '+im.name)
        save(meshes,root)
    finally:
        for o in dst.objects:
            if o:
                bpy.data.objects.remove(o,do_unlink=True)
    return dict(parts=names,warning='Replaces mesh data in local space; changed targets block apply')


def save(meshes,root):
    bpy.data.libraries.write(str(root/'parts.blend'),set(meshes.values()))
    (root/'parts.json').write_text(json.dumps({n:m.name for n,m in meshes.items()}))


def commit(obj,job,rollback):
    from .after import changed
    if bpy.context.mode!='OBJECT':
        return dict(state='waiting',reason='Finish sculpting first')
    if rollback and (not job.get('applied') or job.get('reverted')):
        raise ValueError('No active replacement')
    expected = job['installed_parts'] if rollback else job['original']
    targets = {k:selected(k) for k in expected}
    for k,o in targets.items():
        if o.mode!='OBJECT' or signature(o)!=expected[k]:
            raise ValueError(k+' changed. Preserved artist edits; restart from current sculpt.')
    if rollback:
        old = {k:bpy.data.meshes.get(n) for k,n in job['restore'].items()}
        if any(not m or m.session_uid!=job['original'][k][1] for k,m in old.items()):
            raise ValueError('Backup unavailable')
        for k,m in old.items():
            targets[k].data=m
        for k in set(targets)-set(old):
            bpy.data.objects.remove(targets[k],do_unlink=True)
        job['reverted']=True
        changed()
        return dict(state='reverted')
    root=job['path']
    mapping=json.loads((root/'parts.json').read_text())
    extras=set(mapping)-set(targets)
    if any(n in bpy.data.objects for n in extras):
        raise ValueError('Eye parts already exist. Isolate head before cutting.')
    with bpy.data.libraries.load(str(root/'parts.blend'),link=False) as (src,dst):
        dst.meshes=list(mapping.values())
    meshes=dict(zip(mapping,dst.meshes))
    if any(not m or m.validate(verbose=False) for m in meshes.values()):
        raise ValueError('Invalid replacement mesh')
    if job['options']['action']=='face_eyes':
        for i,mat in enumerate(obj.data.materials):
            meshes[obj.name].materials[i]=mat
    old={k:o.data for k,o in targets.items()}
    created=[]
    try:
        for k,o in targets.items():
            o.data=meshes[k]
        for name in extras:
            extra=bpy.data.objects.new(name,meshes[name])
            created.append(extra)
            bpy.context.scene.collection.objects.link(extra)
            extra.parent=obj
            if name.startswith('Lashes.'):
                deform=extra.modifiers.new('Follow lid','SURFACE_DEFORM')
                deform.target=obj
                bpy.context.view_layer.update()
                with bpy.context.temp_override(object=extra,active_object=extra):
                    bpy.ops.object.surfacedeform_bind(modifier=deform.name)
                if not deform.is_bound:
                    raise ValueError('Lash binding failed, check lid surface')
            targets[name]=extra
        job['installed_parts']={k:signature(o) for k,o in targets.items()}
    except Exception:
        for o in created:
            bpy.data.objects.remove(o,do_unlink=True)
        for k,m in old.items():
            targets[k].data=m
        raise
    job.update(applied=True,mesh=obj.data.session_uid,restore={k:m.name for k,m in old.items()})
    changed()
    return dict(state='applied',parts=list(mapping))
