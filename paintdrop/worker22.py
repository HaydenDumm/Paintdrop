"""Invoked only in disposable background Blender processes."""
import importlib
import json
from pathlib import Path
import sys
import traceback
import types

import bpy

folder=Path(sys.argv[-1])
request=json.loads((folder/'request.json').read_text(encoding='utf8'))
pkg=types.ModuleType('pdworker')
pkg.__path__=list(dict.fromkeys(request['search']+[str(Path(__file__).parent)]))
sys.modules[pkg.__name__]=pkg
jobs=importlib.import_module('pdworker.jobs22')
scene=bpy.data.scenes[request['scene']]
bpy.context.window.scene=scene
bpy.context.window.view_layer=scene.view_layers[request['layer']]
bpy.context.view_layer.update()


def paths(block):
    return {(d['path'],d['index']) for d in jobs.drivers(block)}


def describe(obj,old,had):
    """What the live file needs beside the mesh itself."""
    mesh=obj.data
    now=jobs.signature(obj)
    mode='new' if old is None else 'swap' if now['rest']!=old['rest'] else 'copy' if now['shape']!=old['shape'] else 'same'
    before={m[0] for m in old['modifiers']} if old else set()
    if mode=='new':
        for i,slot in enumerate(obj.material_slots):
            if slot.link=='OBJECT':
                mesh.materials[i]=slot.material
    out=dict(object=obj.name,mode=mode,data=mesh.name,vertices=len(mesh.vertices),
             keys=len(mesh.shape_keys.key_blocks) if mesh.shape_keys else 0,
             materials=[m.name if m else '' for m in mesh.materials],
             moved=bool(old and jobs.moved(now,old)),world=now['place'],
             modifiers=[jobs.modifier(m) for m in obj.modifiers if m.name not in before],
             drivers=[d for d in jobs.drivers(obj) if (d['path'],d['index']) not in had[0]],
             key_drivers=[d for d in jobs.drivers(mesh.shape_keys) if (d['path'],d['index']) not in had[1]])
    if mode=='new':
        flat=lambda m:[x for row in m for x in row]
        out.update(collections=['' if c==scene.collection else c.name for c in obj.users_collection],
            parent=obj.parent.name if obj.parent else '',parent_type=obj.parent_type,parent_bone=obj.parent_bone,
            inverse=flat(obj.matrix_parent_inverse),basis=flat(obj.matrix_basis),
            rotation_mode=obj.rotation_mode,hide_render=obj.hide_render,
            properties={k:v for k,v in obj.items() if isinstance(v,(bool,int,float,str))})
    return out


def collect(before,known,had):
    after={o.name:jobs.signature(o) for o in jobs.meshes(scene)}
    lost=sorted(set(before)-set(after))
    if lost:
        raise ValueError('The tool removed or renamed '+lost[0])
    names=[n for n,s in after.items() if n not in before or jobs.moved(s,before[n])
           or any(s[k]!=before[n][k] for k in ('shape','rest','modifiers'))
           or paths(scene.objects[n])-had[n][0] or paths(scene.objects[n].data.shape_keys)-had[n][1]]
    rows=[describe(scene.objects[n],before.get(n),had.get(n,(set(),set()))) for n in names]
    data=list(dict.fromkeys(scene.objects[n].data for n in names))
    for i,mesh in enumerate(data):
        # Drivers and known materials would drag the whole character into the file.
        for block in (mesh,mesh.shape_keys):
            if block:
                block.animation_data_clear()
        for slot,mat in enumerate(mesh.materials):
            if mat and mat.name in known:
                mesh.materials[slot]=None
        mesh.name=f'pt22 {i}'
    for row in rows:
        row['mesh']=scene.objects[row['object']].data.name
    if data:
        bpy.data.libraries.write(str(folder/'changes.blend'),set(data),path_remap='ABSOLUTE',fake_user=False)
    return rows


result={}
try:
    objects=jobs.meshes(scene)
    before={o.name:jobs.signature(o) for o in objects}
    had={o.name:(paths(o),paths(o.data.shape_keys)) for o in objects}
    known={m.name for m in bpy.data.materials}
    module=importlib.import_module('pdworker.'+request['module'])
    report=module.run(request['action'],dict(request['design'],_folder=str(folder)))
    bpy.context.view_layer.update()
    result=dict(report=jobs.tidy(report),before=before,changes=[] if request['read_only'] else collect(before,known,had))
except Exception as exc:
    traceback.print_exc()
    result=dict(error=(str(exc) if isinstance(exc,ValueError) else type(exc).__name__+': '+str(exc))[:400])
jobs.store(folder/'result.json',result)
