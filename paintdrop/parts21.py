"""Stage local library IDs before touching any live part. Never remap a live ID globally."""
from pathlib import Path
import re
import bpy
import hashlib
import numpy as np


def material_signature(m):
    if not m:
        return None
    tree=m.node_tree
    nodes=[]
    if tree:
        for n in tree.nodes:
            vals=[]
            for socket in n.inputs:
                value=getattr(socket,'default_value',None)
                vals.append(tuple(value) if hasattr(value,'__len__') and not isinstance(value,str) else str(value))
            image=getattr(n,'image',None)
            nodes.append((n.name,n.type,vals,(image.name,image.is_dirty) if image else None))
        nodes.append([(l.from_node.name,l.from_socket.identifier,l.to_node.name,l.to_socket.identifier)
                      for l in tree.links])
    return m.session_uid,tuple(m.diffuse_color),nodes


def signature(o):
    if o is None:
        return None
    h=hashlib.blake2b(digest_size=16)
    def add(value):
        h.update(repr(value).encode())
    add((o.session_uid, o.name, o.matrix_world[:], o.parent and o.parent.name,
         o.hide_viewport,o.hide_render,tuple(c.name for c in o.users_collection)))
    if o.name in bpy.context.view_layer.objects:
        add(o.hide_get())
    add([(link.mask,link.policy,link.garment and link.garment.name) for link in getattr(o,'pd21_links',())])
    if o.data:
        add(o.data.session_uid)
    if o.type=='MESH':
        mesh=o.data
        for seq,field,width,dtype in [(mesh.vertices,'co',3,np.float32),
                (mesh.loops,'vertex_index',1,np.int32),(mesh.polygons,'material_index',1,np.int32)]:
            a=np.empty(len(seq)*width,dtype)
            seq.foreach_get(field,a)
            h.update(a)
        for uv in mesh.uv_layers:
            a=np.empty(2*len(uv.data),np.float32)
            uv.data.foreach_get('uv',a)
            h.update(a)
        add([(slot.link,material_signature(slot.material)) for slot in o.material_slots])
        if o.vertex_groups:
            for v in mesh.vertices:
                if v.groups:
                    add((v.index,tuple((g.group,g.weight) for g in v.groups)))
        add([(g.name,g.lock_weight) for g in o.vertex_groups])
        if mesh.shape_keys:
            add([(k.name,k.value) for k in mesh.shape_keys.key_blocks])
            for key in mesh.shape_keys.key_blocks:
                a=np.empty(len(key.data)*3,np.float32)
                key.data.foreach_get('co',a)
                h.update(a)
    if o.type=='CURVE':
        for s in o.data.splines:
            add([(tuple(p.co),p.radius) for p in s.points])
            add([(tuple(p.co),tuple(p.handle_left),tuple(p.handle_right)) for p in s.bezier_points])
    if o.type=='ARMATURE':
        for b in o.pose.bones:
            add((b.name,b.matrix[:]))
    for m in o.modifiers:
        add([(p.identifier,str(getattr(m,p.identifier))) for p in m.bl_rna.properties
             if p.type in {'FLOAT','INT','STRING','ENUM','BOOLEAN','POINTER'} and not p.is_readonly])
    return h.hexdigest()


def share(d):
    source=bpy.data.objects[d['source']]
    target=d['name']
    collection=bpy.data.collections[d['collection']]
    if (source.type!='MESH' or not target or len((target+' Emblem').encode())>63
            or target in bpy.data.objects or collection.library or source.library):
        raise ValueError('Choose a local collection and unused name')
    mats=[bpy.data.materials[n] for n in d['materials']]
    if len(mats)!=len(source.material_slots):
        raise ValueError('Specify one material per source slot')
    emblem=bpy.data.objects[d['emblem']] if d.get('emblem') else None
    if emblem and (target+' Emblem' in bpy.data.objects or emblem==source):
        raise ValueError('Use an independent emblem and unused name')
    created=[]
    try:
        for obj in [source]+([emblem] if emblem else []):
            copy=obj.copy()
            created.append(copy)
            copy.name=target if obj==source else target+' Emblem'
            if obj==source:
                for slot,material in zip(copy.material_slots,mats):
                    slot.link='OBJECT'
                    slot.material=material
            else:
                world=obj.matrix_world.copy()
                copy.parent=created[0]
                copy.matrix_world=world
            collection.objects.link(copy)
        return dict(added=[o.name for o in created],mesh=source.data.name)
    except Exception:
        bpy.data.batch_remove(ids=created)
        raise


def apply_parts(d):
    path=Path(bpy.path.abspath(d['file'])).resolve(strict=True)
    if path.suffix.lower()!='.blend' or (bpy.data.filepath and path==Path(bpy.data.filepath).resolve()):
        raise ValueError('Use a separate .blend')
    names=list(d['names'])
    remove=list(d.get('remove',[]))
    protected=set(d.get('protected',[]))
    if not names or len(set(names+remove))!=len(names+remove) or set(names+remove)&protected:
        raise ValueError('Use unique names, excluding protected objects')
    check={n:signature(bpy.data.objects[n]) for n in protected}
    collection=bpy.data.collections[d['collection']]
    rig=bpy.data.objects[d['rig']] if d.get('rig') else None
    if collection.library or (rig and (rig.type!='ARMATURE' or rig.name in names+remove)):
        raise ValueError('Invalid local collection or rig')
    old={n:bpy.data.objects.get(n) for n in names}
    retired=[bpy.data.objects[n] for n in remove]
    for obj in [x for x in old.values() if x]+retired:
        if obj.library or obj.mode!='OBJECT' or obj not in list(collection.objects):
            raise ValueError('Existing target must be local, in Object mode and in named collection')
    if any(o.users>1 or o.children for o in retired):
        raise ValueError('Cannot remove a referenced part')
    collections=('objects','meshes','armatures','materials','images','node_groups','actions','curves','collections','textures','cameras','lights')
    def ids():
        return {item for key in collections for item in getattr(bpy.data,key)}
    prior=ids()
    backups=[]
    thickness=[]
    try:
        with bpy.data.libraries.load(str(path),link=False) as (src,dst):
            if not set(names)<=set(src.objects):
                raise ValueError('Missing named objects in library')
            dst.objects=names.copy()
        incoming=dict(zip(names,dst.objects))
        if any(not x or x.type not in ('MESH','ARMATURE','CURVE') for x in incoming.values()):
            raise ValueError('Unsupported or missing part')
        def original(item):
            return re.sub(r'\.\d{3}$','',item.name)
        for obj in ids()-prior:
            if isinstance(obj,(bpy.types.Image,bpy.types.Material,bpy.types.Object,bpy.types.NodeTree)):
                if obj in incoming.values():
                    continue
                pool=(bpy.data.images if isinstance(obj,bpy.types.Image) else
                      bpy.data.materials if isinstance(obj,bpy.types.Material) else
                      bpy.data.objects if isinstance(obj,bpy.types.Object) else bpy.data.node_groups)
                match=pool.get(original(obj))
                if match in prior:
                    obj.user_remap(match)
        for name,part in incoming.items():
            prev=old[name]
            if prev and prev.type=='ARMATURE':
                if part.type!='ARMATURE' or list(prev.data.bones.keys())!=list(part.data.bones.keys()):
                    raise ValueError('Generated rig bone names changed. Use a new output name.')
                if any(o.name not in names and (o.parent==prev or
                       any(getattr(m,'object',None)==prev for m in o.modifiers)) for o in bpy.data.objects):
                    raise ValueError('Cannot replace a rig with unnamed dependents')
            if prev and (prev.type!=part.type or
                         [g.name for g in prev.vertex_groups]!=[g.name for g in part.vertex_groups]):
                raise ValueError('Incompatible replacement type or weight groups: '+name)
            if prev and d.get('keep_materials',True) and len(prev.material_slots)!=len(part.material_slots):
                raise ValueError('Material slot counts differ for '+name)
            if prev and d.get('keep_materials',True):
                for j,slot in enumerate(prev.material_slots):
                    part.data.materials[j]=slot.material
            if not prev and rig and part.type=='MESH':
                mods=[m for m in part.modifiers if m.type=='ARMATURE']
                if not mods:
                    mods=[part.modifiers.new('Armature','ARMATURE')]
                for mod in mods:
                    if mod.object not in incoming.values():
                        mod.object=rig
        for name,part in incoming.items():
            prev=old[name]
            if prev and prev.type=='MESH':
                if prev.data.shape_keys and not part.data.shape_keys:
                    raise ValueError('Would discard shape keys')
            if prev:
                part.user_remap(prev)
        for name,part in incoming.items():
            prev=old[name]
            if prev:
                backups.append((prev,prev.data,[(s.link,s.material) for s in prev.material_slots]))
                prev.data=part.data
                for mod in part.modifiers:
                    existing=prev.modifiers.get(mod.name)
                    if mod.type=='SOLIDIFY' and existing and existing.type=='SOLIDIFY':
                        thickness.append((existing,existing.thickness))
                        existing.thickness=mod.thickness
                if not d.get('keep_materials',True):
                    for a,b in zip(prev.material_slots,part.material_slots):
                        a.link=b.link
                        if b.link=='OBJECT':
                            a.material=b.material
            else:
                collection.objects.link(part)
        if any(bpy.data.objects.get(n)!=(old[n] or incoming[n]) for n in names):
            raise ValueError('Blender created an ambiguous duplicate')
        if any(signature(bpy.data.objects[n])!=v for n,v in check.items()):
            raise ValueError('Protected geometry changed')
    except Exception:
        for mod,value in thickness:
            mod.thickness=value
        for obj,mesh,slots in reversed(backups):
            obj.data=mesh
            for slot,(kind,mat) in zip(obj.material_slots,slots):
                slot.link=kind
                if kind=='OBJECT':
                    slot.material=mat
        bpy.data.batch_remove(ids=list(ids()-prior))
        raise
    for obj in retired:
        bpy.data.objects.remove(obj,do_unlink=True)
    for prev,data,_ in backups:
        if not data.users:
            name=data.name
            bpy.data.batch_remove(ids=[data])
            prev.data.name=name
    # Remove only unused IDs introduced by this append, including their dependencies.
    for _ in range(8):
        unused=[x for x in ids()-prior if not x.users]
        if not unused:
            break
        bpy.data.batch_remove(ids=unused)
    return dict(added=[n for n in names if not old[n]],replaced=[n for n in names if old[n]],
                removed=remove,protected=list(check))
