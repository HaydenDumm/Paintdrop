"""Geometry transport for the three rest-mesh Portrait tools.

Only stored coordinates, topology, names, expression keys and world transforms
are inputs. Material, rig and topology tools still use isolated .blend copies.
No .blend files or mesh replacements on this route.
"""
import hashlib
import importlib
import json

import bpy
import numpy as np

from . import jobs22

ACTIONS={'face_check':'check22','face_match':'face22','hair_fit':'scalp22'}


def supported(action):
    from pathlib import Path
    return (action in ACTIONS and ACTIONS[action]==jobs22.MODULES.get(action) and
            jobs22.SEARCH==[str(Path(jobs22.__file__).parent)])


def sources(action,d):
    scene=bpy.context.scene
    names=jobs22.named(d,action)
    if action=='face_match' and not d.get('teeth'):
        name='Teeth | '+d['head'].split(' | ',1)[-1]
        if name in scene.objects:
            names.append(name)
        elif name in bpy.data.objects:
            raise ValueError('Implicit teeth outside this scene')
    if action=='face_check':
        # This tool sees unnamed neighbours within one head-height. Use a
        # conservative box so a distant sculpt doesn't block a face check.
        head=scene.objects[d['head']]
        mesh=head.data
        basis=mesh.shape_keys.key_blocks[0].data if mesh.shape_keys else mesh.vertices
        M=np.array(head.matrix_world)
        p=jobs22.read(basis,'co',3).reshape(-1,3)@M[:3,:3].T+M[:3,3]
        h=max(np.ptp(p[:,2]),1e-6)
        lo,hi=p.min(0)-h,p.max(0)+h
        for o in scene.objects:
            if (o.type!='MESH' or o.hide_viewport or o.name not in bpy.context.view_layer.objects
                    or o.hide_get() or not len(o.data.polygons)):
                continue
            m=np.array(o.matrix_world)
            corners=np.array(o.bound_box)@m[:3,:3].T+m[:3,3]
            if (corners.max(0)>=lo).all() and (corners.min(0)<=hi).all():
                names.append(o.name)
    return [scene.objects[n] for n in dict.fromkeys(names)]


def blocks(mesh):
    yield mesh.vertices
    if mesh.shape_keys:
        for key in mesh.shape_keys.key_blocks:
            yield key.data


def coordinates(mesh):
    return np.stack([jobs22.read(items,'co',3).reshape(-1,3) for items in blocks(mesh)])


def capture(action,d):
    objects=sources(action,d)
    rows,coords,topo=[],{},{}
    scene=bpy.context.scene
    context=[scene.session_uid,bpy.context.view_layer.name,scene.get('pd21_forward') or '-Y']
    for o in objects:
        if o.type!='MESH' or o.mode!='OBJECT' or o.library or o.data.library:
            raise ValueError('Requires local rest mesh')
        m=o.data
        # Preserve aliasing of shared data by using the full scene for those jobs.
        if (action!='face_check' and m.session_uid in topo) or not len(m.vertices) or not len(m.polygons):
            raise ValueError('Use scene transport for linked data')
        world=np.array(o.matrix_world)
        gram=world[:3,:3].T@world[:3,:3]
        if np.max(abs(gram-np.diag(gram.diagonal())))>1e-6:
            raise ValueError('Use scene transport for shear')
        arrays=[jobs22.read(m.edges,'vertices',2,'i'),jobs22.read(m.loops,'vertex_index',1,'i'),
                jobs22.read(m.polygons,'loop_start',1,'i'),jobs22.read(m.loops,'edge_index',1,'i')]
        topology=hashlib.blake2b(digest_size=16)
        for a in arrays:
            topology.update(len(a).to_bytes(8,'little'))
            topology.update(a)
        topo[m.session_uid]=arrays
        p=coordinates(m)
        if not np.isfinite(p).all():
            raise FloatingPointError('Invalid coordinates')
        coords[o.name]=p
        rows.append(dict(name=o.name,uid=o.session_uid,mesh=m.session_uid,topology=topology.hexdigest(),
                         hidden=o.hide_viewport or o.name not in bpy.context.view_layer.objects or o.hide_get(),
                         keys=[k.name for k in m.shape_keys.key_blocks] if m.shape_keys else [],
                         world=world.tolist(),count=len(m.vertices)))
    return dict(scene=context,objects=rows),coords,topo


def digest(a):
    return hashlib.blake2b(a,digest_size=16).hexdigest()


def start(folder,action,d):
    from . import runner23
    layout,coords,topo=capture(action,d)
    mark=dict(layout=layout,shapes={n:digest(p) for n,p in coords.items()})

    def prepare(cache):
        arrays={}
        same=cache is not None and cache[0]==layout
        for i,row in enumerate(layout['objects']):
            name=row['name']
            p=coords[name]
            if same:
                old=cache[1][name]
                ids=np.flatnonzero(np.any(old!=p,axis=(0,2))).astype('i')
                if not ids.size:
                    continue
                arrays['i%d'%i]=ids
                arrays['p%d'%i]=p[:,ids]
            else:
                for a,tag in zip(topo[row['mesh']],'elsc'):
                    arrays[tag+str(i)]=a
                arrays['p%d'%i]=p
        jobs22.store(folder/'layout.json',dict(layout=layout,update=same))
        np.savez(folder/'input.npz',**arrays)
        return layout,coords

    p=runner23.launch('portrait',folder,prepare)
    return p,mark


def set_positions(m,p):
    for seq,a in zip(blocks(m),p):
        seq.foreach_set('co',np.ascontiguousarray(a).ravel())
    m.update()


def build(row,arrays,i):
    from mathutils import Matrix
    m=bpy.data.meshes.new(row['name'])
    p=arrays['p'+i]
    m.vertices.add(p.shape[1])
    m.vertices.foreach_set('co',p[0].ravel())
    m.edges.add(len(arrays['e'+i])//2)
    m.edges.foreach_set('vertices',arrays['e'+i])
    m.loops.add(len(arrays['l'+i]))
    m.loops.foreach_set('vertex_index',arrays['l'+i])
    m.loops.foreach_set('edge_index',arrays['c'+i])
    m.polygons.add(len(arrays['s'+i]))
    m.polygons.foreach_set('loop_start',arrays['s'+i])
    m.update()
    obj=bpy.data.objects.new(row['name'],m)
    bpy.context.scene.collection.objects.link(obj)
    obj.matrix_world=Matrix(row['world'])
    obj.hide_viewport=row['hidden']
    for name in row['keys']:
        obj.shape_key_add(name=name,from_mix=False)
    set_positions(m,p)


def hydrate(folder):
    request=json.loads((folder/'layout.json').read_text(encoding='utf8'))
    layout=request['layout']
    if not request['update']:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene['pd21_forward']=layout['scene'][2]
    with np.load(folder/'input.npz',allow_pickle=False) as arrays:
        for n,row in enumerate(layout['objects']):
            i=str(n)
            if not request['update']:
                build(row,arrays,i)
            elif 'i'+i in arrays:
                m=bpy.data.objects[row['name']].data
                p=coordinates(m)
                p[:,arrays['i'+i]]=arrays['p'+i]
                set_positions(m,p)
    bpy.context.view_layer.update()
    return layout


def run(folder):
    request=json.loads((folder/'request.json').read_text(encoding='utf8'))
    action=request['action']
    layout=hydrate(folder)
    module=importlib.import_module('pdworker.'+ACTIONS[action])
    objects=bpy.data.objects
    old={} if action=='face_check' else {r['name']:coordinates(objects[r['name']].data) for r in layout['objects']}
    changes,arrays=[],{}
    report=module.run(action,dict(request['design'],_folder=str(folder)))
    for name,p in old.items():
        mesh=objects[name].data
        q=coordinates(mesh)
        if q.shape!=p.shape or not np.isfinite(q).all():
            raise ValueError('Unexpected geometry for '+name)
        ids=np.flatnonzero(np.any(p!=q,axis=(0,2))).astype('i')
        if ids.size:
            i=str(len(changes))
            changes.append(dict(mode='delta',object=name,vertices=len(ids)))
            arrays['i'+i],arrays['old'+i],arrays['new'+i]=ids,p[:,ids],q[:,ids]
            # The next command must start from the artist's input, never a preview.
            set_positions(mesh,p)
    if changes:
        np.savez(folder/'output.npz',**arrays)
    jobs22.store(folder/'result.json',dict(changes=changes,report=jobs22.tidy(report)))


def check(j,apply=False):
    """Validate every dependency and every patch before changing any coordinates."""
    marker=j['marker']
    try:
        layout,coords,_=capture(j['action'],j['design'])
    except (KeyError,ValueError,RuntimeError):
        return 'portrait inputs'
    if layout!=marker['layout']:
        return 'portrait layout'
    changes=j['result']['changes']
    targets={c['object'] for c in changes}
    for name,p in coords.items():
        if name not in targets and digest(p)!=marker['shapes'][name]:
            return name
    if not changes:
        return ''
    writes=[]
    with np.load(j['folder']/'output.npz',allow_pickle=False) as arrays:
        for n,c in enumerate(changes):
            name=c['object']
            i=str(n)
            ids,src,dst=arrays['i'+i],arrays['old'+i],arrays['new'+i]
            p=coords[name]
            m=bpy.context.scene.objects[name].data
            if (ids.ndim!=1 or not ids.size or len(ids)!=c['vertices'] or ids.dtype.kind not in 'iu'
                    or ids.min()<0 or ids.max()>=p.shape[1]
                    or src.shape!=dst.shape or not np.isfinite(dst).all() or not np.array_equal(p[:,ids],src)):
                return name
            mask=m.attributes.get('.sculpt_mask')
            if mask and np.any(jobs22.read(mask.data,'value',1)[ids]>0):
                return name+' mask'
            if any(ob.mode!='OBJECT' for ob in bpy.data.objects if ob.data==m):
                return name
            writes.append((m,ids,dst,p))
    if apply:
        for m,ids,dst,p in writes:
            if len(ids)<128:
                for seq,a in zip(blocks(m),dst):
                    for idx,v in zip(ids,a):
                        seq[int(idx)].co=v
                m.update()
            else:
                p[:,ids]=dst
                set_positions(m,p)
    return ''
