"""Small revision history, sparse change summaries and guarded restore."""
import json
import os
import shutil
import time

import bpy
import numpy as np

from . import bridge

_seen = {}


def changes(obj,geo,rev,since,meta):
    last = _seen.get(since)
    # Keep at most four recent snapshots, under 24 MB total.
    if rev not in _seen and len(geo['v'])<=350000:
        if len(_seen)>=4:
            _seen.pop(next(iter(_seen)))
        _seen[rev] = (meta,geo['v'],geo['mask'])
    if last and last[0]==meta:
        moved = np.flatnonzero(np.any(last[1]!=geo['v'],axis=1))
        masked = int(np.count_nonzero(last[2]!=geo['mask']))
        result = dict(revision=rev,moved=len(moved),masked=masked)
        if len(moved):
            p = geo['v'][moved]
            result['bounds'] = [[round(float(v),5) for v in point] for point in (p.min(0),p.max(0))]
        return result


def checkpoint(key,job,indices=None,before=None,after=None):
    # Data-only local recovery. Never load or save the live .blend on apply.
    root = bridge.INFO_FILE.parent/'recovery'
    root.mkdir(exist_ok=True,parents=True)
    folder = root/(str(time.time_ns())+'-'+key)
    folder.mkdir()
    meta = dict(version=1,object=job['name'],file=bpy.data.filepath,action=job['options']['action'],
                revision=job['revision'],job=key)
    if indices is not None:
        np.savez(folder/'patch.npz',indices=indices,before=before,after=after)
    else:
        meta.update(slot=job['options']['slot'],material=job['mat_name'])
        for name in job['maps']:
            f = job['path']/(name+'.npy')
            try:
                os.link(f,folder/f.name)
            except OSError:
                shutil.copyfile(f,folder/f.name)
    (folder/'paintdrop.json').write_text(json.dumps(meta),encoding='utf8')
    job['checkpoint'] = folder
    # Restrict cleanup to this extension's generated files.
    for old in sorted(root.glob('[0-9]*-??????????'))[:-4]:
        if not old.is_dir() or old.is_symlink() or old.resolve().parent!=root.resolve() or not (old/'paintdrop.json').is_file():
            continue
        for filename in ('patch.npz','color.npy','normal.npy','paintdrop.json'):
            try:
                (old/filename).unlink(missing_ok=True)
            except OSError:
                pass
        try:
            old.rmdir()
        except OSError:
            pass


def rollback(obj,job,geometry,digest,images,pixels):
    mesh = obj.data
    if not job.get('applied') or job.get('reverted'):
        raise ValueError('Choose an applied job')
    if job['options']['action'] in ('polish','face_fit','silhouette','refit'):
        if obj.mode!='OBJECT' or mesh.shape_keys:
            raise ValueError('Rollback requires Object mode without shape keys')
        now = geometry(mesh)
        from .live import topology
        if (topology(mesh) if job['options']['action'] in ('face_fit','refit','silhouette') else digest(now['f']))!=job['revision']:
            raise ValueError('Topology changed')
        with np.load(job['checkpoint']/'patch.npz') as patch:
            ids = patch['indices']
            if not np.array_equal(now['v'][ids],patch['after']):
                raise ValueError('Later edits touch the patch. Kept your edits.')
            now['v'][ids] = patch['before']
        mesh.vertices.foreach_set('co',now['v'].ravel())
        mesh.update()
    else:
        slot = job['options']['slot']
        mat = mesh.materials[slot]
        old = bpy.data.materials.get(job['mat_name'])
        if obj.material_slots[slot].link!='DATA':
            raise ValueError('Slot changed. Kept your edits.')
        if not old or old.session_uid!=job['material'] or not mat or mat.session_uid!=job['installed']:
            raise ValueError('Material changed. Kept your edits.')
        if material_key(mat,digest,pixels)!=job['painted']:
            raise ValueError('Texture changed. Kept your paint.')
        mesh.materials[slot] = old
    job['reverted'] = True
    return {'state':'reverted'}


def material_key(mat,digest,pixels):
    nodes = mat.node_tree.nodes
    def default(socket):
        v = getattr(socket,'default_value',None)
        try:
            return tuple(v)
        except TypeError:
            return str(v)
    graph = [(node.name,node.type,node.mute,tuple(default(s) for s in node.inputs if not s.is_linked))
             for node in nodes]
    links = sorted((e.from_node.name,e.from_socket.identifier,e.to_node.name,e.to_socket.identifier)
                   for e in mat.node_tree.links)
    return graph,links,[(n.name,n.image.session_uid,digest(pixels(n.image))) for n in nodes
            if n.type=='TEX_IMAGE' and n.image and n.image.source in ('FILE','GENERATED')
            and n.image.size[0]*n.image.size[1]<=4096**2 and not n.image.is_float]
