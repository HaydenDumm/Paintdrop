"""Live Studio. Main-thread snapshots, compact jobs and guarded, reversible commits."""
import json
import math
import tempfile
import time
import uuid
from pathlib import Path

import bpy
import numpy as np

from . import after, runner
from .session import session

_jobs = {}
_cache = {}
BRUSHES = {'polish','move','scale'}
OPS = BRUSHES | {'material','translate','inspect','validate'}
SOCKETS = {'color':'Base Color','metallic':'Metallic','roughness':'Roughness'}


def close():
    for j in _jobs.values():
        dispose(j)
    _jobs.clear()
    for tmp in _cache.values():
        tmp.cleanup()
    _cache.clear()


def dispose(j):
    if j.get('proc'):
        j['proc'].cancel()
    j['tmp'].cleanup()


def snapshot(uid, geo):
    # One reader at a time, enforced before touching any mapped file. The worker
    # releases its maps before publishing result.json. All jobs own their baselines.
    if uid in _cache:
        # Keep all meshes of this batch resident until the worker has read them.
        _cache[uid] = _cache.pop(uid)
    else:
        if len(_cache)>=8:
            _cache.pop(next(iter(_cache))).cleanup()
        _cache[uid] = tempfile.TemporaryDirectory(prefix='pd23-',ignore_cleanup_errors=True)
    folder = Path(_cache[uid].name)
    sent = 0
    for key,values in geo.items():
        path = folder/(key+'.npy')
        if path.exists():
            old = np.load(path, mmap_mode='r+')
            try:
                if old.shape==values.shape and old.dtype==values.dtype:
                    changed = np.any(old!=values, axis=1) if values.ndim==2 else old!=values
                    if changed.any():
                        old[changed] = values[changed]
                        sent += int(changed.sum())*values.strides[0]
                    continue
            finally:
                del old
        np.save(path,values)
        sent += values.nbytes
    return str(folder),sent


def number(value, lo, hi):
    if isinstance(value,bool) or not isinstance(value,(float,int)) or not math.isfinite(value) or not lo<=value<=hi:
        raise ValueError('Expected finite number in [%g, %g]'%(lo,hi))
    return float(value)


def vec(value, lo=-1e6, hi=1e6):
    if not isinstance(value,(list,tuple)) or len(value)!=3:
        raise ValueError('Expected XYZ triple')
    return [number(i,lo,hi) for i in value]


def brush(obj, spec):
    op = spec['op']
    region = spec.get('region','')
    center,radius = spec.get('center'),spec.get('radius')
    if center is None:
        raise ValueError('Supply a named region or a local brush center and radius')
    if not isinstance(spec.get('symmetry',False),bool):
        raise ValueError('Expected boolean symmetry')
    cmd = dict(op=op,object=obj.name,region=region,center=vec(center),
               radius=number(radius,1e-9,1e6),symmetry=spec.get('symmetry',False),
               strength=number(spec.get('strength',.52 if op=='polish' else 1.),0,1))
    if op=='move':
        cmd['offset'] = vec(spec['offset'])
    if op=='scale':
        cmd['factor'] = vec(spec['factor'],.25,4.)
    if op=='polish':
        from . import live
        cmd['learned'] = live.memory()[1].get('polish:'+(region or obj.name),{}).get('learned',{})
    return cmd


def socket(obj,slot,field,shared):
    from .materials import shader
    mat = obj.material_slots[slot].material if 0<=slot<len(obj.material_slots) else None
    bs = shader(mat) if mat else None
    if not bs or mat.library or mat.node_tree.library:
        raise ValueError('Choose a local Principled material')
    if not shared and (mat.users>1 or (obj.material_slots[slot].link=='DATA' and obj.data.users>1)):
        raise ValueError('Shared material or mesh. Use design.shared=true to edit all instances.')
    port = bs.inputs[SOCKETS[field]]
    if port.is_linked:
        raise ValueError('Choose an unlinked shader input')
    return (mat.session_uid,bs.name,field),port


def protect(j):
    from . import brief22
    protected = brief22.protected(j['brief'])
    if not protected:
        return
    for item in j['targets']:
        if not (item['brushes'] or item['fields'] or 'location' in item):
            continue
        for name in protected:
            other = bpy.data.objects.get(name)
            if not other:
                continue
            if name==item['name'] or (item['brushes'] and other.data and other.data.session_uid==item['mesh']):
                raise ValueError('Protected by character brief: '+name)
            mats = {s.material.session_uid for s in other.material_slots if s.material}
            if any(field[2][0] in mats for field in item['fields']):
                raise ValueError('Protected material on '+name)


def key_guards(m,geo,brushes):
    # A sculpt of an expression key can leave the basis itself unchanged.
    from . import live
    inside = np.zeros(len(geo['v']),bool)
    for b in brushes:
        center = np.asarray(b['center'])
        for _ in range(2 if b['symmetry'] else 1):
            d = geo['v']-center
            inside |= np.einsum('ij,ij->i',d,d)<=b['radius']**2
            center[0] *= -1
    region = np.flatnonzero(inside)
    hashes = [live.digest(live.array(k.data,'co',3)[region]) for k in m.shape_keys.key_blocks]
    return region,hashes


def plan(data,j):
    from . import live
    design = data.get('design') or {}
    steps = design.get('steps')
    if not isinstance(steps,list) or not 1<=len(steps)<=24:
        raise ValueError('Supply 1 to 24 design.steps')
    shared = j['shared'] = design.get('shared') is True
    j['brief'] = {k:design[k] for k in ('character','never_change') if k in design}
    targets = {}
    fields = set()
    for spec in steps:
        if not isinstance(spec,dict) or spec.get('op') not in OPS:
            raise ValueError('Choose '+', '.join(sorted(OPS)))
        op = spec['op']
        allowed = {'op','object'}
        if op in BRUSHES:
            allowed.update({'center','radius','region','symmetry','strength'})
        if op in ('move','translate'):
            allowed.add('offset')
        if op=='scale':
            allowed.add('factor')
        if op=='material':
            allowed.update({'slot',*SOCKETS})
        if set(spec)-allowed:
            raise ValueError('Unknown step fields: '+str(sorted(set(spec)-allowed)))
        obj = live.target(spec.get('object',data.get('object')))
        if obj.library or obj.data.library or obj.data.is_editmode:
            raise ValueError('Use a local object')
        m = obj.data
        item = targets.setdefault(obj.name,dict(name=obj.name,uid=obj.session_uid,mesh=m.session_uid,
                                                 brushes=[],fields=[],checks=[]))
        if op in BRUSHES:
            if not shared and m.users!=1:
                raise ValueError('Shared mesh. Use design.shared=true to edit all instances.')
            if m.shape_keys and (not m.shape_keys.use_relative or m.shape_keys.library):
                raise ValueError('Use relative local shape keys')
            if 'center' not in spec and spec.get('region'):
                from .anatomy23 import brush_bounds
                balls = brush_bounds(obj,spec['region'])
                for center,radius in (balls[:1] if spec.get('symmetry') else balls):
                    item['brushes'].append(brush(obj,dict(spec,center=center,radius=spec.get('radius',radius))))
            else:
                item['brushes'].append(brush(obj,spec))
        elif op=='translate':
            if 'location' in item or any(obj.lock_location) or obj.constraints:
                raise ValueError('Choose one unlocked, unconstrained object offset')
            start = np.array(obj.location)
            item['location'] = (start,(start+vec(spec['offset'])).astype('f'))
        elif op=='material':
            if not set(spec).intersection(SOCKETS):
                raise ValueError('Specify color, metallic or roughness')
            if type(spec.get('slot',0)) is not int:
                raise ValueError('Expected integer slot')
            idx = int(number(spec.get('slot',0),0,len(obj.material_slots)-1))
            for field in SOCKETS:
                if field not in spec:
                    continue
                token,port = socket(obj,idx,field,shared)
                if token in fields:
                    raise ValueError('Duplicate material change')
                fields.add(token)
                new = vec(spec[field],0,1)+[port.default_value[3]] if field=='color' else number(spec[field],0,1)
                item['fields'].append((idx,field,token,np.array(port.default_value),np.asarray(new,dtype='f')))
        else:
            item['checks'].append(op)
    j['targets'] = list(targets.values())
    protect(j)
    if sum(bool(t['brushes']) for t in targets.values())>8:
        raise ValueError('Batch up to eight mesh edits')
    seen = set()
    vertices = 0
    for item in targets.values():
        obj = live.target(item['name'])
        m = obj.data
        if 'inspect' in item['checks']:
            item['info'] = dict(count=len(m.vertices),triangles=len(m.loop_triangles),mode=obj.mode)
        if not item['brushes'] and 'validate' not in item['checks']:
            continue
        vertices += len(m.vertices)
        if vertices>650000 or len(m.loop_triangles)>1000000:
            raise ValueError('Isolate a smaller part')
        geo = live.geometry(m)
        if 'validate' in item['checks']:
            if not np.isfinite(geo['mask']).all():
                raise ValueError('Invalid sculpt mask')
            item['validated'] = True
        if item['brushes']:
            if m.session_uid in seen:
                raise ValueError('Address shared geometry through a single object')
            seen.add(m.session_uid)
            if m.shape_keys:
                item['guards'] = key_guards(m,geo,item['brushes'])
            item.update(geo=geo,topo=live.topology(m),users=m.users,
                        linked=sorted(o.session_uid for o in bpy.data.objects if o.data==m),
                        keys=tuple(k.name for k in m.shape_keys.key_blocks) if m.shape_keys else ())


def submit(data):
    runner.tick()
    if runner._active or session.stroke_pending():
        return dict(state='busy')
    if len(_jobs)>=6:
        expired = next((k for k,v in _jobs.items() if v['state'] in ('applied','reverted','failed','conflict','checked')),None)
        if not expired:
            raise ValueError('Apply or cancel pending Live Studio previews')
        dispose(_jobs.pop(expired))
    key = 'ls-'+uuid.uuid4().hex[:10]
    j = dict(key=key,state='running',auto=data.get('confirmed') is True,detail=bool(data.get('detail')),
             sent=0,received=0,started=time.monotonic())
    plan(data,j)
    j['tmp'] = tempfile.TemporaryDirectory(prefix='live23-',ignore_cleanup_errors=True)
    folder = j['folder'] = Path(j['tmp'].name)
    try:
        work = []
        for item in j['targets']:
            if not item['brushes']:
                continue
            cache,n = snapshot(item['mesh'],item['geo'])
            work.append(dict(cache=cache,brushes=item['brushes']))
            j['sent'] += n
        if work:
            (folder/'options.json').write_text(json.dumps(dict(action='live',targets=work),allow_nan=False))
            j['proc'] = runner.launch(folder)
        _jobs[key] = j
    except Exception:
        dispose(j)
        raise
    return poll(j)


def collect(j):
    proc = j.get('proc')
    if proc and proc.poll() is None:
        return
    folder = j['folder']
    if proc and proc.code:
        err = folder/'error.txt'
        raise ValueError(err.read_text(encoding='utf8').strip().splitlines()[-1][:200] if err.exists() else proc.error)
    report = json.loads((folder/'result.json').read_text()) if proc else {}
    index = 0
    dirty = False
    for item in j['targets']:
        dirty |= bool('location' in item or item['fields'])
        if not item['brushes']:
            continue
        with np.load(folder/('patch%d.npz'%index)) as patch:
            ids,points = patch['ids'],patch['points']
        geo = item['geo']
        if (ids.ndim!=1 or points.shape!=(len(ids),3) or not np.isfinite(points).all()
                or (ids<0).any() or (ids>=len(geo['v'])).any() or (np.diff(ids)<=0).any()):
            raise ValueError('Invalid vertex patch')
        item['ids'],item['points'] = ids,points
        item['tested'] = report['patches'][index]['faces']
        j['received'] += ids.nbytes+points.nbytes
        dirty |= len(ids)>0
        index += 1
    j['state'] = 'ready' if dirty else 'checked'
    j['worker_ms'] = report.get('worker_ms',0)

def active(obj):
    # A second persona can share the sculpted data even in Object mode.
    return obj.mode!='OBJECT' or (obj.data.users>1 and any(
        other.mode!='OBJECT' and other.data==obj.data for other in bpy.data.objects if other.type=='MESH'))


def preflight(j,back):
    from . import live
    protect(j)
    writes = []
    preserved = 0
    for item in j['targets']:
        if not (item['brushes'] or item['fields'] or 'location' in item):
            continue
        obj = live.target(item['name'])
        m = obj.data
        if (obj.session_uid,m.session_uid)!=(item['uid'],item['mesh']) or obj.library or m.library:
            raise ValueError('Object or mesh replaced')
        if active(obj):
            return None,0
        if 'location' in item:
            src,dst = item['location'][::(-1 if back else 1)]
            if any(obj.lock_location) or obj.constraints or not np.array_equal(src,obj.location):
                raise ValueError('Object transform changed')
            writes.append(('location',obj,None,src,dst))
        for slot,field,token,old,new in item['fields']:
            ident,port = socket(obj,slot,field,j['shared'])
            src,dst = (new,old) if back else (old,new)
            if token!=ident or not np.array_equal(src,port.default_value):
                raise ValueError('Material changed')
            writes.append(('default_value',port,None,src,dst))
        if not item['brushes']:
            continue
        keys = list(m.shape_keys.key_blocks) if m.shape_keys else []
        if (m.users!=item['users'] or live.topology(m)!=item['topo'] or len(m.vertices)!=len(item['geo']['v'])
                or sorted(o.session_uid for o in bpy.data.objects if o.data==m)!=item['linked']
                or tuple(k.name for k in keys)!=item['keys'] or (keys and not m.shape_keys.use_relative)):
            raise ValueError('Mesh layout, users or shape keys changed')
        geo = item['geo']
        ids = item['ids']
        if not len(ids):
            continue
        src,dst = geo['v'][ids],item['points']
        if back:
            src,dst = dst,src
        now = live.array(m.vertices,'co',3)
        mask = m.attributes.get('.sculpt_mask')
        values = live.array(mask.data,'value',1).ravel() if mask else np.zeros(len(now),'f')
        changed = (now!=geo['v']).any(1)
        changed[ids] = (now[ids]!=src).any(1)
        changed |= values!=geo['mask']
        if changed.any():
            preserved += int(changed.sum())
            f = geo['f']
            touching = f[changed[f].any(1)]
            moved = np.zeros(len(now),bool)
            moved[ids] = True
            if changed[ids].any() or moved[touching].any():
                raise ValueError('Artist edit overlaps brush or its border')
            # A disconnected surface may have moved into the brush. Recheck
            # only if its bounds intersect the proposed sweep.
            near = now[touching]
            bounds = np.vstack([src,dst])
            if ((near.max(1)>=bounds.min(0)) & (near.min(1)<=bounds.max(0))).all(1).any():
                from .patches23 import validate
                candidate = now.copy()
                candidate[ids] = dst
                validate(now,candidate,f,moved)
        writes.append(('mesh',m,ids,src,dst))
        # Shift all relative expressions by the same displacement. Preserve
        # the exact original floats for rollback. Never edit an active key.
        if keys:
            if not np.array_equal(live.array(keys[0].data,'co',3)[ids],src):
                raise ValueError('Basis changed')
            if not back:
                item['key_patch'] = []
            for n,key in enumerate(keys):
                current = live.array(key.data,'co',3)
                points = current[ids]
                if not back:
                    region,hashes = item['guards']
                    if live.digest(current[region])!=hashes[n]:
                        raise ValueError('Expression changed inside brush')
                if back:
                    prior,expected = item['key_patch'][n]
                    if not np.array_equal(points,expected):
                        raise ValueError('Expression changed')
                    target = prior
                else:
                    target = dst if not n else points+(dst-src)
                    item['key_patch'].append((points,target))
                writes.append(('key',key,ids,points,target))
    return writes,preserved


def write(entry,restore=False):
    kind,obj,ids,src,dst = entry
    value = src if restore else dst
    if kind in ('mesh','key'):
        seq = obj.vertices if kind=='mesh' else obj.data
        # Thousands of RNA key assignments each invalidate the same animation
        # graph. Merge the sparse reply into fresh local data in one Blender call.
        if kind=='key' and len(ids)>64:
            from . import live
            current = live.array(seq,'co',3)
            current[ids] = value
            seq.foreach_set('co',current.ravel())
        else:
            for idx,point in zip(ids,value):
                seq[int(idx)].co = point
    else:
        setattr(obj,kind,value.tolist())


def commit(j,back=False):
    if session.stroke_pending() or bpy.context.mode not in ('OBJECT','SCULPT'):
        return False
    writes,kept = preflight(j,back)
    if writes is None:
        return False
    completed = []
    try:
        for entry in writes:
            completed.append(entry)
            write(entry)
    except Exception:
        for entry in reversed(completed):
            write(entry,True)
        raise
    finally:
        for kind,obj,*rest in writes:
            if kind=='mesh':
                obj.update()
    j['state'] = 'reverted' if back else 'applied'
    j['kept'] = kept
    if writes:
        after.changed()
    return True


def report(j,detail=False):
    out = dict(job=j['key'],state=j['state'])
    if j.get('reason'):
        out['reason'] = j['reason']
    if j.get('kept'):
        out['preserved'] = j['kept']
    if j['state'] not in ('running','failed'):
        rows = {}
        for item in j['targets']:
            row = dict(item.get('info',{}))
            if 'ids' in item:
                row.update(changed=len(item['ids']),checked=item['tested'])
            if item['fields']:
                row['material'] = [x[1] for x in item['fields']]
            if 'location' in item:
                row['translated'] = True
            if item.get('validated'):
                row['finite'] = True
            rows[item['name']] = row
        out['objects'] = rows
    if detail or j['detail']:
        out.update(sent=j['sent'],received=j['received'],warm=bool(j.get('proc') and j['proc'].warm),
                   worker_ms=j.get('worker_ms'),elapsed_ms=round((time.monotonic()-j['started'])*1000))
    return out


def poll(j,detail=False):
    try:
        if j['state']=='running':
            collect(j)
        if j['auto'] and j['state'] in ('waiting','ready'):
            j.pop('reason',None)
            if not commit(j):
                j.update(state='waiting',reason='Target is active. Release it and apply again.',auto=False)
    except Exception as exc:
        j.update(state='failed' if j['state']=='running' else 'conflict',reason=str(exc)[:200],auto=False)
    return report(j,detail)


def dispatch(data):
    action = data['action']
    if action=='live':
        return submit(data)
    key = data['job']
    if key not in _jobs:
        raise ValueError('Unknown or expired Live Studio batch')
    j = _jobs[key]
    if action=='status':
        return poll(j,data.get('detail'))
    if action=='cancel':
        if j['state']=='applied':
            raise ValueError('Use rollback for an applied batch')
        dispose(_jobs.pop(key))
        return dict(job=key,state='cancelled')
    if action=='apply':
        if data.get('confirmed') is not True:
            raise ValueError('Confirm the preview with confirmed=true')
        j['auto'] = True
        return poll(j)
    if action=='rollback' and j['state']=='applied':
        try:
            if not commit(j,True):
                return dict(state='waiting',job=key,reason='Target in use')
        except Exception as exc:
            return dict(state='conflict',job=key,reason=str(exc)[:200])
        return report(j)
    raise ValueError('Unsupported Live Studio job operation')
