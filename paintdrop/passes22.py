"""improve: measure, repair the worst fault, measure again, keep it only when it helped. At most six passes.

Works on the current scene (a disposable snapshot). A repair that did not help is undone exactly:
the object gets its untouched mesh back and everything the repair created is removed.
"""
import importlib
import json
import time

import bpy
import numpy as np

LIMIT=6
MODULES={'hair_fit':'scalp22','hair_root':'scalp22','mouth':'face22','face_match':'face22'}
POOLS=('objects','meshes','curves','materials','images','textures','node_groups','armatures','collections','shape_keys')
OWN={'passes','settings','character','never_change','max_seconds'}   # fields for improve itself


def _module(name):
    # Looked up at call time, so a test can put its own module in the package.
    return importlib.import_module('.'+name,__package__)


# ---- exact undo ----------------------------------------------------------------------------------------------------

class Keep:
    """In-memory copies of every mesh of the scene and the state around it."""

    def __init__(self):
        self.pools={p:{x.session_uid for x in getattr(bpy.data,p)} for p in POOLS}
        self.rows=[]
        copies={}
        for obj in bpy.context.scene.objects:
            if obj.type!='MESH':
                continue
            mesh=obj.data
            if mesh.session_uid not in copies:
                spare=mesh.copy()
                copies[mesh.session_uid]=(mesh,spare,mesh.name,mesh.shape_keys.name if mesh.shape_keys else None)
            self.rows.append((obj,mesh,obj.matrix_basis.copy(),obj.parent,obj.matrix_parent_inverse.copy(),
                              [m.name for m in obj.modifiers],obj.hide_viewport,obj.active_shape_key_index,
                              obj.show_only_shape_key))
        self.copies=list(copies.values())

    def changed(self, names):
        """Which of these objects no longer have the geometry they started with."""
        spares={mesh.session_uid:spare for mesh,spare,_,_ in self.copies}
        out=[]
        for obj,mesh,basis,*_ in self.rows:
            if obj.name in names and (obj.data!=mesh or obj.matrix_basis!=basis or not _same(mesh,spares[mesh.session_uid])):
                out.append(obj.name)
        return out

    def restore(self):
        spare_of={mesh.session_uid:spare for mesh,spare,_,_ in self.copies}
        old=[]
        _retarget({mesh.shape_keys.session_uid:spare.shape_keys for mesh,spare,_,key in self.copies
                   if key and mesh.shape_keys})
        for obj,mesh,basis,parent,inverse,modifiers,hidden,active,only in self.rows:
            obj.data=spare_of[mesh.session_uid]
            if obj.parent!=parent:
                obj.parent=parent
            obj.matrix_parent_inverse=inverse
            obj.matrix_basis=basis
            for mod in [m for m in obj.modifiers if m.name not in modifiers]:
                obj.modifiers.remove(mod)
            obj.hide_viewport=hidden
            obj.active_shape_key_index=active
            obj.show_only_shape_key=only
        for mesh,spare,name,key in self.copies:
            mesh.user_remap(spare)
            old.append((mesh.session_uid,spare,name,key))
            mesh.name=name+' old'
        gone={uid for uid,*_ in old}
        for mesh in [m for m in bpy.data.meshes if m.session_uid in gone]:
            bpy.data.meshes.remove(mesh)
        for _,spare,name,key in old:
            spare.name=name
            if key and spare.shape_keys:
                spare.shape_keys.name=key
        spares={s.session_uid for _,s,_,_ in old}|{s.shape_keys.session_uid for _,s,_,_ in old if s.shape_keys}
        self._drop(spares)
        bpy.context.view_layer.update()

    def _drop(self, keep):
        for pool in POOLS[:-1]:     # shape keys go with their mesh
            data=getattr(bpy.data,pool)
            for item in [x for x in data if x.session_uid not in self.pools[pool] and x.session_uid not in keep]:
                data.remove(item)

    def forget(self):
        for _,spare,_,_ in self.copies:
            bpy.data.meshes.remove(spare)


def _retarget(keys):
    """Drivers that read a shape key block (lashes that follow the lids) go over to the restored block."""
    if not keys:
        return
    owners=[*bpy.data.shape_keys,*bpy.data.objects,*bpy.data.armatures,*bpy.data.materials]
    owners+=[m.node_tree for m in bpy.data.materials if m.node_tree]
    for owner in owners:
        for curve in owner.animation_data.drivers if owner.animation_data else ():
            for variable in curve.driver.variables:
                for target in variable.targets:
                    if target.id and target.id.session_uid in keys:
                        target.id=keys[target.id.session_uid]


def _same(a, b):
    if (len(a.vertices),len(a.edges),len(a.polygons))!=(len(b.vertices),len(b.edges),len(b.polygons)):
        return False
    ka,kb=a.shape_keys,b.shape_keys
    if [k.name for k in ka.key_blocks]!=[k.name for k in kb.key_blocks] if ka and kb else bool(ka)!=bool(kb):
        return False
    pairs=[(a.vertices,b.vertices)]
    if ka:
        pairs+=[(x.data,y.data) for x,y in zip(ka.key_blocks,kb.key_blocks)]
    for x,y in pairs:
        p,q=np.empty(len(x)*3,np.float32),np.empty(len(y)*3,np.float32)
        x.foreach_get('co',p); y.foreach_get('co',q)
        if not np.array_equal(p,q):
            return False
    return True


# ---- judging -------------------------------------------------------------------------------------------------------

def _levels(report):
    """fault id -> (worst severity, sum, how many are worse than 0.2)"""
    out={}
    for f in report['faults']:
        s=float(f['severity'])
        worst,total,many=out.get(f['id'],(0.,0.,0))
        out[f['id']]=(max(worst,s),total+s,many+(s>.2))
    return out


def verdict(before, after, fault):
    """None when the repair of this fault may stay, else the reason to undo it."""
    a,b=_levels(before),_levels(after)
    was,now=a[fault],b.get(fault,(0.,0.,0))
    if not (now[0]<was[0]-.005 or now[0]<=was[0]+1e-6 and now[1]<was[1]-.005):
        return 'no gain'
    for name,(worst,_,many) in b.items():
        old=a.get(name,(0.,0.,0))
        if name!=fault and worst>.2 and (name not in a or many>old[2] or worst-old[0]>.2):
            return 'new fault '+name
    rise=after['score']-before['score']
    if before['score']<=0:      # A very poor head sits at zero. There the sum of all faults tells more.
        rise=max(rise,30*(sum(v[1] for v in a.values())-sum(v[1] for v in b.values())))
    if rise<1:
        return 'score rose less than 1'
    return None


def _brief_fault(f):
    out={k:f.get(k) for k in ('id','severity','value','limit','unit')}
    for k in ('severity','value','limit'):
        if isinstance(out[k],float):
            out[k]=round(out[k],3)
    if f.get('note'):
        out['note']=str(f['note'])[:120]
    if not f.get('fix'):
        out['fix']='by hand'
    return out


# ---- the loop ------------------------------------------------------------------------------------------------------

def _whole_mouth(fault, faults):
    """Faults of a mouth hang together: without the skin in front one looks into an empty head. One repair takes them all."""
    if fault['fix']['action']!='mouth':
        return {}
    want=[]
    for f in faults:
        if (f.get('fix') or {}).get('action')=='mouth':
            want+=[p for p in (f['fix'].get('design') or {}).get('parts') or [] if p not in want]
    return {'parts':want+(['bag'] if 'membrane' in want and 'bag' not in want else [])} if want else {}


def _fix_design(fault, design, faults=(), worn=()):
    """Rule settings are defaults, the measured fix goes over them, the caller's own settings go over both."""
    brief=_module('brief22')
    out={k:v for k,v in design.items() if k not in OWN}
    out.update(brief.rule_for(fault['id']))
    out.update(fault['fix'].get('design') or {})
    out.update(_whole_mouth(fault,faults))
    if worn and out.get('mode')=='fringe':
        out['follow']=worn      # Pins and clips keep their place on the lock.
    out.update((design.get('settings') or {}).get(fault['id']) or {})
    return out


def _adopt(action, result, design):
    """Meshes that a kept repair created take part in the next check."""
    made=[n for n in (result or {}).get('created') or [] if n in bpy.data.objects]
    if MODULES[action]=='scalp22' and made:
        hair=design.get('hair') or []
        design['hair']=list(dict.fromkeys(([hair] if isinstance(hair,str) else list(hair))+made))
    elif not design.get('teeth'):
        teeth=next((n for n in made if 'teeth' in n.lower()),None)
        if teeth:
            design['teeth']=teeth


def improve(design):
    began=time.perf_counter()
    design=dict(design)
    if not design.get('head'):
        raise ValueError('Name the head mesh')
    passes=design.get('passes',4)
    if isinstance(passes,bool) or not isinstance(passes,int) or not 1<=passes<=LIMIT:
        raise ValueError('passes is a whole number from 1 to %d'%LIMIT)
    budget=float(design.get('max_seconds',90))
    check=lambda:_module('check22').run('face_check',{k:v for k,v in design.items() if k not in OWN})
    keep_out=_module('brief22').protected(design)
    first=now=check()
    log,failed,created,learned=[],set(),[],[]
    misses=0
    stop='pass limit'
    for number in range(1,passes+1):
        if now['ok']:
            stop='all checks pass'
            break
        if time.perf_counter()-began>budget:
            stop='time limit'
            break
        todo=[f for f in now['faults'] if f.get('fix') and f['fix'].get('action') in MODULES and f['id'] not in failed]
        if not todo:
            stop='nothing left that can be repaired automatically'
            break
        fault=max(todo,key=lambda f:f['severity'])
        action=fault['fix']['action']
        sent=_fix_design(fault,design,now['faults'],(now.get('metrics') or {}).get('worn_in_hair'))
        start=time.perf_counter()
        keep=Keep()
        result=after=None
        held=dict(design)
        try:
            result=_module(MODULES[action]).run(action,json.loads(json.dumps(sent)))
            bpy.context.view_layer.update()
            touched=keep.changed(keep_out) if keep_out else []
            if touched:
                reason='protected: '+', '.join(touched)[:80]
            else:
                _adopt(action,result,design)
                after=check()
                reason=verdict(now,after,fault['id'])
                if reason and (result or {}).get('seated') is False:
                    reason='left alone: a fringe swept on purpose. Force it with settings if the artist wants it flat'
        except Exception as error:
            reason='error: '+(str(error) or type(error).__name__)[:120]
        row={'pass':number,'fault':fault['id'],'action':action,
             'before':[round(now['score'],1),round(float(fault['severity']),3)],
             'after':[round(after['score'],1),round(_levels(after).get(fault['id'],(0.,))[0],3)] if after else None,
             'kept':reason is None}
        if reason:
            keep.restore()
            design=held
            failed.add(fault['id'])
            row['why']=reason
            misses+=1
        else:
            keep.forget()
            now=after
            misses=0
            created+=[n for n in (result or {}).get('created') or [] if n not in created]
            if design.get('character'):
                learned.append(_module('brief22').record(fault['id'],sent,design['character']))
        row['seconds']=round(time.perf_counter()-start,2)
        log.append(row)
        if misses>=2:
            stop='two repairs in a row brought nothing'
            break
    if now['ok']:
        stop='all checks pass'
    out={'ok':bool(now['ok']),'score':[round(first['score'],1),round(now['score'],1)],
         'faults':[_brief_fault(f) for f in now['faults'][:8]],'stop':stop,
         'kept':[r['fault'] for r in log if r['kept']],'undone':{r['fault']:r['why'] for r in log if not r['kept']},
         'created':created,'seconds':round(time.perf_counter()-began,2),'log':log}
    if len(now['faults'])>8:
        out['more_faults']=len(now['faults'])-8
    if learned:
        out['lessons']=list(dict.fromkeys(learned))
    return out


def run(action, design):
    if action!='improve':
        raise ValueError('passes22 knows improve')
    return improve(design or {})
