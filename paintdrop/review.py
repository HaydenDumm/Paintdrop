"""Small per-character edit records. Only confirmed examples are retained."""
from collections import OrderedDict
import hashlib
import json
import time
import bpy
import numpy as np
from . import forms, clothing

_seen=OrderedDict()


def _token(obj):
    return (bpy.data.filepath,obj.session_uid,obj.data.session_uid)


def _topology(obj):
    return hashlib.blake2s(forms.field(obj.data.loops,'vertex_index',1,'i').tobytes(),digest_size=12).hexdigest()


def active(obj):
    return forms.coords(obj) if obj.data.shape_keys else forms.field(obj.data.vertices)


def linked(obj):
    names=[]
    pending=[obj]
    while pending:
        source=pending.pop()
        for p in bpy.context.scene.objects:
            if p in pending or p.name in names or p==obj or p.get(clothing.OWNER):
                continue
            m=clothing.modifier(p)
            if m and m.target and m.target.get(clothing.OWNER,m.target)==source:
                names.append(p.name)
                pending.append(p)
    return names


def capture(obj,cfg):
    if len(obj.data.vertices)>150000:
        raise ValueError('Capture a smaller component')
    params={k:cfg[k] for k in ('action','design','center','radius','strength','hint','symmetry','region')
            if k in cfg}
    token=hashlib.blake2s(str(time.time_ns()).encode(),digest_size=8).hexdigest()
    _seen[token]=(_token(obj),_topology(obj),active(obj),params)
    while len(_seen)>4:
        _seen.popitem(last=False)
    return token


def key(obj,cfg):
    label=cfg.get('region',obj.name)
    owner=cfg.get('design',{}).get('character') or bpy.path.basename(bpy.data.filepath) or '<unsaved>'
    return '015/'+json.dumps([str(owner)[:96],obj.name,str(label)[:80]],separators=(',',':'))


def review(obj,cfg,memory):
    spec=cfg.get('design',{})
    previous=cfg.get('since')
    if spec.get('mode')=='recall':
        entry=memory()[1].get(key(obj,cfg),{})
        return dict(state='preference',record={k:v for k,v in entry.items() if k!='brush'},brush=bool(entry.get('brush')))
    if not previous:
        return dict(state='watching',since=capture(obj,cfg),dependents=linked(obj))
    if previous not in _seen:
        raise ValueError('Capture expired, start another review')
    ident,topology,before,params=_seen[previous]
    if _token(obj)!=ident or len(obj.data.vertices)!=len(before) or _topology(obj)!=topology:
        raise ValueError("The mesh, file or topology changed. Capture a new baseline")
    v=active(obj)
    moved=np.linalg.norm(v-before,axis=1)
    ids=np.where(moved>1e-7)[0]
    result=dict(state='reviewed',moved=len(ids),dependents=linked(obj))
    if len(ids):
        p=v[ids]
        result.update(bounds=np.array([p.min(0),p.max(0)]).round(6).tolist(),
                      max_local=round(float(moved.max()),6))
    if not cfg.get('confirmed'):
        return result
    if not cfg.get('region'):
        raise ValueError("Name a region before approving an example")
    if 'region' in params and params['region']!=cfg['region']:
        raise ValueError("Use the region from the original capture")
    entry={k:params[k] for k in ('strength','action','design','symmetry') if k in params}
    if len(ids):
        delta_all=(v-before)[ids]
        # A compact normalized correction field, independent of vertex ordering.
        # Capture an explicitly drawn local stroke, not absolute coordinates.
        pos=before[ids]
        center=(pos.max(0)+pos.min(0))*.5
        radius=float(np.max(np.linalg.norm(pos-center,axis=1)))
        if radius>1.e-6:
            local=(pos-center)/radius
            cells=np.unique(np.round(local*3).astype(int),axis=0)
            field=[]
            for c in cells:
                d=((local-c/3.)**2).sum(1)
                near=d<.095
                if near.any():
                    delta=np.average(delta_all[near],axis=0,weights=np.exp(-d[near]*25))
                    field.append([*c.tolist(),*(delta/radius).round(6).tolist()])
            entry['brush']=field
    entry['note']=str(cfg.get('note',''))[:240]
    entry['samples']=int(len(ids))
    path,db=memory()
    db[key(obj,cfg)]=entry
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(db,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(path)
    del _seen[previous]
    return dict(result,approved=True)


def replay(obj,cfg,memory):
    stored=memory()[1].get(key(obj,cfg),{})
    if not stored.get('brush') or not cfg.get('radius') or 'center' not in cfg:
        raise ValueError('Replay requires a learned local stroke, center and radius')
    v=active(obj)
    w=forms.bounds(obj,v,cfg)
    ids=np.flatnonzero(w>0)
    local=(v[ids]-cfg['center'])/cfg['radius']
    total=np.zeros(len(local))
    shift=np.zeros_like(local)
    for sample in stored['brush']:
        weight=np.exp(-25*((local-np.array(sample[:3])/3)**2).sum(1))
        shift+=weight[:,None]*sample[3:]
        total+=weight
    d=np.zeros_like(v)
    d[ids]=shift/np.maximum(.18,total[:,None])*w[ids,None]*cfg['radius']
    d=forms.safe(v,forms.faces(obj),d)
    max_mm=float(np.linalg.norm(d,axis=1).max())*1000*clothing._scale(obj)
    if not 0<max_mm<=40:
        raise ValueError('Choose a smaller nonempty brush')
    if not cfg.get('confirmed'):
        return dict(state='preview',max_mm=round(max_mm,3))
    return dict(state='shaped',key=forms.key(obj,d,'Approved '+cfg['region']),max_mm=round(max_mm,3))
