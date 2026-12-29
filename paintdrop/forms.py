"""Topology-preserving, adjustable sculpt layers. All brushes in local space."""
import math
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils import Vector
from . import clothing as cf, anatomy


def ramp(a,b,x):
    t=np.clip((x-a)/(b-a),0,1)
    return t*t*(3-2*t)


def field(seq,prop='co',size=3,dtype='f'):
    a=np.empty(len(seq)*size,dtype)
    seq.foreach_get(prop,a)
    return a.reshape(-1,size)


def faces(obj):
    return field(obj.data.loop_triangles,'vertices',3,'i')


def coords(obj):
    m=obj.data
    if not m.shape_keys:
        return field(m.vertices).astype(float)
    if not m.shape_keys.use_relative or obj.show_only_shape_key:
        raise ValueError("Use relative shape keys with the full mix visible")
    result=field(m.shape_keys.reference_key.data).astype(float)
    for k in m.shape_keys.key_blocks[1:]:
        if k.mute or not k.value:
            continue
        amount=k.value
        if k.vertex_group:
            amount=weights(obj,k.vertex_group)[:,None]*amount
        result+=(field(k.data)-field(k.relative_key.data))*amount
    return result


def weights(obj,name):
    group=obj.vertex_groups.get(name)
    if not group:
        raise ValueError('Missing vertex group '+name)
    return np.array([sum(g.weight for g in v.groups if g.group==group.index)
                     for v in obj.data.vertices])


def tree(v,f):
    return BVHTree.FromPolygons(v.tolist(),f.tolist(),all_triangles=True)


def guide(obj,other):
    if other==obj:
        raise ValueError("Choose another mesh as the guide")
    mat=np.array(obj.matrix_world.inverted()@other.matrix_world)
    return tree(coords(other)@mat[:3,:3].T+mat[:3,3],faces(other))


def smooth(q,f,n):
    idx=f.ravel()
    den=np.maximum(1,np.bincount(idx,minlength=len(q)))
    for _ in range(n):
        a=np.bincount(idx,np.repeat(q[f].mean(1),3),minlength=len(q))/den
        q=.34*q+.66*a
    return q


def bounds(obj,v,cfg):
    spec=cfg.get('design',{})
    strength=float(cfg.get('strength',1))
    if not 0<strength<=1:
        raise ValueError('Choose a strength above zero through 1')
    w=np.ones(len(v))*strength
    if spec.get('group'):
        w*=weights(obj,spec['group'])
    if spec.get('protect'):
        w*=1-weights(obj,spec['protect'])
    mask=obj.data.attributes.get('.sculpt_mask')
    if mask:
        w*=1-field(mask.data,'value',1).ravel().clip(0,1)
    if 'center' in cfg:
        c=np.asarray(cfg['center'],float)
        r=np.broadcast_to(spec.get('radii',cfg.get('radius',0)),(3,))
        if np.min(r)<=0 or c.shape!=(3,):
            raise ValueError('Enter a local center and positive radii')
        dist=np.linalg.norm((v-c)/r,axis=1)
        if cfg.get('symmetry'):
            side=c.copy()
            side[0]=2*float(cfg.get('symmetry_plane',0))-c[0]
            dist=np.minimum(dist,np.linalg.norm((v-side)/r,axis=1))
        w*=ramp(1,.18,dist)
    elif not spec.get('group') and cfg['action']=='contour' and spec.get('mode') not in ('reverse','clear','cuff'):
        raise ValueError("Local shaping needs a brush or vertex group")
    if not np.any(w>0):
        raise ValueError("Brush misses unmasked vertices")
    return w


def safe(v,f,d):
    def normals(q):
        a,b,c=q[f].transpose(1,0,2)
        return np.cross(b-a,c-a)
    if not np.isfinite(d).all():
        raise ValueError('Nonfinite displacement')
    n=normals(v)
    baseline=(n*n).sum(1)
    for _ in range(14):
        bad=(normals(v+d)*n).sum(1)<.12*baseline
        if not bad.any():
            return d
        d[np.unique(f[bad])]*=.55
    raise ValueError("Folds invert triangles. Reduce strength")


def key(obj,d,name):
    first=not obj.data.shape_keys
    if first:
        obj.shape_key_add(name='Basis',from_mix=False)
    layer=None
    try:
        layer=obj.shape_key_add(name='PD | '+name,from_mix=False)
        basis=obj.data.shape_keys.reference_key
        layer.relative_key=basis
        layer.data.foreach_set('co',(field(basis.data)+d).astype('f').ravel())
        layer.value=1
        obj.data.update()
        bpy.context.view_layer.update()
        return layer.name
    except Exception:
        if layer:
            obj.shape_key_remove(layer)
        if first:
            obj.shape_key_clear()
        raise


def reflect(v,f,plane,side,maxdist,w):
    b=tree(v,f)
    correction=np.zeros_like(v)
    for i in np.flatnonzero((w>0)&((v[:,0]-plane)*side<0)):
        reflected=v[i].copy()
        reflected[0]=2*plane-reflected[0]
        q,_,_,distance=b.find_nearest(Vector(reflected),maxdist)
        if q is None or (q.x-plane)*side<0:
            continue
        q.x=2*plane-q.x
        correction[i]=np.asarray(q)-v[i]
    return correction


def project(obj,other,v,f,n,w,cfg,mm,reverse):
    spec=cfg['design']
    if reverse and cf.modifier(other):
        raise ValueError("Keep the approved fit and unlink the garment before reverse fitting")
    if cf.modifier(obj):
        raise ValueError("Keep the existing fit before changing panel clearance")
    b=guide(obj,other)
    gap=float(spec.get('gap_mm',2))/mm
    limit=float(spec.get('limit_mm',12))/mm
    if not 0<=gap<=limit<=100/mm or limit<=0:
        raise ValueError("Use a 0–100 mm gap no larger than the positive limit")
    needed=np.zeros(len(v))
    distances=[]
    start=len(tree(v,f).overlap(b))
    sign=1 if reverse else -1
    iterations=1 if reverse else 5
    best=start
    motion=np.zeros_like(v)
    for _ in range(iterations):
        for i in np.flatnonzero(w>0):
            # First outward surface for reverse fit. For clipping, start beyond
            # the allowable displacement and look inward to the under-layer.
            offset=0 if reverse else limit
            _,_,_,d=b.ray_cast(Vector(v[i]+offset*n[i]),Vector(n[i]*sign),limit+gap)
            if d is not None:
                distances.append(d if reverse else d-limit)
                needed[i]=max(0,d-gap if reverse else limit+gap-d)
        if not distances:
            raise ValueError("No nearby guide found along the surface normals")
        change=smooth(needed,f,2)
        change=np.minimum(needed,change) if reverse else np.maximum(needed,change)
        d=safe(v,f,n*(change*w).clip(0,limit)[:,None])
        candidate=tree(v+d,f)
        hits=candidate.overlap(b)
        if len(hits)<=best:
            motion,best=d,len(hits)
        if reverse or not hits:
            break
        ids=np.unique(f[[i for i,j in hits]])
        needed[ids]+=max(.3/mm,gap*.35)
        for _ in range(2):
            np.maximum.at(needed,f.ravel(),np.repeat(needed[f].max(1)*.92,3))
    return motion,dict(before=start,after=best,sampled_gap_mm=round(float(np.median(distances))*mm,3))


def contour(obj,v,f,w,cfg,mm):
    spec=cfg['design']
    mode=spec.get('mode','round')
    n,spacing,fold,area=anatomy._field(v,f)
    if mode=='cuff':
        inner=cf._mesh(spec['guide'])
        d=collar(obj,inner,spec['axis'],spec['band'],float(spec.get('gap_mm',.6)),float(spec.get('limit_mm',8)))
        return d*w[:,None],{}
    if mode in ('reverse','clear'):
        other=cf._mesh(spec['guide'])
        return project(obj,other,v,f,n,w,cfg,mm,mode=='reverse')
    if mode=='mirror':
        side=spec.get('from_side','+X')
        limit=float(spec.get('limit_mm',12))
        if side not in ('+X','-X') or not 0<limit<=50:
            raise ValueError("Choose +X or -X and a positive limit up to 50 mm")
        return reflect(v,f,cfg.get('symmetry_plane',0),1 if side=='+X' else -1,
                       limit/mm,w)*w[:,None],{}
    avg=np.column_stack([smooth(axis,f,2) for axis in v.T])
    normal=((avg-v)*n).sum(1)
    motion=normal*(1-.85*fold)
    if mode in ('round','face'):
        # Correct integrated normal drift to first order in the active patch.
        tri=area.repeat(3)
        size=np.bincount(f.ravel(),tri,minlength=len(v))
        motion-=np.average(motion,weights=w*size)
        d=n*motion[:,None]
        if mode=='face':
            # Preserve the painted mouth line and frontal silhouette.
            d[:,[0,2]]=0.
    elif mode in ('crease','fold'):
        axis=int(spec.get('axis',2))
        half=float(spec.get('width_mm',7))
        if axis not in (0,1,2) or not 0<half<=200 or 'center' not in cfg:
            raise ValueError('Creases need a center, a width and an axis')
        x=(v[:,axis]-cfg['center'][axis])*mm/half
        # One tucked valley with rolling shoulders. Fold adds an overhang.
        wave=.38*np.exp(-((abs(x)-1.7)/1.1)**2)-np.exp(-x*x)
        if mode=='fold':
            wave+=.7*np.exp(-((x-1.4)/1.05)**2)
        d=n*(wave*float(spec.get('depth_mm',1.5))/mm)[:,None]
    elif mode=='taper':
        center=np.asarray(cfg['center'])
        d=np.zeros_like(v)
        d[:,0]=-(v[:,0]-center[0])*float(spec.get('ratio',.04))
    else:
        raise ValueError("Unknown contour mode")
    if cfg.get('symmetry'):
        anatomy._mirror(v,d,w,spacing,cfg.get('symmetry_plane',0))
    return d*w[:,None],{}

def groom(obj,v,f,w,cfg,mm):
    spec=cfg['design']
    if spec.get('tips_group'):
        t=weights(obj,spec['tips_group'])
    else:
        uv=obj.data.uv_layers.active
        if not uv:
            raise ValueError('Use longitudinal UVs or a tips_group')
        t=np.zeros(len(v))
        ids=field(obj.data.loops,'vertex_index',1,'i').ravel()
        level=field(uv.data,'uv',2)[:,1]
        np.add.at(t,ids,level)
        t/=np.maximum(1,np.bincount(ids,minlength=len(t)))
        t=np.clip(t,0,1)
        if spec.get('root_at_v1',True):
            t=1-t
    tip=ramp(.48,1,t)
    root=1-ramp(.12,.47,t)
    mid=1-root-tip
    center=np.asarray(spec.get('origin',(v.max(0)+v.min(0))*.5))
    cap=float(spec.get('width_mm',np.ptp(v[:,0])*mm))/mm*.5
    if cap<=0 or center.shape!=(3,):
        raise ValueError('Check hair center and target width')
    d=np.zeros_like(v)
    outward=v[:,0]-center[0]
    d[:,0]=-np.sign(outward)*np.maximum(abs(outward)-cap,0)*(tip+.55*mid)
    d[:,2]-=float(spec.get('lower_tips_mm',0))*tip/mm
    radial=v-center
    radial/=np.maximum(np.linalg.norm(radial,axis=1,keepdims=True),1e-8)
    d+=radial*mid[:,None]*float(spec.get('volume_mm',0))/mm
    info={}
    if spec.get('guide'):
        scalp=guide(obj,cf._mesh(spec['guide']))
        gap=float(spec.get('gap_mm',1.5))/mm
        limit=float(spec.get('root_limit_mm',15))/mm
        distances=[]
        for i in np.flatnonzero((root*w)>0):
            q,_,_,dist=scalp.find_nearest(Vector(v[i]),limit)
            if q is not None and dist>gap:
                d[i]+=(np.array(q)-v[i])*root[i]*(1-gap/dist)
                distances.append(dist*mm)
        info['roots_sampled']=len(distances)
        if distances:
            info['median_root_gap_mm']=round(float(np.median(distances)),2)
    # Feather across adjacent faces, never across independent locks.
    d=np.column_stack([smooth(axis,f,1) for axis in d.T])
    return d*w[:,None],info


def run(obj,cfg):
    if obj.mode!='OBJECT' or not cf.single_source(obj) or obj.library or obj.data.library:
        raise ValueError("Use an editable single source in Object mode")
    if obj.modifiers.get('Paintdrop | Rigid detail'):
        raise ValueError("Finish the rigid fit before shaping hardware")
    if len(obj.data.vertices)>150000:
        raise ValueError('Isolate a section below 150k vertices for a live shape key')
    spec=cfg.setdefault('design',{})
    mm=cf._scale(obj)*1000
    v=coords(obj)
    f=faces(obj)
    w=bounds(obj,v,cfg)
    if cfg['action']=='groom':
        d,info=groom(obj,v,f,w,cfg,mm)
    else:
        d,info=contour(obj,v,f,w,cfg,mm)
    if np.max(np.linalg.norm(d,axis=1))*mm>80:
        raise ValueError('Use smaller steps (80 mm max)')
    d=safe(v,f,d)
    lengths=np.linalg.norm(d,axis=1)*mm
    info.update(max_mm=round(float(lengths.max()),4),vertices=int((lengths>.001).sum()),
                width_mm=np.round([np.ptp(v[:,0])*mm,np.ptp((v+d)[:,0])*mm],2).tolist())
    if not cfg.get('confirmed') or not info['vertices']:
        return dict(state='preview',**info)
    label=str(cfg.get('region',spec.get('mode',cfg['action'])))[:40]
    return dict(state='shaped',key=key(obj,d,label),**info)

def collar(panel,inner,axis,band,gap=.6,maxout=8):
    """Minimal radial clearance, positive Z local axis. Mirror left and right."""
    center=np.array(axis)
    v=coords(panel)
    mm=cf._scale(panel)*1000
    x,y,z=v.T
    sign=np.sign(x)
    angle=np.arctan2(y-center[1],abs(x)-center[0])
    normals=np.stack([sign*np.cos(angle),np.sin(angle),0*x],1)
    tree_in=guide(panel,inner)
    vf=faces(panel)
    low,high=band
    scale=ramp(low,high,z)
    if low>=high or not 0<maxout<=20 or not 0<=gap<maxout:
        raise ValueError('Check the cuff band and positive clearance limit')
    active=np.flatnonzero(scale>0)
    if not 0<len(active)<=8000:
        raise ValueError('Choose a localized cuff or strap')
    q=v.copy()
    amount=np.zeros(len(v))
    for i in active:
        start=v[i]+normals[i]*(maxout/mm)
        _,_,_,d=tree_in.ray_cast(Vector(start),-Vector(normals[i]),(maxout+gap)/mm)
        if d:
            amount[i]=max(0,maxout+gap-d)
    # Move both sides of a shell together. Spread any residual contacts locally.
    def diffuse(values):
        result=np.zeros_like(values)
        for i in np.flatnonzero(values>.001):
            a=active
            dot=normals[a]@normals[i]
            influence=(sign[a]==sign[i])*np.exp((dot-1)*58-((z[a]-z[i])*mm/32)**2)
            result[a]=np.maximum(result[a],values[i]*influence)
        return result
    best=len(tree(v,vf).overlap(tree_in))
    if not best:
        return v*0
    move=np.zeros_like(v)
    for _ in range(12):
        dist=diffuse(amount)*scale
        offset=safe(v,vf,normals*(np.minimum(maxout,dist)/mm)[:,None])
        pairs=tree(v+offset,vf).overlap(tree_in)
        if len(pairs)<best:
            best=len(pairs)
            move=offset
        if not pairs:
            break
        ids=np.unique(vf[[i for i,j in pairs]])
        amount[ids]=np.maximum(amount[ids],dist[ids])+.35
    return move
