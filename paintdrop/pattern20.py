"""Rest-space clothing cuts. Keep the actor and its rig intact."""
import numpy as np
import bmesh

from . import clothing, forms, motion, projection, swatches
from .tailor import number
from .textile20 import path


def _mask(obj,spec,recipe):
    """Use a white/alpha template, or the pigment of a sample in an outfit view."""
    ref=spec.get('reference_mask') or spec.get('reference')
    if not ref:
        raise ValueError('Provide a reference with a fabric crop or a mask file')
    data=projection._read(dict(reference=str(path(ref)), crop=spec.get('mask_crop',[0,0,1,1])),1024**2)
    alpha=data[:,:,3]
    rgb=data[:,:,:3]/np.maximum(alpha[:,:,None],.001)
    if spec.get('reference_mask'):
        coverage=alpha if alpha.min()<.1 else np.mean(rgb,axis=2)
    else:
        base=swatches.from_hex(recipe['tones']['hex'])
        cutoff=number(spec,'tolerance',17,2,60)
        difference=swatches.lab(rgb.reshape(-1,3)).reshape(rgb.shape)-swatches.lab(base[None])[0]
        distance=np.linalg.norm(difference*[.53,1.,1.],axis=2)
        coverage=alpha*forms.ramp(cutoff+6,cutoff-4,distance)
    # Ignore stray marks by averaging across small neighborhoods. A denoised
    # trace projects through to the back unless constrained by a pattern.
    radius=max(1,int(round(max(alpha.shape)*.004)))
    coverage=projection._box_sum(coverage,radius)/((2*radius+1)**2)
    coords=forms.coords(obj)
    side=spec.get('view','front')
    if side not in projection._AXES:raise ValueError('Choose front, back, left or right')
    axis,sign,_,_=projection._AXES[side]
    x=coords[:,axis]*sign
    z=coords[:,2]
    left,bottom,right,top=map(float,spec.get('mask_frame',[x.min(),z.min(),x.max(),z.max()]))
    if not np.isfinite([left,bottom,right,top]).all() or right<=left or top<=bottom:
        raise ValueError('Use a local mask frame [left,bottom,right,top]')
    h,w=alpha.shape
    u,v=(x-left)/(right-left),(z-bottom)/(top-bottom)
    values=coverage[np.rint(v.clip(0,1)*(h-1)).astype(int),np.rint(u.clip(0,1)*(w-1)).astype(int)]
    values[(u<0)|(u>1)|(v<0)|(v>1)]=0
    return forms.smooth(values,forms.faces(obj),2)>.46


def _leg_cut(body,spec):
    rig,bones=motion.rig_data(body,spec)
    v,_=motion.local(body,rig)
    center=np.array(bones['hips'].head_local)
    height=bones['uarmL'].head_local.z-center[2]
    if height<1.e-4:raise ValueError('Check the shoulder and hip positions')
    waist=center[2]+number(spec,'waist',.13,-.18,.5)*height
    shorts=spec['pattern']=='shorts'
    length=number(spec,'length',.44 if shorts else .97,.08,1.)
    labels=('thigh','shin') if shorts else ('shin','foot')
    keep=np.zeros(len(v),bool)
    for side in 'LR':
        first=bones[labels[0]+side]
        end=bones.get(labels[1]+side)
        distal=end.head_local.z if end else first.tail_local.z
        stop=first.head_local.z+(distal-first.head_local.z)*length
        keep|=((v[:,0]-center[0])*np.sign(first.head_local.x-center[0])>=0)&(v[:,2]>stop)
    lower=v[:,2]<waist
    # Remove arms even when the hand and hip are almost touching in the sheet.
    avoid={body.vertex_groups[b.name].index for name,b in bones.items()
           if name[:-1] in ('uarm','farm','hand') and b.name in body.vertex_groups}
    if avoid:
        rows=np.flatnonzero(lower&keep)
        arm=np.fromiter((sum(g.weight for g in body.data.vertices[int(i)].groups if g.group in avoid)
                         for i in rows),float,count=len(rows))
        keep[rows[arm>.32]]=False
    return lower&keep


def _faces(mesh,active):
    corners=forms.field(mesh.loops,'vertex_index',1,'i').ravel()
    starts=forms.field(mesh.polygons,'loop_start',1,'i').ravel()
    return set(np.flatnonzero(np.logical_and.reduceat(active[corners],starts)).tolist())


def _tidy(mesh,ids):
    """Keep the main connected panel and eliminate isolated teeth in a trace."""
    bm=bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.faces.index_update()
        remaining={f for f in bm.faces if f.index in ids}
        best=set()
        while len(remaining)>len(best):
            stack=[remaining.pop()]
            panel=set(stack)
            while stack:
                f=stack.pop()
                for e in f.edges:
                    for other in e.link_faces:
                        if other in remaining:
                            panel.add(other)
                            remaining.remove(other)
                            stack.append(other)
            if len(panel)>len(best):
                best=panel
        for _ in range(2):
            fringe={other for face in best for edge in face.edges for other in edge.link_faces if other not in best}
            def degree(f):
                return sum(any(q!=f and q in best for q in e.link_faces) for e in f.edges)
            best|={f for f in fringe if degree(f)>=max(3,len(f.edges)-1)}
            best-={f for f in best if degree(f)<2}
        if len(best)<8:
            raise ValueError('Check mask alignment, swatch tolerance or leg landmarks')
        return {f.index for f in best}
    finally:
        bm.free()


def cut(body,spec,recipe):
    from . import fabric
    pattern=spec.get('pattern','selection')
    trace=bool(spec.get('reference_mask') or spec.get('trace'))
    if pattern in ('vest','tee','long'):
        ids=fabric.pattern(body,spec)
    elif pattern in ('shorts','trousers'):
        ids=_faces(body.data,_leg_cut(body,spec))
    elif pattern=='selection':
        if spec.get('group'):
            ids=_faces(body.data,forms.weights(body,spec['group'])>.5)
        elif 'faces' in spec:
            ids=set(map(int,spec['faces']))
        elif trace:
            ids=None
        else:
            ids=set(np.flatnonzero(forms.field(body.data.polygons,'select',1,'?')).tolist())
    else:
        raise ValueError('Choose tee, vest, long, shorts, trousers or selection')
    if trace:
        projected=_faces(body.data,_mask(body,spec,recipe))
        ids=projected if ids is None else projected & ids
    if trace or pattern in ('shorts','trousers'):
        ids=_tidy(body.data,ids)
    return ids


def _blur(v, edges, count):
    i,j=edges.T
    den=np.maximum(1,np.bincount(edges.ravel(),minlength=len(v)))[:,None]
    for _ in range(count):
        mean=np.column_stack([(np.bincount(i,a[j],minlength=len(v))+
                               np.bincount(j,a[i],minlength=len(v))) for a in v.T])/den
        v=v*.46+mean*.54
    return v


def drape(obj,co,gap,slack,body,thick,layered):
    """Share narrow armpit and crotch clearances between opposing panels."""
    v=co.astype(float)
    edges=forms.field(obj.data.edges,'vertices',2,'i')
    f=forms.faces(obj)
    n=forms.anatomy._field(v,f)[0]
    direction=_blur(n,edges,8)
    direction/=np.maximum(.3,np.linalg.norm(direction,axis=1))[:,None]
    dist=gap+slack
    reach=dist+thick*1.75
    tree=forms.guide(obj,body)
    eps=.00012/clothing._scale(obj)
    cap=reach.max()*3.5
    allowance=np.ones(len(v))
    for i,(p,ray) in enumerate(zip((v+n*eps).tolist(),direction.tolist())):
        _,normal,_,distance=tree.ray_cast(p,ray,cap)
        if distance is not None and normal.dot(ray)<-.14:
            allowance[i]=min(1.,(.40 if layered else .28)*(distance+eps)/reach[i])
    # Offset surfaces also intersect at tight concave bends where rays diverge
    # or miss the opposing wall. Limit the total shell reach by local curvature.
    a,b=edges.T
    edge=v[b]-v[a]
    width=np.linalg.norm(edge,axis=1)
    dn=direction[b]-direction[a]
    slope=np.sum(dn*edge,axis=1)
    cap=(.40 if layered else .21)*width**2/np.maximum(1.e-12,-slope)
    edge_allowance=np.clip(cap/np.maximum(reach[a],reach[b]),.06,1.)
    np.minimum.at(allowance,a,edge_allowance)
    np.minimum.at(allowance,b,edge_allowance)
    # Spread the taper through mesh neighbors, not across the gap.
    for _ in range(5):
        c=allowance.copy()
        np.minimum.at(allowance,a,c[b]+.10)
        np.minimum.at(allowance,b,c[a]+.10)
    allowance=np.maximum(.04,np.minimum(allowance,_blur(allowance[:,None],edges,3)[:,0]))
    d=direction*(dist*allowance)[:,None]
    return np.asarray(v+forms.safe(v,f,d),'f'),allowance
