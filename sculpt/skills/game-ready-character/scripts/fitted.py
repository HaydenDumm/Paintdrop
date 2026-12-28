"""Make a fitted garment from selected body surfaces in the canvas.
Cloth is its own closed shell. Original skin and any authored controls survive.
"""
import numpy as np


def validate(p):
    label=p.get('name','fitted')
    if not isinstance(label,str) or not label or not p.get('on'):
        return 'A fitted panel needs a name and an on part or group'
    if p.get('view','front') not in ('front','back','side'):
        return f'{label}: invalid view'
    if p.get('fabric','knit') not in ('knit','canvas','leather','satin'):
        return f'{label}: invalid fabric'
    for key,d,lo,hi in [('thick',1.4,.1,30),('taut',.65,0,1),('gap',.8,0,30),('hem',1.,0,12)]:
        val=p.get(key,d)
        if not isinstance(val,(int,float)) or not lo<=val<=hi:
            return f'{label}: {key} must be in {lo}..{hi}'
    try:
        if 'rows' in p:
            a,b=p['rows']
            if not np.isfinite([a,b]).all() or a>=b:
                raise ValueError()
        else:
            dots=np.asarray(p.get('dots',[]),float)
            if dots.ndim!=2 or dots.shape[1]!=2 or len(np.unique(dots,axis=0))<3 or not np.isfinite(dots).all():
                raise ValueError()
        for line in p.get('seams',[]):
            if len(line)<2 or not np.isfinite(np.array(line,float)).all():
                return f'{label}: seams need two or more points'
    except (ValueError,TypeError):
        return f'{label}: use rows [top,bottom] or an outline of at least three [x,y] dots'
    return ''


def outline(xy,dots):
    """Signed distance from arbitrary surface points to the traced outline."""
    from dotkit import loop
    poly=loop(dots,step=3.)
    inside=np.zeros(len(xy),bool)
    near=np.full(len(xy),np.inf)
    x,y=xy.T
    for a,b in zip(poly,np.roll(poly,-1,axis=0)):
        u,v=b-a
        t=np.clip(((x-a[0])*u+(y-a[1])*v)/(u*u+v*v+1.e-12),0,1)
        near=np.minimum(near,(x-a[0]-t*u)**2+(y-a[1]-t*v)**2)
        if v:
            inside^=((y>a[1])!=(y>b[1]))&(x<a[0]+u*(y-a[1])/v)
    return np.where(inside,-1.,1.)*np.sqrt(near)


def tension(V,N,strength,edge_dist):
    """Interpolate lower/upper convex envelopes of horizontal sections.
    Shade a hollow by stretching across it; never pull a convex region inward.
    """
    if not strength:
        return np.zeros(len(V))
    x,d,y=V.T
    # Bins overlap so that the hull changes smoothly along the length of the top.
    adjust=np.zeros(len(x))
    weight=np.zeros(len(x))
    for h in np.arange(y.min(),y.max()+4,4):
        ix=np.flatnonzero(abs(y-h)<4.)
        if len(ix)<3:
            continue
        ii=ix[np.argsort(x[ix],kind='stable')]
        for sign in (-1,1):
            hull=[]
            for v in ii:
                if hull and x[v]==x[hull[-1]]:
                    if sign*d[v]<=sign*d[hull[-1]]:
                        continue
                    hull.pop()
                while len(hull)>=2:
                    a,b=hull[-2:]
                    if sign*((x[b]-x[a])*(d[v]-d[a])-(x[v]-x[a])*(d[b]-d[a]))<0:
                        break
                    hull.pop()
                hull.append(v)
            j=ix[N[ix,1]*sign>0]
            if len(hull)>1 and len(j):
                w=1-abs(y[j]-h)/4
                env=np.interp(x[j],x[hull],d[hull])
                adjust[j]+=w*sign*np.clip(sign*(env-d[j])-.4,0,22)
                weight[j]+=w
    t=np.clip(edge_dist/12.,0,1)
    return strength*t*t*(3-2*t)*adjust/np.maximum(weight,1.e-6)*np.clip((abs(N[:,1])-.15)*2,0,1)


def shell(V,F,N,thick):
    """Close both sides at every border, preserving the winding of the lining."""
    n=len(V)
    line=np.vstack((F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]))
    keys=np.minimum(*line.T)*np.int64(n)+np.maximum(*line.T)
    _,i,count=np.unique(keys,return_index=True,return_counts=True)
    a,b=line[i[count==1]].T
    if np.any(count>2) or len(np.unique(a))!=len(a) or set(a)!=set(b):
        raise ValueError('The fitted border branches. Widen the cut or refine its source mesh.')
    return np.vstack([V+thick*N,V]),np.vstack([F,F[:,::-1]+n,np.c_[b,a,a+n],np.c_[b,a+n,b+n]])


def make(p,P,T,grp,who,names,parts):
    from layerkit import Soup,unit
    import tailor
    import sheets
    from kit import around,edges,normals
    msg=validate(p)
    if msg:
        raise ValueError(msg)
    on=p['on']
    on=[on] if isinstance(on,str) else on
    by_name=[i for i,q in enumerate(parts) if q['name'].rstrip("'") in on]
    by_group=[i for i,q in enumerate(names) if q in on]
    include=np.isin(grp,by_group)|np.isin(who[T],by_name).any(1)
    if not include.any():
        raise ValueError(f"{p['name']}: no body under the garment, check on")
    lo,hi=p.get('rows',(None,None))
    if lo is None:
        lo,hi=np.min(p['dots'],axis=0)[1],np.max(p['dots'],axis=0)[1]
    y=P[T,2]
    N=-normals(P,T)
    # Extend only along connected faces. A smoothed ownership field makes
    # a continuous armhole even where the original labels alternate.
    hit=np.isin(who,by_name)
    hit[T[np.isin(grp,by_group)].ravel()]=True
    near=hit.copy()
    for _ in range(7):
        near[T[near[T].any(1)].ravel()]=True
    include=near[T].all(1) & (y.max(1)>=lo-14) & (y.min(1)<=hi+14)
    q=Soup(P,T,A={'n':N,'own':hit.astype(float)}).take(include)
    if not len(q.T):
        raise ValueError(f"{p['name']}: panel misses its source")
    avg=around(edges(q.T),len(q.V))
    own=q.A.pop('own')
    for _ in range(10):
        own=.24*own+.76*avg(own[:,None])[:,0]
    view=p.get('view','front')
    x,d,y=q.V.T
    if 'rows' in p:
        field=np.maximum(lo-y,y-hi)
    else:
        field=outline(q.V[:,[int(view=='side'),2]],p['dots'])
        if p.get('face')!='all':
            axis=int(view!='side')
            sign=-1 if view=='front' else 1
            # Cut the visible panel at the silhouette, away from the opposite side.
            field=np.maximum(field,-sign*q.A['n'][:,axis]*8)
    field=np.maximum(field,(.5-own)*24.)
    q.A['distance']=-field
    if not len(field) or not (field<0).any():
        raise ValueError(f"{p['name']}: outline misses its source surface")
    cloth,_=q.split(field,.09)
    if not len(cloth.T):
        raise ValueError(f"{p['name']}: no triangles under outline")
    # Remove edge crumbs, keep legitimate separate sleeves when explicitly requested.
    if not p.get('separate',False):
        cloth=cloth.largest()
    nb=around(edges(cloth.T),len(cloth.V))
    N=unit(cloth.A['n'])
    for _ in range(3):
        N=unit(N+nb(N))
    # Relax residual voxel banding while holding the cut in place.
    V=cloth.V.copy()
    free=np.clip(cloth.A['distance']/10,0,1)[:,None]
    for _ in range(8):
        V+=.46*free*(nb(V)-V)
    inward=((cloth.V-V)*N).sum(axis=1)
    V+=N*(p.get('gap',1.)+np.maximum(0,inward-.3))[:,None]
    stretch=tension(V,N,p.get('taut',.65),cloth.A['distance'])
    for _ in range(2):
        stretch=.55*stretch+.45*nb(stretch[:,None])[:,0]
    V[:,1]+=stretch
    N=unit(N+unit(-normals(V,cloth.T)))
    thick=p.get('thick',1.4)
    X,F=shell(V,cloth.T,N,thick)
    extra=[]
    width=float(p.get('hem',1.1))
    count=0
    length=0.
    if width:
        for rim in cloth.rims():
            if len(rim)<5:
                continue
            points=V[rim]+N[rim]*thick
            size=float(np.linalg.norm(points-np.roll(points,1,axis=0),axis=1).sum())
            if size<width*7:
                continue
            # A smooth cord rather than an enlarged copy of the staircase in the cut.
            R=sheets.path(np.c_[points,N[rim]],step=max(1.6,width),closed=True,least=10)
            for _ in range(2):
                R=(np.roll(R,1,0)+2*R+np.roll(R,-1,0))*.25
            C,t,_=tailor.hem(R[:,:3],R[:,3:],width,min(width*.64,thick*.8),sink=.45,sides=8)
            extra.append((C,t[:,::-1]))
            count+=1
            length+=size
    if p.get('seams'):
        base=sheets.Under(X,cloth.T)
        for line in p['seams']:
            extra.append(sheets.strap(dict(dots=line,view=view,wide=max(.5,width*.66),
                                           thick=.46,lift=.02),base))
    p['_hem_count']=count
    p['_hem_length']=length
    p['_bridge']=float(abs(stretch).max(initial=0))
    pieces=[X]
    faces=[F]
    start=len(X)
    for V2,F2 in extra:
        pieces.append(V2)
        faces.append(F2+start)
        start+=len(V2)
    return np.vstack(pieces),np.vstack(faces)
