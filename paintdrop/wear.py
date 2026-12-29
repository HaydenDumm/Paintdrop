"""Build clothing and guide-based locks in the worker, in object-local units."""
import math
import numpy as np
from mathutils.bvhtree import BVHTree
import surface


def unit(v):
    return v/np.maximum(1.e-10,np.linalg.norm(v,axis=-1,keepdims=True))


def scalar(spec,key,default,lo,hi):
    x=float(spec.get(key,default))
    if not lo<=x<=hi:
        raise ValueError(f'{key} must be between {lo} and {hi}')
    return x


def tree(v,f):
    return BVHTree.FromPolygons(v.tolist(),f.tolist(),all_triangles=True)


def rings(section):
    # Shared seam vertices, split loop UVs. No crack under subdivision or sculpt.
    rows,n,_=section.shape
    i=np.arange((rows-1)*n)
    j=i-i%n+(i+1)%n
    faces=np.stack([i,j,j+n,i+n],1)
    uv=np.stack([i%n/n,(i//n)/(rows-1)],1)[:,None,:]
    uv=uv+np.array([[0,0],[1,0],[1,1],[0,1]])/[n,rows-1]
    return section.reshape(-1,3),faces,uv


def garment(v,f,cfg,mm):
    spec=cfg['design']
    mode=spec.get('fit','fitted')
    default={'tight':2,'fitted':5,'loose':13,'flowing':18,'strap':3}
    clearance=scalar(spec,'gap_mm',default[mode],.05,120)*mm
    z0,z1=spec['z']
    if not v[:,2].min()<z0<z1<v[:,2].max():
        raise ValueError('Use a local Z band within the source')
    center=np.asarray(spec.get('axis',[0,0]),float)
    if center.shape==(2,):
        center=np.stack([center,center])
    if center.shape!=(2,2):
        raise ValueError('Axis needs XY or two XY centres')
    n=int(scalar(spec,'sides',80,16,256))
    k=int(scalar(spec,'rows',6 if mode=='strap' else 24,3,160))
    a=np.arange(n)*2*math.pi/n
    t=np.linspace(0,1,k+1)[:,None]
    tilt=scalar(spec,'tilt',0,-1,1)
    radial=np.stack([np.sin(a),-np.cos(a),np.zeros(n)],1)
    bvh=tree(v,f)
    points=np.empty((k+1,n,3))
    for j,row in enumerate(points):
        origin=(*((1-t[j])*center[0]+t[j]*center[1]),float(z0+(z1-z0)*t[j,0]))
        for i,d in enumerate(radial):
            hit,normal,_,_=bvh.ray_cast(origin,(d[0],d[1],tilt*d[0]))
            if hit is None or normal.dot(d)<0:
                raise ValueError('Band crosses an opening or axis leaves body. Adjust z, axis or tilt.')
            row[i]=hit
    radius=((points[:,:,:2]-((1-t)*center[0]+t*center[1])[:,None,:])*radial[None,:,:2]).sum(2)
    original=radius.copy()
    # Bridge small crevices; straps hold a straight section along the width.
    if mode=='strap':
        radius[:]=np.linspace(radius[0],radius[-1],k+1)
    for _ in range({'tight':1,'fitted':4,'loose':9,'flowing':12,'strap':12}[mode]):
        radius=np.maximum(original,.5*radius+.25*(np.roll(radius,1,1)+np.roll(radius,-1,1)))
    if mode in ('loose','flowing'):
        folds=int(scalar(spec,'folds',9,1,n//3))
        flare=scalar(spec,'flare_mm',80 if mode=='flowing' else 16,0,500)*mm
        radius+=flare*(1-t)**1.6*(1+.19*np.sin(folds*a+1.2*t)+.06*np.sin(2*folds*a-t))
    hem=scalar(spec,'hem_mm',.85,0,10)*mm
    if 'envelope_mm' in spec:
        rx,ry=np.asarray(spec['envelope_mm'],float)*mm
        if not 0<min(rx,ry)<=max(rx,ry)<1000*mm:
            raise ValueError('Use positive minimum radii in mm')
        radius=np.maximum(radius,1/np.hypot(np.sin(a)/rx,np.cos(a)/ry))
    radius+=clearance+hem*np.exp(-np.minimum(t,1-t)*k*2.5)
    points+=(radius-original)[:,:,None]*radial
    points[:,:,2]+=tilt*(radius-original)*radial[:,0]
    return (*rings(points),dict(fit=mode,gap_mm=round(clearance/mm,3)))


def spline(g,steps):
    g=np.array(g,float)
    if g.ndim!=2 or g.shape[1]!=3 or not 2<=len(g)<=128 or not np.isfinite(g).all():
        raise ValueError('Use 2 to 128 local XYZ control points per lock')
    if (np.linalg.norm(np.diff(g,axis=0),axis=1)<1e-7).any():
        raise ValueError('Duplicate guide points')
    x=np.linspace(0,len(g)-1,steps+1)
    i=np.minimum(x.astype(int),len(g)-2)
    u=(x-i)[:,None]
    a,b,c,d=np.pad(g,((1,1),(0,0)),mode='edge')[i[:,None]+np.arange(4)].transpose(1,0,2)
    return .5*(2*b+(c-a)*u+(2*a-5*b+4*c-d)*u*u+(3*b-a-3*c+d)*u**3)


def hair(v,f,cfg,mm):
    spec=cfg['design']
    guides=spec['guides']
    steps=int(scalar(spec,'steps',20,5,96))
    sides=int(scalar(spec,'sides',12,6,32))
    children=int(scalar(spec,'children',0,0,4))
    if not 1<=len(guides)<=256 or (steps+1)*sides*len(guides)*(children+1)>300000:
        raise ValueError('Use 1-256 guides and up to 300k control vertices')
    crown=tree(v,f)
    output=[]
    count=0
    t=np.linspace(0,1,steps+1)[:,None]
    a=2*np.pi*np.arange(sides)/sides
    total=len(guides)*(children+1)
    # Leave a padded margin and separate cap islands in each lock's tile.
    cols=max(1,int(np.ceil(np.sqrt(total*1.55))))
    rows=int(np.ceil(total/cols))
    if int(spec.get('resolution',512))/max(rows,cols)<12:
        raise ValueError('Use a larger map or fewer guides to keep atlas padding')
    random=np.random.default_rng(int(spec.get('seed',17)))
    cap_uv=[]
    for index,guide in enumerate(guides):
        style=dict(spec,**guide)
        path=spline(guide['points'],steps)
        width=scalar(style,'width_mm',19,.25,250)*mm*.5
        depth=scalar(style,'depth',.48,.12,1)
        taper=scalar(style,'taper',1,.25,3)
        tilt=np.radians(scalar(style,'twist',15,-360,360))*t
        profile=width*(.61+.39*np.sin(t*np.pi)**.6)*(1-.976*t**(2.6/taper))
        hit,n,_,_=crown.find_nearest(path[0])
        if style.get('snap',True):
            path+=(np.asarray(hit)+np.array(n)*width*depth*.2-path[0])*(1-t)**6
        # Push just the guide centre off the scalp, keeping a buried root.
        if style.get('clearance',True):
            for k in range(1,len(path)):
                nearest,up,_,distance=crown.find_nearest(path[k])
                separation=np.dot(path[k]-np.asarray(nearest),up)
                if distance<2*width:
                    path[k]+=np.array(up)*max(0,profile[k,0]*depth*.9-separation)*min(1.,4*t[k,0])
        tangent=unit(np.gradient(path,axis=0))
        axis=np.cross(np.array(style.get('normal',n)),tangent[0])
        if np.linalg.norm(axis)<1e-5:
            axis=np.cross(np.eye(3)[np.argmin(abs(tangent[0]))],tangent[0])
        # Parallel transport avoids sudden 180 degree flips around curls.
        frame=[]
        for d in tangent:
            axis=unit(axis-d*axis.dot(d))
            if np.linalg.norm(axis)<.99:
                raise ValueError('Guide turns too sharply. Space the control points further apart.')
            frame.append(axis)
        x=np.asarray(frame)
        x=x*np.cos(tilt)+np.cross(tangent,x)*np.sin(tilt)
        y=np.cross(tangent,x)
        for child in range(children+1):
            mid=path.copy()
            w=profile
            if child:
                sign=(-1)**child
                mid+=sign*x*width*(.4+.14*child+.21*np.sin(t*4+index))*(1-.65*t)
                mid+=y*width*depth*(.35+.31*np.sin(t*3+child))+.36*x*width*sign*t**5
                # Child tips should break the silhouette without a uniform fringe.
                fraction=scalar(style,'variation',.38,0,1)
                delta=random.uniform(-1,1,3)
                mid+=fraction*width*(x*delta[0]+y*delta[1]+tangent*delta[2])*t**2
                w=profile*(.33-.035*child)*(1+fraction*delta[1]*.25)
            section=mid[:,None,:]+w[:,:,None]*(x[:,None,:]*np.cos(a)[None,:,None]+
                depth*y[:,None,:]*(np.sin(a)*(1-.13*np.cos(4*a)))[None,:,None])
            p,faces,uv=rings(section)
            tile=np.array([len(output)%cols,len(output)//cols])
            uv=(tile+[.055,.16]+uv*[.89,.79])/[cols,rows]
            disk=np.stack([np.cos(a)*.105,np.sin(a)*.045],1)
            for cap,offset in ((disk[::-1],.25),(disk,.75)):
                cap_uv.append((tile+[offset,.08]+cap)/[cols,rows])
            output.append((p,faces+count,uv))
            count+=len(p)
    p,q,uv=[np.concatenate(b) for b in zip(*output)]
    return p,q,uv,dict(locks=len(output),sides=sides,steps=steps,atlas=[cols,rows],caps=np.concatenate(cap_uv))


def triangles(q):
    if q.shape[1]==3:
        return q
    return q[:,[0,1,2,0,2,3]].reshape(-1,3)


def wrap_layers(p,spec,layers,mm):
    """Envelope of outermost ray hits. Preserve tilt and bridge layer edges."""
    if not layers:
        return
    n=int(spec.get('sides',80))
    a=np.arange(n)*2*np.pi/n
    radial=np.stack([np.sin(a),-np.cos(a),np.zeros(n)],1)
    rings=p.reshape(-1,n,3)
    gap=scalar(spec,'layer_gap_mm',2,.2,30)*mm
    shift=np.zeros(rings.shape[:2])
    for i,row in enumerate(rings):
        for j,x in enumerate(row):
            d=radial[j]
            for layer in layers:
                hit,normal,_,_=layer.ray_cast(x+500*mm*d,-d,500*mm+gap)
                if hit is not None:
                    shift[i,j]=max(shift[i,j],gap+np.dot(np.asarray(hit)-x,d))
    if spec.get('fit')=='strap':
        shift[:]=shift.max(0)
    for _ in range(10):
        shift=np.maximum(shift,.5*shift+.25*(np.roll(shift,1,1)+np.roll(shift,-1,1)))
    rings+=shift[:,:,None]*radial


def penetration(p,q,trees,gap,iterations,spec,mm):
    # Use nearest oriented surfaces on vertices and face centres, then verify
    # actual triangle pairs. Never infer containment from a bounding box.
    tri=triangles(q)
    def crossings():
        mesh=tree(p,tri)
        return sum(len(mesh.overlap(t)) for t in trees)
    before=crossings()
    wrap_layers(p,spec,trees[1:],mm)
    for step in range(iterations):
        change=np.zeros_like(p)
        samples=np.vstack([p,p[q].mean(1)])
        for obstacle in trees[:1]:
            for i,s in enumerate(samples):
                hit,n,_,d=obstacle.find_nearest(s)
                if d>gap and np.dot(s-np.asarray(hit),n)>=0:
                    continue
                move=gap-np.dot(s-np.asarray(hit),n)
                if move<=1.e-7:
                    continue
                ids=[i] if i<len(p) else q[i-len(p)]
                for idx in ids:
                    change[idx]+=max(0,move-change[idx].dot(n))*np.array(n)
        if not np.any(change):
            break
        p+=change
    return [before,crossings()]


def finish(root,cfg,reference,is_hair,info):
    spec=cfg['design']
    fabric,preset,depth=surface.resolve(cfg,root)
    rough,bump,weave=surface.PROFILES[fabric]
    rough=scalar(spec,'roughness',rough,.06,.95)
    size=int(scalar(spec,'resolution',512,128,2048))
    color=np.asarray(spec.get('rgb',[.68,.46,.25] if is_hair else [.19,.24,.37]),'f')
    if cfg.get('reference'):
        color=reference(cfg)
    if color.shape!=(3,) or not ((color>=0)&(color<=1)).all():
        raise ValueError('Use three sRGB components in [0,1]')
    y,x=np.mgrid[:size,:size].astype('f')/size
    tint=1.
    if is_hair:
        cols,rows=info['atlas']
        x*=cols
        y*=rows
        identity=np.floor(x)+cols*np.floor(y)
        tint=1+.061*np.sin(5.1*identity)
        x=((x%1-.055)/.89).clip(0,1)
        y=((y%1-.16)/.79).clip(0,1)
    x*=2*np.pi
    wear=scalar(spec,'wear',.16,0,1)
    strokes=scalar(spec,'paint',.75,0,1)*min(1.6,preset['stroke']*preset['strength'])
    phase=x+.045*np.sin(y*8+x*2)
    grain=np.sin(phase*21+y*3)*np.cos(phase*8-y*5)
    if not is_hair and spec.get('fit')=='panel':
        height=weave*np.sin(x*62+y*219)*np.cos(x*44-y*287)
        edge=np.zeros_like(y)
        light=1+strokes*.025*grain
    elif is_hair:
        sheen=np.exp(-((y-.43+.055*np.cos(x*2)+.063*np.cos(identity*3))/.105)**2)
        grain=np.sin(phase*5+y*2+identity)*np.cos(phase*3-y*4)
        light=tint*(.68+.45*y+strokes*(.22*sheen+.12*grain+.085*np.sin(phase*4)))
        height=.09*np.cos(phase*7)+.026*grain
        edge=np.zeros_like(y)
    else:
        edge=np.minimum(y,1-y)
        roll=np.exp(-((edge-.042)/.016)**2)
        seam=np.exp(-((edge-.069)/.009)**2)
        broad=np.sin(x*7+.7*np.cos(y*6))*np.sin(x*4-y*3)
        height=.12*roll-.064*seam+weave*np.sin(x*62+y*219)*np.cos(x*44-y*287)
        edge=np.exp(-edge*18)*(.8+.2*grain)
        light=1+strokes*(.06*broad+.026*grain)+.11*roll-.15*seam+.27*wear*edge
    pigment=np.clip(color*light[:,:,None],0,1)
    dy,dx=np.gradient(height)
    strength=bump*cfg['relief']*min(2.,depth/.5 if depth is not None else 1.)
    normal=unit(np.stack([-dx*size*strength/22,-dy*size*strength/22,np.ones_like(dx)],2))
    roughness=np.clip(rough-.13*edge*wear-.1*(light-1),.06,.96)
    def save(name,values):
        buf=np.ones((size,size,4),'f')
        buf[:,:,:3]=values
        np.save(root/(name+'.npy'),buf)
    save('paint',pigment)
    save('relief',.5+.5*normal)
    np.save(root/'roughness.npy',roughness.astype('f'))
    surface.pack_maps(root)
    return dict(fabric=fabric,swatch_rgb=np.rint(color*255).astype(int).tolist())


def build(data,cfg,root,reference):
    spec=cfg['design']
    mm=1/scalar(spec,'mm_per_unit',1000,.1,100000)
    is_hair=cfg['action']=='hair'
    v,f=data['v'],data['f']
    if not is_hair and spec.get('fit')=='panel':
        p,q,uv,info=panel(data,cfg,mm)
    else:
        p,q,uv,info=(hair if is_hair else garment)(v,f,cfg,mm)
    tri=triangles(q)
    if not is_hair:
        obstacles=[tree(v,f)]
        for i in range(len(cfg.get('parts',[]))):
            obstacles.append(tree(data['v'+str(i)],data['f'+str(i)]))
        info['triangle_pairs']=penetration(p,q,obstacles,.6*mm,5,spec,mm)
    if not np.isfinite(p).all():
        raise ValueError('Invalid surface')
    info.update(finish(root,cfg,reference,is_hair,info))
    if is_hair:
        np.save(root/'caps.npy',info.pop('caps').astype('f'))
    np.savez(root/'shell.npz',v=p.astype('f'),faces=q.astype('i'),uv=uv.astype('f'))
    if cfg.get('proof'):
        preview(root,v,f,p,tri,uv,cfg)
        info['preview']=str(root/'proof.png')
    info['control_triangles']=len(tri)+2*(info.get('sides',2)-2)*info.get('locks',0)
    info['thickness']=0 if is_hair else scalar(spec,'thickness_mm',2,.1,30)*mm
    info['emission']=scalar(spec,'emission',0,0,8)
    info['note']='Preview shows source and base colour. Check evaluated modifiers and pose.'
    return info


def panel(data,cfg,mm):
    """Extract a masked surface with its UVs. Give boundary loops a rolled edge."""
    import kit
    v,f,uv=data['v'],data['f'],data['panel_uv']
    spec=cfg['design']
    keep=data['panel_mask'][f].all(1)
    if not keep.any():
        raise ValueError('No complete faces inside the group')
    ids,local=np.unique(f[keep],return_inverse=True)
    tri=local.reshape(-1,3)
    if len(ids)>150000:
        raise ValueError('Isolate a smaller panel')
    edges=np.sort(np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),axis=1)
    pairs,count=np.unique(edges,axis=0,return_counts=True)
    if (count>2).any():
        raise ValueError('Panel has non-manifold edges')
    border=np.unique(pairs[count==1])
    lift=np.full(len(ids),scalar(spec,'gap_mm',3,.1,120)*mm)
    lift[border]+=scalar(spec,'hem_mm',.75,0,10)*mm
    p=v[ids].astype(float)+kit.normals(v,f)[ids]*lift[:,None]
    if not np.isfinite(uv[keep]).all() or uv[keep].min()<0 or uv[keep].max()>1:
        raise ValueError('Use a single UV tile')
    return p,tri,uv[keep],dict(fit='panel',hem_vertices=len(border))

def preview(root,v,f,p,tri,uv,cfg):
    """Compare the source and the addition at identical scale and depth."""
    import faceproof
    angle=np.radians(dict(left=-90,right=90,front=0,back=180,three=45)[cfg['proof']])
    axis=np.array([np.cos(angle),np.sin(angle),0])
    frame=np.stack([p@axis,p[:,2]],1)
    center=(frame.min(0)+frame.max(0))*.5
    if 'center' in cfg:
        center=(np.dot(cfg['center'],axis),cfg['center'][2])
    span=max(1.e-5,cfg.get('radius',np.ptp(frame,axis=0).max()*.65)*2)
    span/=scalar(cfg,'zoom',1,.1,10)
    base,z=faceproof.raster(v,f,angle,center,span,384,{})
    tex=np.load(root/'paint.npy',mmap_mode='r')
    if uv.shape[1]==4:
        uv=uv[:,[0,1,2,0,2,3]].reshape(-1,3,2)
    part,depth=faceproof.raster(p,tri,angle,center,span,384,dict(paint=tex,uv=uv))
    combined=np.where((depth<z)[:,:,None],part,base)
    faceproof.write(root/'proof.png',np.hstack([base,combined]))
