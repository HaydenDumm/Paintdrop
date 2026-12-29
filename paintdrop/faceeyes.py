"""Opt-in eye construction in the isolated worker. Dimensions are mm."""
import bpy
import bmesh
import numpy as np
from mathutils.bvhtree import BVHTree
from face import sample,value
from parts import save


def painted(name,p,f,rgb,glow,world):
    me=bpy.data.meshes.new(name)
    me.from_pydata(world(np.asarray(p)).tolist(),[],f)
    mat=bpy.data.materials.new(name)
    mat.use_nodes=True
    nodes=mat.node_tree.nodes
    shader=next(n for n in nodes if n.type=='BSDF_PRINCIPLED')
    for key,colors in [('Base Color',rgb),('Emission Color',glow)]:
        attr=me.color_attributes.new(name=key,type='FLOAT_COLOR',domain='POINT')
        attr.data.foreach_set('color',np.column_stack([colors,np.ones(len(p))]).astype('f').ravel())
        node=nodes.new('ShaderNodeVertexColor')
        node.layer_name=key
        mat.node_tree.links.new(node.outputs[0],shader.inputs[key])
    shader.inputs['Emission Strength'].default_value=1
    shader.inputs['Roughness'].default_value=.38
    me.materials.append(mat)
    me.update()
    return me


def ball(u,l,skin,cfg,world,iris):
    # Closed globe with a corneal cap following the sampled face depth.
    x0,x1=sorted([u[0,0],u[-1,0]])
    cx=(x0+x1)/2
    top=value(u,cx)
    bottom=value(l,cx)
    cz=(top+bottom)/2
    radius=(x1-x0)*.62
    # Upper and lower lids crop a circle. Horizontal span is the stable fit.
    ratio=cfg.get('iris_fraction')
    if ratio is None and 'style' in cfg and iris is None:
        ratio={'natural':.42,'stylized':.56,'angular':.44}[cfg['style']]
    if ratio is not None and not .2<=float(ratio)<=.85:
        raise ValueError('Iris diameter must be 20–85% of eye width')
    inferred=(np.ptp(iris[:,0])/2 if iris is not None else .47*(top-bottom))
    ir=cfg.get('iris_radius',float(ratio)*(x1-x0)/2 if ratio is not None else inferred)
    ir*=float(cfg.get('iris_scale',1.))
    if not .6 <= cfg.get('iris_scale',1.) <= 1.5:
        raise ValueError('Use iris_scale between 0.6 and 1.5')
    if min(ir,radius,top-bottom)<=0:
        raise ValueError('Check lid height and iris radius')
    gx,gz=cfg.get('gaze',[0,0])
    xg=cx+radius*(gx-cx/max(50,cfg.get('distance',1500)))
    zg=top-ir*cfg.get('hang',.57)+radius*gz
    n=160
    t,r=np.meshgrid(np.arange(n)*2*np.pi/n,np.linspace(0,np.pi,113)[1:-1])
    x=np.r_[cx,(cx+radius*np.cos(t)*np.sin(r)).ravel(),cx]
    z=np.r_[cz,(cz+radius*np.sin(t)*np.sin(r)).ravel(),cz]
    depth=np.r_[1,np.cos(r).ravel(),-1]
    y=skin(x,z)+cfg.get('inset',1.4)+radius*(1-depth)*.45
    xyz=np.stack([x,y,z],1)
    faces=[(0,i+1,(i+1)%n+1) for i in range(n)]
    for j in range(len(r)-1):
        for i in range(n):
            a=1+j*n+i
            b=1+j*n+(i+1)%n
            faces.append((a,a+n,b+n,b))
    end=len(x)-1
    faces.extend((end,end-n+(i+1)%n,end-n+i) for i in range(n))
    dx,dz=(x-xg)/ir,(z-zg)/ir
    d=np.hypot(dx,dz)
    shadow=np.clip((value(u,x)-z)/max(.1,ir*.65),0,1)
    base=np.tile(np.clip(cfg.get('white',[.77,.72,.7]),.02,.93),(len(x),1))
    pigment=np.array(cfg.get('iris',[.11,.32,.64]))
    if pigment.shape!=(3,) or not np.isfinite(pigment).all():
        raise ValueError('Choose three finite iris color channels')
    ring,pupil=cfg.get('ring',.84),cfg.get('pupil',.37)
    if not .1<=pupil<ring<=1:
        raise ValueError('Set pupil inside the limbal ring')
    # Anti-alias the limbus and pupil over one vertex interval.
    edge=np.clip(radius*np.pi/(112*ir),.015,.12)
    def disk(r):
        t=np.clip(.5+(r-d)/(2*edge),0,1)
        return (t*t*(3-2*t))[:,None]
    phase=np.arctan2(dz,dx)
    fibers=np.sin(phase*21+np.cos(phase*13)+d*3)[:,None]
    stroma=pigment*np.clip(.84-.60*dz[:,None]+.065*fibers,.13,1.5)
    stroma*=.21+.79*disk(ring)
    stroma+=.07*pigment*np.exp(-((d[:,None]-pupil-.11)/.075)**2)
    stroma=stroma*(1-disk(pupil))+.006*disk(pupil)
    base=base*(1-disk(1))+stroma*disk(1)
    base*=1-cfg.get('shadow',.55)*(1-shadow[:,None])
    hx,hz=cfg.get('highlight',[-.26,.19])
    light=np.clip((cfg.get('glint',.19)-np.hypot(dx-hx,dz-hz))*15,0,1)[:,None]
    light*=np.clip(cfg.get('brightness',1.),0.,2.)
    return painted('Eye',xyz,faces,base+light,np.repeat(light,3,1),world)


def trim(u,brow,skin,cfg,world):
    p,f,colors=[],[],[]
    # A continuous tapered ribbon and a few directional lash clusters.
    def ribbon(curve,widths,offset,shade):
        start=len(p)
        for j,((x,z),w) in enumerate(zip(curve,widths)):
            y=skin([x],[z])[0]-.25
            p.extend([(x,y,z),(x,y-offset*w,z+w)])
            colors.extend([shade[j]]*2)
            if j:
                i=start+2*j
                f.append((i-2,i-1,i+1,i))
    t=np.linspace(0,1,len(u))
    ribbon(u,(.12+t*.65)*cfg.get('lash',1),1.3,np.full((len(u),3),.012))
    for j in range(5,len(u)-2,3):
        i=len(p)
        x,z=u[j]
        y=skin([x],[z])[0]-.3
        w=(.6+2.7*t[j])*cfg.get('lash',1)
        p.extend([(x-.38,y,z),(x+.38,y,z),(x+np.sign(x)*w*.65,y-w,z+w*.58)])
        f.append((i,i+1,i+2))
        colors.extend([[.01,.005,.004]]*3)
    if brow is not None:
        c=sample(brow[:,:2],120)
        q=np.linspace(0,1,len(c))
        taper=np.sin(q*np.pi)**.55
        shade=np.array(cfg.get('brow_color',[.10,.05,.024]))[None,:]
        # Vertex-painted strokes share the traced arc but vary in direction and length.
        width=taper*cfg.get('brow_width',2.5)
        ribbon(c,width,.08,shade*(1+.21*np.sin(113*q+np.sin(43*q)))[:,None])
        rng=np.random.default_rng(12)
        for j in range(1,len(c)-13,2):
            end=j+int(rng.integers(5,13))
            t=np.linspace(0,1,7)
            seg=sample(c[j:end],7)
            seg[:,1]+=width[j]*(t*.7+rng.uniform(.02,.45))
            ribbon(seg,np.sin(t*np.pi)*.18,1.6,np.broadcast_to(shade*rng.uniform(.3,.8),(7,3)))
    return painted('Lids',p,f,colors,np.zeros_like(colors),world)


def prepare(v,f,a,doc,opt,root,warnings):
    cfg=opt.get('eyes',{})
    if 'gaze' in opt.get('expression',{}):
        cfg=dict(cfg,gaze=opt['expression']['gaze'])
    tree=BVHTree.FromPolygons(v.tolist(),f.tolist(),all_triangles=True)
    start=float(v[:,1].min()-10)
    def skin(xs,zs):
        hits=[tree.ray_cast((x,start,z),(0,1,0))[0] for x,z in zip(xs,zs)]
        if any(p is None for p in hits):
            raise ValueError('Trace outside face. Check closed eye patch')
        return np.array([p.y for p in hits])
    def world(p):
        return (p+doc['origin_mm'])/doc.get('mm_per_unit',1000)
    with bpy.data.libraries.load(str(root/'source.blend')) as (src,dst):
        dst.meshes=[src.meshes[0]]
    mesh=dst.meshes[0]
    original_uv = None
    if mesh.uv_layers.active:
        original_uv = np.array([[mesh.uv_layers.active.data[j].uv[:] for j in tri.loops] for tri in mesh.loop_triangles])
    bm=bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()
    orig=list(bm.verts)
    parts={opt['object']:mesh}
    for side in ('L','R'):
        upper,lower=[a[k+'.'+side] for k in ('upper','lower')]
        if any(len(q)<3 or np.any(q[:,2]<1) for q in (upper,lower)):
            raise ValueError('Trace both lids visibly before cutting')
        u,l=[sample(q[:,:2],49) for q in (upper,lower)]
        if np.max(abs(u[[0,-1]]-l[[0,-1]]))>.55:
            raise ValueError('Order both lids inner to outer, matching corners')
        ring=np.vstack([u,l[-2:0:-1]])
        center=ring.mean(0)
        x,z=ring.T
        left,right=min(x),max(x)
        pad=doc['height_mm']*.032
        X,Y,Z=v.T
        ids=np.flatnonzero((X>left-pad)&(X<right+pad)&(Z>value(l,X)-pad)&(Z<value(u,X)+pad))
        ids=ids[np.abs(Y[ids]-skin(X[ids],Z[ids]))<1]
        if len(ids)<8:
            raise ValueError('Need denser skin around each eye')
        doomed={orig[i] for i in ids}
        adjacent={a for vtx in doomed for e in vtx.link_edges for a in e.verts if a not in doomed}
        bmesh.ops.delete(bm,geom=list(doomed),context='VERTS')
        boundary={e for a0 in adjacent for e in a0.link_edges if e.is_boundary}
        if len(boundary)<6:
            raise ValueError('Expected closed, manifold skin')
        prev=None
        thickness=float(cfg.get('thickness',.85))
        if not 0<thickness<cfg.get('inset',1.4):
            raise ValueError('Lid thickness must be positive and less than globe inset')
        for offset,dy in [(0,thickness),(0,0),(.65,-.35),(1.3,.08),(1.8,-.16)]:
            d=ring-center
            q=ring+offset*d/np.maximum(.01,np.linalg.norm(d,axis=1,keepdims=True))
            xyz=np.column_stack([q[:,0],skin(*q.T)+dy,q[:,1]])
            loop=[bm.verts.new(p) for p in world(xyz)]
            if prev:
                for j in range(len(loop)):
                    bm.faces.new((prev[j-1],prev[j],loop[j],loop[j-1]))
            prev=loop
        edges={e for a0 in loop for e in a0.link_edges if e.is_boundary}
        bmesh.ops.bridge_loops(bm,edges=list(edges|boundary))
        if any(e.is_boundary for e in edges|boundary):
            raise ValueError('Unstitched lid; increase density or refine trace')
        parts['Eyeball.'+side]=ball(u,l,skin,cfg,world,a.get('iris.'+side))
        parts['Lashes.'+side]=trim(u,a.get('brow.'+side),skin,cfg,world)
    fresh=[face for face in bm.faces if face.index<0]
    if original_uv is not None:
        from mathutils.geometry import barycentric_transform
        from mathutils import Vector
        uv=bm.loops.layers.uv.active
        for face in fresh:
            for item in face.loops:
                p=np.array(item.vert.co)*doc.get('mm_per_unit',1000)-doc['origin_mm']
                hit,_,idx,_=tree.ray_cast((p[0],start,p[2]),(0,1,0))
                if hit is not None:
                    coords=[Vector(q) for q in v[f[idx]]]
                    mapped=[Vector((u,t,0)) for u,t in original_uv[idx]]
                    item[uv].uv=barycentric_transform(hit,*coords,*mapped)[:2]
    bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
    bm.to_mesh(mesh)
    bm.free()
    save(parts,root)
    return dict(topology='Eye patches rebuilt. Rebind landmarks after apply.',parts=list(parts),warnings=warnings)
