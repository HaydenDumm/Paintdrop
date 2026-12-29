"""Pack fine reference details separately from the editable vertex paint."""
import bpy
import numpy as np


def unwrap(obj,res):
    if not bpy.app.background:raise ValueError('Unwrap in a reconstruction worker')
    bpy.ops.object.select_all(action='DESELECT')
    bpy.context.view_layer.objects.active=obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    try:
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.uv.smart_project(angle_limit=1.17,island_margin=1.6/res,scale_to_bounds=True)
        bpy.ops.uv.select_all(action='SELECT')
        bpy.ops.uv.seams_from_islands()
    finally:
        bpy.ops.object.mode_set(mode='OBJECT')
    me=obj.data
    tri=np.empty(len(me.loop_triangles)*3,'i')
    me.loop_triangles.foreach_get('loops',tri)
    uv=np.empty(len(me.loops)*2,'f')
    me.uv_layers.active.data.foreach_get('uv',uv)
    points=uv.reshape(-1,2)[tri].reshape(-1,3,2)
    me.loop_triangles.foreach_get('vertices',tri)
    return points*res-.5,tri.reshape(-1,3)


def batches(uv,res):
    """Rasterize triangles in chunks including the case of a single large chart."""
    lo=np.maximum(0,np.ceil(uv.min(1)).astype(int))
    span=np.maximum(0,np.minimum(res-1,np.floor(uv.max(1)).astype(int))+1-lo)
    a,b,c=uv.transpose(1,0,2)
    u,v=b-a,c-a
    det=u[:,0]*v[:,1]-u[:,1]*v[:,0]
    end=np.cumsum(span.prod(1)*(abs(det)>1.e-7))
    if end[-1]>256_000_000:raise ValueError('Invalid atlas coverage')
    for start in range(0,end[-1],131072):
        k=np.arange(start,min(start+131072,end[-1]))
        i=np.searchsorted(end,k,side='right')
        y,x=divmod(end[i]-1-k,span[i,0])
        x+=lo[i,0]
        y+=lo[i,1]
        dx,dy=x-a[i,0],y-a[i,1]
        t=(dx*v[i,1]-dy*v[i,0])/det[i]
        s=(dy*u[i,0]-dx*u[i,1])/det[i]
        valid=(s>=-1e-6)&(t>=-1e-6)&(s+t<=1.000001)
        if valid.any():yield i[valid],x[valid],y[valid],np.column_stack((1-s-t,t,s))[valid]


def expand(pic):
    valid=pic[:,:,3]>0
    covered=int(valid.sum())
    if not covered:raise ValueError('No UV coverage')
    for _ in range(4):
        new=valid.copy()
        for axis in (0,1):
            for step in (-1,1):
                edge=np.roll(valid,step,axis)&~new
                if axis==0:edge[0 if step>0 else -1,:]=False
                else:edge[:,0 if step>0 else -1]=False
                y,x=np.where(edge)
                pic[y,x]=pic[y-step*(axis==0),x-step*(axis==1)]
                new|=edge
        valid=new
    pic[:,:,3]=1
    return covered


def hair_paint(coords,labels,rgb):
    # A profile eye and cheek often project onto the outside of a temple
    # lock. Establish a robust hair gamut from the upper cap only. Restrict
    # the rejection to traced clumps to keep ornaments and dyed ends.
    locks=np.char.startswith(np.asarray(labels,dtype=str),'hair.')
    cap=labels=='hair'
    if not locks.any() or cap.sum()<50:return rgb,np.zeros(len(coords))
    sample=rgb[cap & (coords[:,2]<=np.median(coords[cap,2]))]
    if not len(sample):return rgb,np.zeros(len(coords))
    srgb=np.clip(sample,0,1)**(1/2.2)
    tone=np.median(srgb,axis=0)
    chroma=tone-tone.mean()
    spread=np.percentile(np.linalg.norm(srgb-srgb.mean(1,keepdims=True)-chroma,axis=1),88)
    if spread>.19:return rgb,np.zeros(len(coords))
    x=rgb[locks].clip(0,1)**(1/2.2)
    d=np.linalg.norm(x-x.mean(1,keepdims=True)-chroma,axis=1)
    light=x.mean(1)-tone.mean()
    reject=np.maximum((d-max(.055,spread))/.085,(abs(light)-.16)/.16).clip(0,1)
    # Suppress the profile's second iris even in dark hair.
    reject=np.maximum(reject,.88*(labels[locks]=='hair.temple'))
    tint=(tone[None,:]+.085*np.tanh(light/.13)[:,None]).clip(.01,1.)
    cleaned=rgb.copy()
    cleaned[locks]=((1.-reject[:,None])*x+reject[:,None]*tint)**2.2
    protect=np.zeros(len(coords))
    protect[locks]=reject
    return cleaned,protect


def project(obj,coords,visible,rgb,face,labels,res=2048):
    # Existing fabric graphs, fitted pieces and hand-authored UVs take priority.
    mesh=obj.data
    uv,tri=unwrap(obj,res)
    pic=np.zeros((res,res,4),np.float32)
    rgb,protect=hair_paint(coords,labels,rgb)
    sources=[]
    for name,(weight,c) in visible.items():
        axis=int(name.startswith('side'))
        mask=c.mask.astype('f')
        score=weight**1.45*(1-protect)**3
        if axis:score*=1.-.95*face
        elif name=='front':score*=1.+face
        sources.append((score,axis,c,mask))
    for idx,x,y,b in batches(uv,res):
        ids=tri[idx]
        def interp(data):return np.einsum('ni,ni...->n...',b,data[ids])
        pos=interp(coords)
        base=interp(rgb)
        total=np.zeros(len(idx))
        detail=np.zeros_like(base)
        for score,axis,c,mask in sources:
            w=interp(score)
            use=w>.002
            if not use.any():continue
            h,z=pos[use,axis],pos[use,2]
            weight=w[use]*c.at(mask,h,z)**4
            sample=c.at(c.img,h,z)
            color=np.where(sample<.04045,sample/12.92,((sample+.055)/1.055)**2.4)
            # Reject foreign markings and profile arms crossing a hip.
            delta=np.linalg.norm(color-base[use],axis=1)
            weight*=np.clip((.68-delta)/.44,.0,1.)
            detail[use]+=weight[:,None]*color
            total[use]+=weight
        mix=.94*np.clip(total/.19,0.,1.)
        pic[y,x,:3]=base+(detail/np.maximum(total,1.e-9)[:,None]-base)*mix[:,None]
        pic[y,x,3]=1.
    covered=expand(pic)
    img=bpy.data.images.new('PD | Sheet detail',res,res,alpha=False)
    img.colorspace_settings.name='sRGB'
    linear=np.clip(pic[:,:,:3],0,1)
    pic[:,:,:3]=np.where(linear<.0031308,12.92*linear,1.055*linear**(1/2.4)-.055)
    img.pixels.foreach_set(pic.ravel())
    img.update()
    img.pack()
    if not img.packed_file:raise RuntimeError('Could not pack the reference atlas')
    img.filepath_raw='//Paintdrop/sheet-detail.png'
    graph=obj.active_material.node_tree
    node=graph.nodes.new('ShaderNodeTexImage')
    node.location=(-560,240)
    node.image=img
    bsdf=graph.nodes['Principled BSDF']
    graph.links.new(node.outputs['Color'],bsdf.inputs['Base Color'])
    bsdf.inputs['Roughness'].default_value=.61
    obj['pd_sheet_atlas']=True
    return dict(size=res,protected_lock_vertices=int((protect>.5).sum()),texels=covered,seams=sum(e.use_seam for e in mesh.edges))
