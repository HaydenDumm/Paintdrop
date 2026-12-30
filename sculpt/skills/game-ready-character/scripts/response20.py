"""Conservative material response for one automatically unwrapped sheet.

Only affect the generated slot. A paired signed curvature and high-frequency
pigment derivative gives gentle relief. Never sample gradients across charts.
"""
import bpy
import numpy as np


def fields(coords,tri,labels):
    # Sample the mean curvature at the original sculpt resolution.
    a,b,c=tri.T
    # Canvas rows grow down. This reflection reverses face winding.
    normals=np.cross(coords[c]-coords[a],coords[b]-coords[a])
    n=len(coords)
    def sum_at(ids,v):
        return np.stack([np.bincount(ids,q,minlength=n) for q in v.T],1)
    normal=sum_at(a,normals)+sum_at(b,normals)+sum_at(c,normals)
    normal/=np.maximum(1e-8,np.linalg.norm(normal,axis=1,keepdims=True))
    force=np.zeros((n,3))
    for i,j in ((a,b),(b,c),(c,a)):
        force+=.5*(sum_at(i,coords[j]-coords[i])+sum_at(j,coords[i]-coords[j]))
    local=force/np.maximum(1,np.bincount(tri.ravel(),minlength=n))[:,None]
    concave=np.clip((normal*local).sum(1)/1.25,-1,1)
    rough=np.full(n,.61,'f')
    for value,regions in [(.51,['head','ear','hand','neck','muzzle','mouth','nose']),
                          (.35,['eye']),(.49,['foot']),(.74,['skirt','drape','torso'])]:
        rough[np.isin(labels,regions)]=value
    rough[np.char.startswith(labels.astype(str),'hair')]=.4
    return np.stack([rough,concave],1).astype('f')


def packed(graph,name,array,x,y):
    height,width=array.shape[:2]
    image=bpy.data.images.new('PD | Sheet '+name,width,height,alpha=False)
    image.colorspace_settings.name='Non-Color'
    image.pixels.foreach_set(array.ravel())
    image.update()
    image.pack()
    if not image.packed_file:raise ValueError('Unable to pack '+name)
    image.filepath_raw='//Paintdrop/sheet-'+name+'.png'
    node=graph.nodes.new('ShaderNodeTexImage')
    node.image=image
    node.location=(x,y)
    node['pd_map']=name
    return node


def apply(graph,bsdf,pigment,field):
    # Four samples per map pixel. Chart padding already carries the nearest
    # color, and very bright transitions are never embossed as deep ridges.
    h,w=field.shape[:2]
    def reduce(a):
        return a.reshape(h//2,2,w//2,2).mean(axis=(1,3))
    coverage=reduce((field[:,:,0]>0).astype('f'))
    valid=coverage>0
    rough=reduce(field[:,:,0])/np.maximum(.25,coverage)
    bend=reduce(field[:,:,1])/np.maximum(.25,coverage)
    rough[~valid]=.6
    # Use luminance in linear light. Only the band between two blur widths
    # affects the normal map, so broad painted lighting stays flat.
    tone=np.sqrt(np.maximum(0,reduce(pigment[:,:,:3]@np.array([.213,.715,.072],'f'))))
    smooth=tone.copy()
    inner=coverage==1.
    inner[[0,-1]]=False
    inner[:,[0,-1]]=False
    for _ in range(2):
        smooth=(4*smooth+np.roll(smooth,1,0)+np.roll(smooth,-1,0)+np.roll(smooth,1,1)+np.roll(smooth,-1,1))*.125
        old=inner.copy()
        for i in (0,1):inner&=np.roll(old,1,i)&np.roll(old,-1,i)
    height=np.clip(tone-smooth,-.08,.08)*.44-bend*.042
    y,x=np.gradient(height)
    x*=inner
    y*=inner
    zz=np.reciprocal(np.sqrt(1+x*x+y*y))
    out=np.ones((h//2,w//2,4),'f')
    out[:,:,0]=.5-.5*x*zz
    out[:,:,1]=.5-.5*y*zz
    out[:,:,2]=.5+.5*zz
    tex=packed(graph,'normal',out,-925,-845)
    normal=graph.nodes.new('ShaderNodeNormalMap')
    normal.location=(-515,-785)
    link=graph.links.new
    link(tex.outputs['Color'],normal.inputs['Color'])
    link(normal.outputs[0],bsdf.inputs['Normal'])
    out[:,:,0]=1.-.16*np.maximum(0,bend)
    out[:,:,1]=np.clip(rough+.035*bend,.26,.86)
    out[:,:,2]=0
    tex=packed(graph,'orm',out,-920,-375)
    split=graph.nodes.new('ShaderNodeSeparateColor')
    split.location=(-515,-360)
    link(tex.outputs['Color'],split.inputs[0])
    link(split.outputs[1],bsdf.inputs['Roughness'])
    link(split.outputs[2],bsdf.inputs['Metallic'])
    name='glTF Material Output'
    group=bpy.data.node_groups.get(name)
    if not group:
        group=bpy.data.node_groups.new(name,'ShaderNodeTree')
        group.interface.new_socket(name='Occlusion',in_out='INPUT',socket_type='NodeSocketFloat')
        group.nodes.new('NodeGroupInput')
    if group.bl_idname=='ShaderNodeTree':
        node=graph.nodes.new('ShaderNodeGroup')
        node.node_tree=group
        node.location=(-260,-780)
        if node.inputs.get('Occlusion'):link(split.outputs[0],node.inputs['Occlusion'])
    return dict(normal=w//2,orm=w//2,occlusion='local cavity approximation')
