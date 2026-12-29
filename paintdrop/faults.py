"""Optional worker audit. All coordinates are target-local candidates for review."""
import numpy as np
from mathutils.bvhtree import BVHTree


def collect(obj,options,data):
    from .live import array,geometry,pixels
    import bpy
    deps=bpy.context.evaluated_depsgraph_get()
    if options.get('evaluated'):
        obj=obj.evaluated_get(deps)
        data.update(geometry(obj.data))
    mesh=obj.data
    colors=[]
    for m in mesh.materials:
        bs=next((n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED'),None) if m and m.use_nodes else None
        colors.append(tuple(bs.inputs['Base Color'].default_value[:3] if bs else m.diffuse_color[:3] if m else (.5,)*3))
    data['palette']=np.array(colors)
    data['slots']=array(mesh.loop_triangles,'material_index',1,'i').ravel()
    if options.get('contact'):
        im=bpy.data.images[options['contact']]
        data['contact']=pixels(im)[:,:,0]
        data['uvtri']=array(mesh.uv_layers.active.data,'uv',2)[array(mesh.loop_triangles,'loops',3,'i')]
    for i,name in enumerate(options.get('parts',[])):
        other=bpy.context.scene.objects[name]
        if options.get('evaluated'):
            other=other.evaluated_get(deps)
        mat=np.array(obj.matrix_world.inverted()@other.matrix_world)
        g=geometry(other.data)
        data['v%d'%i]=g['v']@mat[:3,:3].T+mat[:3,3]
        data['f%d'%i]=g['f']


def scan(data,opt):
    v,f=data['v'],data['f']
    result={}
    def add(name,locations):
        if len(locations):
            result[name]=dict(count=len(locations),locations=np.round(np.asarray(locations[:6],float),6).tolist())
    tri=v[f]
    area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    longest=np.max(np.sum((tri-np.roll(tri,1,1))**2,axis=2),axis=1)
    edges=np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1)
    _,index,count=np.unique(edges,axis=0,return_index=True,return_counts=True)
    border=np.zeros(len(f),bool)
    border[index[count==1]%len(f)]=True
    add('loose slivers',tri[border&(area<.025*longest)].mean(1))
    palette=data['palette']
    if len(palette)>1:
        order=np.lexsort(edges.T)
        same=np.where((edges[order[:-1]]==edges[order[1:]]).all(1))[0]
        slots=data['slots']
        diff=palette[slots[order[same]%len(f)]]-palette[slots[order[same+1]%len(f)]]
        add('material jumps',v[edges[order[same[np.linalg.norm(diff,axis=1)>.45]]]].mean(1))
    if 'contact' in data:
        import projection
        img=data['contact']
        h,w=img.shape
        local=sum(np.roll(img,d,axis=ax)*.25 for d in (-1,1) for ax in (0,1))
        specks=abs(img-local)>.38
        hits=[]
        for ix,x,y,bary in projection._samples(data['uvtri']*[w,h]-.5,w,0,h):
            ok=specks[y,x]
            hits.extend((tri[ix[ok]]*bary[ok,:,None]).sum(1))
        add('contact specks',hits)
    if opt.get('parts'):
        base=BVHTree.FromPolygons(v.tolist(),f.tolist(),all_triangles=True)
        for i,name in enumerate(opt['parts']):
            other=BVHTree.FromPolygons(data['v%d'%i].tolist(),data['f%d'%i].tolist(),all_triangles=True)
            ids=sorted({k for k,j in base.overlap(other)})
            if ids:
                add('intersection '+name,tri[ids].mean(1))
    return dict(candidates=result,evaluated=bool(opt.get('evaluated')),units='local XYZ; first six per type')
