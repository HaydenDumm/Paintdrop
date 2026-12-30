"""Production cage. Cut shared edges on the rig's region contours, then
transfer pose keys, UV-bake and measure the actual animated result in Studio.
"""
import bmesh
import bpy
import numpy as np
from . import forms, quadguide, tailor, vision, projection, surface18, rig_review
from .anatomy18 import PREFIX


def rings(obj,levels):
    """Insert connected support edges along level sets of smooth region weights."""
    allowed=('lid','lips','eye','mouth','deltoid','hip','knee','elbow','shoulder','thumb','index','middle','ring','little')
    ids={g.index:g.name[len(PREFIX):] for g in obj.vertex_groups if g.name.startswith(PREFIX)
         and g.name[len(PREFIX):].lower().split(".")[0] in (*allowed,"upper lid","lower lid")}
    result={}
    if not ids or len(levels)==0:return result
    bm=bmesh.new()
    try:
        bm.from_mesh(obj.data)
        weights=bm.verts.layers.deform.active
        if not weights:return result
        for group,label in ids.items():
            for t in levels:
                hit={}
                for v in bm.verts:
                    x=v[weights].get(group,0.)
                    if x<=t:continue
                    for edge in v.link_edges:
                        y=edge.other_vert(v)[weights].get(group,0.)
                        if y<=t:hit[edge]=(v,(x-t)/(x-y))
                crossings={}
                for edge in hit:
                    for poly in edge.link_faces:
                        crossings.setdefault(poly,[]).append(edge)
                # No isolated cuts through saddles. Each vertex belongs to one
                # source edge, so adjacent polygons share the inserted vertex.
                pairs=[(poly,a[0],a[1]) for poly,a in crossings.items() if len(a)==2]
                inserted={}
                for edge in {e for _,a,b in pairs for e in (a,b)}:
                    start,s=hit[edge]
                    _,inserted[edge]=bmesh.utils.edge_split(edge,start,max(.14,min(.86,s)))
                count=0
                for face,a,b in pairs:
                    i,j=inserted[a],inserted[b]
                    if not bm.edges.get((i,j)):
                        other,_=bmesh.utils.face_split(face,i,j)
                        if other:count+=1
                if count:result[label]=result.get(label,0)+count
        bm.normal_update()
        if any(f.calc_area()<=0 for f in bm.faces):raise ValueError('Degenerate region cut. Lower the ring count.')
        bm.to_mesh(obj.data)
        obj.data.update()
        return result
    finally:
        bm.free()


def hits(tree,v,f,p):
    """Closest triangle indices, barycentrics and geometric distances."""
    found=[tree.find_nearest(point) for point in p]
    index=np.array([r[2] for r in found])
    closest=np.array([tuple(r[0]) for r in found])
    a,b,c=v[f[index]].transpose(1,0,2)
    u,w,q=b-a,c-a,closest-a
    def dot(a,b):return (a*b).sum(1)
    uu,uw,ww,uq,wq=dot(u,u),dot(u,w),dot(w,w),dot(u,q),dot(w,q)
    det=np.maximum(uu*ww-uw*uw,1e-30)
    s=(uq*ww-wq*uw)/det
    t=(wq*uu-uq*uw)/det
    bary=np.clip(np.column_stack((1-s-t,s,t)),0,1)
    bary/=np.maximum(bary.sum(1,keepdims=True),1.e-10)
    return index,bary,np.linalg.norm(p-closest,axis=1)


def transfer(src,low,tree,v,f):
    """Use the original key values (including drivers) as a single control source."""
    shapes=src.data.shape_keys
    if not shapes:return 0
    basis=forms.coords(low)
    idx,b,_=hits(tree,v,f,basis)
    def interpolate(x):return np.einsum('nij,ni->nj',x[f[idx]],b)
    offsets=[]
    rest=basis.copy()
    for k in shapes.key_blocks[1:]:
        vec=forms.field(k.data)-forms.field(k.relative_key.data)
        if k.vertex_group:vec*=forms.weights(src,k.vertex_group)[:,None]
        d=interpolate(vec)
        if not k.mute:rest-=k.value*d
        offsets.append((k,d))
    low.data.vertices.foreach_set('co',rest.astype('f').ravel())
    low.shape_key_add(name='Basis',from_mix=False)
    for k,d in offsets:
        control=low.shape_key_add(name=k.name,from_mix=False)
        control.data.foreach_set('co',(rest+d).astype('f').ravel())
        control.slider_min,control.slider_max=k.slider_min,k.slider_max
        control.mute=k.mute
        driver=control.driver_add('value').driver
        driver.type='AVERAGE'
        var=driver.variables.new()
        var.type='SINGLE_PROP'
        target=var.targets[0]
        target.id_type='KEY'
        target.id=shapes
        target.data_path=k.path_from_id('value')
    low.data.update()
    bpy.context.view_layer.update()
    return len(offsets)


def unwrap(low,res):
    bpy.ops.object.select_all(action='DESELECT')
    bpy.context.view_layer.objects.active=low
    low.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    try:
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.uv.smart_project(angle_limit=1.14,island_margin=1.9/res,scale_to_bounds=True)
        bpy.ops.uv.select_all(action='SELECT')
        bpy.ops.uv.seams_from_islands()
    finally:bpy.ops.object.mode_set(mode='OBJECT')


def unit(a):return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1.e-12)


def bake(src,low,tree,v,f,res):
    """Transfer albedo and smooth sculpt normals to a packed tangent-space atlas."""
    mesh=low.data
    mesh.polygons.foreach_set('use_smooth',np.ones(len(mesh.polygons),'?'))
    mesh.update()
    unwrap(low,res)
    # Tangent calculation requires triangles or quads. Split just the n-gons
    # left by the loop turns. Preserve UV corners and rig weights.
    bm=bmesh.new()
    try:
        bm.from_mesh(mesh)
        bmesh.ops.triangulate(bm,faces=[p for p in bm.faces if len(p.verts)>4])
        bm.to_mesh(mesh)
    finally:bm.free()
    mesh.update()
    mesh.calc_tangents()
    loop=forms.field(mesh.loop_triangles,'loops',3,'i')
    uv=forms.field(mesh.uv_layers.active.data,'uv',2)[loop]*res-.5
    coords=forms.coords(low)
    faces=forms.faces(low)
    normals=forms.field(mesh.loops,'normal')
    tangent=forms.field(mesh.loops,'tangent')
    sign=forms.field(mesh.loops,'bitangent_sign',1)
    detail=np.zeros_like(v)
    a,b,c=v[f].transpose(1,0,2)
    for i in f.T:np.add.at(detail,i,np.cross(b-a,c-a))
    detail=unit(detail)
    part=vision.Part(src)
    cache={}
    color=np.ones((res,res,4),'f')
    normal=np.ones_like(color)
    normal[:,:,:2]=.5
    active=np.zeros((res,res),bool)
    error=[]
    for tri,x,y,bary in projection._samples(uv,res,0,res):
        def interp(q):return np.einsum('nij,ni->nj',q,bary)
        p=interp(coords[faces[tri]])
        idx,b,dist=hits(tree,v,f,p)
        error.append(dist)
        n=unit(interp(normals[loop[tri]]))
        t=interp(tangent[loop[tri]])
        t=unit(t-n*(n*t).sum(1,keepdims=True))
        bit=np.cross(n,t)*np.sign(interp(sign[loop[tri]]))
        high=unit(np.einsum('nij,ni->nj',detail[f[idx]],b))
        ts=np.einsum('nij,nj->ni',np.stack([t,bit,n],axis=1),high)
        ts[ts[:,2]<=.1]=(0,0,1)
        color[y,x,:3]=part.color(idx,b,cache)
        normal[y,x,:3]=ts*.5+.5
        active[y,x]=True
    mesh.free_tangents()
    if not active.any():raise ValueError('No valid UVs')
    for img in (color,normal):projection._bleed(img,active,np.ones_like(active),active)
    mat=bpy.data.materials.new('PD | Baked '+src.name)
    mat.use_nodes=True
    mesh.materials.append(mat)
    nodes,links=mat.node_tree.nodes,mat.node_tree.links
    bsdf=nodes.get('Principled BSDF')
    for label,pixels,srgb in [('Pigment',color,True),('Normal',normal,False)]:
        tex=nodes.new('ShaderNodeTexImage')
        tex.location=(-690,260 if srgb else -80)
        tex.image=surface18.packed(src.name+' '+label,pixels,color=srgb)
        source=tex.outputs['Color']
        if not srgb:
            convert=nodes.new('ShaderNodeNormalMap')
            convert.location=(-350,-80)
            links.new(source,convert.inputs['Color'])
            source=convert.outputs['Normal']
        links.new(source,bsdf.inputs['Base Color' if srgb else 'Normal'])
    return dict(resolution=res,coverage=int(active.sum()),seams=sum(e.use_seam for e in mesh.edges),
                p95_mm=round(float(np.percentile(np.concatenate(error),95)*1000*forms.cf._scale(src)),4))


def stress(low,rig,spec):
    """Track symmetric edge stretch/compression in the actual evaluated poses."""
    if not rig:return {}
    view=bpy.context.view_layer
    original=rig.data.pose_position
    channels={b.name:b.matrix_basis.copy() for b in rig.pose.bones}
    edges=forms.field(low.data.edges,'vertices',2,'i')
    def lengths():
        view.update()
        mesh=low.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        p=forms.field(mesh.vertices)
        return np.maximum(np.linalg.norm(p[edges[:,0]]-p[edges[:,1]],axis=1),1.e-8)
    rows={}
    try:
        rig.data.pose_position='REST'
        rest=lengths()
        rig.data.pose_position='POSE'
        for name,commands,missing in rig_review.pose_set(rig,spec):
            for bone,rot in commands:bone.matrix_basis=channels[bone.name]@rot
            correction=None
            if spec['production'].get('correct',True) and not missing:
                from . import tension19
                correction=tension19.correct(low,rig,commands,name,edges,lengths,rest)
            ratio=lengths()/rest
            if not np.isfinite(ratio).all():raise ValueError('Nonfinite weights in '+name)
            rows[name]=dict(missing=missing,correction=correction,p01_p99=np.percentile(ratio,[1,99]).round(4).tolist(),
                            extreme_edges=int(((ratio<.5)|(ratio>2.)).sum()))
            for bone,rot in commands:bone.matrix_basis=channels[bone.name]
    finally:
        for bone in rig.pose.bones:bone.matrix_basis=channels[bone.name]
        rig.data.pose_position=original
        view.update()
    return rows


def crossings(tree,faces):
    """Count intersecting triangle pairs without common vertex indices."""
    return sum(1 for i,j in tree.overlap(tree) if i<j and
               not set(faces[i]).intersection(faces[j]))


def protect(source,low,tree,f,room,fixed,spec):
    # Thin open details such as separate nails can collapse onto each
    # other. Test the actual post-cut triangles, including the new rings.
    lf=forms.faces(low)
    contacts=crossings(forms.tree(forms.coords(low),lf),lf)
    if not contacts:return None
    before=crossings(tree,f)
    if contacts<=before:return None
    mesh=low.data
    bpy.data.objects.remove(low,do_unlink=True)
    if not mesh.users:bpy.data.meshes.remove(mesh)
    deps=bpy.context.evaluated_depsgraph_get()
    cost=max(len(f),len(source.evaluated_get(deps).data.loop_triangles))
    if cost>room:
        raise ValueError('Cage increased self-intersections and source exceeds budget. Split the detail or change the cage target.')
    groups=source.data.shape_keys
    record=dict(object=source.name,original=source.name,retained=True,reason='Increased self-intersections',
                source_contacts=before,rejected_contacts=contacts,region_edges={},triangles=len(f),
                total=fixed+cost,target=fixed+room,keys=len(groups.key_blocks)-1 if groups else 0,poses={})
    rig=forms.cf._rig(source)
    if rig and all(m.type=='ARMATURE' for m in source.modifiers):
        record['poses']=stress(source,rig,dict(spec,production={'correct':False}))
    return record


def run(parts,rig,spec):
    if not bpy.app.background:raise ValueError('Production requires a detached copy')
    opt=spec['production']
    source=next((p for p in parts if p.name==opt.get('object',parts[0].name)),None)
    if source is None:raise ValueError('Include the production source in parts')
    budget=int(tailor.number(opt,'target',120000,500,150000))
    # Count the evaluated clothes, trim and dependent pieces. A shell or
    # subdivision modifier can make an apparently cheap selection too large.
    deps=bpy.context.evaluated_depsgraph_get()
    fixed=sum(len(p.evaluated_get(deps).data.loop_triangles) for p in parts if p!=source)
    room=budget-fixed
    if room<650:raise ValueError('Reduce the other pieces first to leave room for this cage')
    count=int(tailor.number(opt,'quads',min(30000,max(500,len(source.data.loop_triangles)//3)),200,50000))
    layers=int(tailor.number(opt,'rings',2,0,3))
    res=int(tailor.number(opt,'resolution',1024,128,2048))
    from . import anatomy18, motion
    if layers and not any(g.name.startswith(PREFIX) for g in source.vertex_groups):
        sign=1 if spec.get('forward')=='+Y' else -1
        if rig and forms.cf._rig(source)==rig:
            anatomy18.rig_regions(source,rig,motion.mapped(rig,spec),spec.get('bones',{}),sign,{})
        if opt.get('eyes') or opt.get('centers'):
            anatomy18.facial_regions(source,dict(opt,forward=spec.get('forward','-Y')),sign,{})
        # Reconstructed meshes already have semantic groups before rigging.
        if source.data.attributes.get('part_id'):
            for label in ('eye','mouth','hip','shoulder'):
                if source.vertex_groups.get(label):
                    anatomy18.region(source,label,forms.weights(source,label),{},'reconstruction')
    v=forms.coords(source)
    f=forms.faces(source)
    tree=forms.tree(v,f)
    count=min(count,int(room*.36))
    for trial in range(4):
        result=quadguide.generate(source,count,PREFIX,opt.get('method','collapse'))
        low=bpy.data.objects[result['object']]
        low.hide_set(False)
        result['region_edges']=rings(low,np.linspace(.32,.68,layers) if layers!=1 else [.5])
        tris=len(low.data.loop_triangles)
        if tris<=room:break
        count=int(count*room/tris*.9)
        bpy.data.objects.remove(low,do_unlink=True)
        if count<200:raise ValueError('Not enough budget for this cage')
    else:raise ValueError('Reduce the requested quad count')
    retained=protect(source,low,tree,f,room,fixed,spec)
    if retained:return retained
    if forms.cf._rig(source) and not forms.cf._rig(low):raise ValueError('No deform weights survived projection')
    if forms.cf._rig(low):
        world=low.matrix_world.copy()
        low.parent=forms.cf._rig(low)
        low.matrix_world=world
        bpy.context.view_layer.update()
    low.hide_render=False
    low.display_type='TEXTURED'
    low.name='PD | Production '+source.name
    low.data.name=low.name
    result.update(object=low.name,original=source.name,quad_target=result.pop('target'))
    result['atlas']=bake(source,low,tree,v,f,res)
    result['polygons']=len(low.data.polygons)
    result['final_quads']=sum(len(p.vertices)==4 for p in low.data.polygons)
    result['keys']=transfer(source,low,tree,v,f)
    result['poses']=stress(low,forms.cf._rig(low),spec)
    result['triangles']=len(low.data.loop_triangles)
    result['total']=fixed+result['triangles']
    result['target']=budget
    if result['total']>budget:raise ValueError('Final mesh exceeds the selected budget')
    source.hide_render=True
    source.hide_set(True)
    parts[parts.index(source)]=low
    return result


def export(root,parts,rig,report):
    """Export selected rest meshes, skin and morphs with an index-count check."""
    if not bpy.app.background:raise ValueError('Export requires the isolated worker')
    import delivery
    bpy.ops.object.select_all(action='DESELECT')
    if rig:
        rig.hide_set(False)
        rig.hide_viewport=False
        rig.select_set(True)
    for part in parts:
        part.hide_set(False)
        part.select_set(True)
    bpy.context.view_layer.objects.active=parts[0]
    path=root/'production.glb'
    status=bpy.ops.export_scene.gltf(filepath=str(path),export_format='GLB',use_selection=True,
              export_animations=False,export_skins=True,export_morph=True,export_apply=False,
              export_yup=True,export_tangents=True,
              export_def_bones=bool(rig and any(b.name.startswith('PD IK ') for b in rig.data.bones)))
    if 'FINISHED' not in status:raise ValueError('GLB export did not finish')
    report['glb_meshes']=delivery.measure(path)
    total=sum(report['glb_meshes'].values())
    if not total or total>report['target']:raise ValueError('GLB triangle budget exceeded')
    report['glb_triangles']=total
    return str(path)
