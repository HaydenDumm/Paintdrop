"""Wardrobe 0.2.1. Build new parts inside a disposable Blender process only."""
import math
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.geometry import interpolate_bezier

from . import clothing, forms, pattern20, playback, tailor
from .tailor import number


def _mm():
    return .001 / bpy.context.scene.unit_settings.scale_length


def _unit(q):
    length = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(length < 1e-10):
        raise ValueError('Remove zero-length segments or folded path tangents')
    return q / length


def _world(obj, xyz):
    m = np.array(obj.matrix_world)
    return xyz @ m[:3, :3].T + m[:3, 3]


def _mesh(name, vertices, faces, material=None, uv=None):
    if not len(faces) or not np.isfinite(vertices).all() or len(vertices)>500000:
        raise ValueError('Check the shape and reduce the requested resolution')
    data = bpy.data.meshes.new(name)
    data.from_pydata(np.asarray(vertices).tolist(), [], faces)
    if data.validate():
        raise ValueError('Degenerate topology on '+name)
    data.update()
    data.polygons.foreach_set('use_smooth', np.ones(len(data.polygons), '?'))
    if uv is not None:
        layer = data.uv_layers.new()
        layer.uv.foreach_set('vector', np.asarray(uv, 'f').ravel())
    if material:
        data.materials.append(material)
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _mat(spec, key='material'):
    if spec.get(key):
        return bpy.data.materials[spec[key]]
    return None


def _solid(obj, thickness):
    mod = obj.modifiers.new('PD | Cloth thickness', 'SOLIDIFY')
    mod.offset = 1.
    mod.thickness = thickness
    mod.use_even_offset = True
    mod.use_rim = True


def _path(spec, key='path', local=None):
    """One Blender curve in world space or a caller-supplied polyline."""
    raw = spec.get(key)
    if spec.get('curve'):
        o = bpy.context.scene.objects[spec['curve']]
        if o.type!='CURVE' or len(o.data.splines)!=1 or raw is not None:
            raise ValueError('Choose one curve with a single spline or one point array')
        s = o.data.splines[0]
        if s.type=='BEZIER':
            pts = list(s.bezier_points)
            raw = []
            for a, b in zip(pts, pts[1:]+pts[:int(s.use_cyclic_u)]):
                raw.extend(interpolate_bezier(a.co, a.handle_right, b.handle_left, b.co, 9)[:-1])
            if not s.use_cyclic_u:
                raw.append(pts[-1].co)
        elif s.type=='POLY':
            raw = [p.co.to_3d() for p in s.points]
        else:
            raise ValueError('Use a Bezier or polyline guide')
        m = local.matrix_world.inverted()@o.matrix_world if local else o.matrix_world
        raw = [m@p for p in raw]
    q = np.asarray(raw, float)
    if q.ndim!=2 or q.shape[1]!=3 or not 2<=len(q)<=512 or not np.isfinite(q).all():
        raise ValueError('Supply 2 to 512 XYZ points')
    if np.any(np.linalg.norm(np.diff(q, axis=0),axis=1)<1e-8):
        raise ValueError('Remove repeated guide points')
    return q


def _sample(q, t):
    """Arc-length samples at fractions t, with no duplicated cyclic endpoints."""
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    if arc[-1] <= 1e-9:
        raise ValueError('Path has zero length')
    return np.column_stack([np.interp(t, arc/arc[-1], v) for v in q.T])


def _grid(rings, close_length=False, close_width=False):
    """Weld both wrap seams by index. UVs still use distinct start/end loops."""
    m,n = rings.shape[:2]
    u,v = m-1+int(close_length), n-1+int(close_width)
    i,j = np.indices((u,v)).reshape(2,-1)
    x,y = (i+1)%m, (j+1)%n
    faces = np.stack([i*n+j, x*n+j, x*n+y, i*n+y], axis=1)
    uv = (np.stack((i,j),axis=1)[:,None,:]+np.array([[0,0],[1,0],[1,1],[0,1]]))/(u,v)
    return rings.reshape(-1,3), faces.tolist(), uv.reshape(-1,2)


def _clip(obj, body, spec):
    """Project a closed drawing through the chosen patch. Split, never snap to a vertex."""
    if not any(spec.get(k) is not None for k in ('cut','curve')):
        return
    line = _path(spec, 'cut', body)
    axis = _unit(np.array(spec.get('direction',[0.,1.,0.]),float))
    if axis.shape!=(3,):
        raise ValueError('Provide the local projection direction as XYZ')
    x = _unit(np.cross(axis,np.eye(3)[np.argmin(abs(axis))]))
    proj = np.stack([x,np.cross(axis,x)]).T
    path = line@proj
    if np.linalg.norm(path[-1]-path[0])<1.e-7:
        path=path[:-1]
    if not 3<=len(path)<=128:
        raise ValueError('Use 3 to 128 samples in a closed outline')
    bm=bmesh.new()
    try:
        bm.from_mesh(obj.data)
        # A supporting plane may add cuts away from its segment. Restrict
        # work to faces whose projected bounds intersect the finite segment.
        for a,b in zip(path,np.roll(path,-1,axis=0)):
            t=_unit(b-a)
            normal=Vector(proj@np.array([-t[1],t[0]]))
            pt=Vector(proj@a)
            direction=Vector(proj@t)
            width=np.linalg.norm(b-a)
            d={v:((v.co-pt).dot(normal),(v.co-pt).dot(direction)) for v in bm.verts}
            faces=[]
            for f in bm.faces:
                u,v=zip(*(d[p] for p in f.verts))
                if min(u)<-1.e-7 and max(u)>1.e-7 and min(v)<width+1.e-7 and max(v)>-1.e-7:
                    faces.append(f)
            if faces:
                edges={e for f in faces for e in f.edges}
                bmesh.ops.bisect_plane(bm,geom=faces+list(edges)+list({v for e in edges for v in e.verts}),
                                       plane_co=pt,plane_no=normal,dist=1.e-7)
        centers=np.array([f.calc_center_median() for f in bm.faces])@proj
        inside=np.zeros(len(centers),bool)
        x,y=centers.T
        for (a,b),(c,d) in zip(path,np.roll(path,-1,axis=0)):
            if abs(d-b)>1.e-12:
                inside^=((b>y)!=(d>y)) & (x < (c-a)*(y-b)/(d-b)+a)
        if spec.get('invert_cut'):
            inside=~inside
        if not inside.any():
            raise ValueError('Outline misses the chosen body patch')
        bmesh.ops.delete(bm,geom=[f for f,keep in zip(bm.faces,inside) if not keep],context='FACES')
        # Splitting a shared edge can leave a collinear corner on its uncut
        # neighbour. Choose diagonals explicitly before taking the offset.
        bmesh.ops.triangulate(bm,faces=[f for f in bm.faces if len(f.verts)>4],
                              quad_method='BEAUTY',ngon_method='BEAUTY')
        bm.normal_update()
        bm.to_mesh(obj.data)
        obj.data.update()
    finally:
        bm.free()


def _skin(obj, source, passes=1):
    """Interpolate rest-surface deform weights, Laplacian smooth and normalize the top four."""
    rig=clothing._rig(source)
    if not rig:
        return 0
    deform={b.name for b in rig.data.bones if b.use_deform}
    groups={g.index:g.name for g in source.vertex_groups if g.name in deform}
    if not groups:
        raise ValueError('Body has an Armature modifier but no deform weights')
    v=_world(source,forms.coords(source))
    f=forms.faces(source)
    tree=forms.tree(v,f)
    w=[{g.group:g.weight for g in a.groups if g.group in groups and g.weight>1.e-8}
       for a in source.data.vertices]
    def mix(seq):
        out={}
        for amount,row in seq:
            if amount>0:
                for key,val in row.items():
                    out[key]=out.get(key,0.)+amount*val
        return out
    rows=[]
    for q in _world(obj,forms.coords(obj)):
        p,_,i,_=tree.find_nearest(q)
        a,b,c=f[i]
        u,t,r=v[b]-v[a],v[c]-v[a],np.asarray(p)-v[a]
        xx,yy,xy=u@u,t@t,u@t
        denom=max(1.e-24,xx*yy-xy*xy)
        s=((u@r)*yy-(t@r)*xy)/denom
        h=((t@r)*xx-(u@r)*xy)/denom
        rows.append(mix(((1.-s-h,w[a]),(s,w[b]),(h,w[c]))))
    adjacent=[[] for _ in rows]
    for e in obj.data.edges:
        a,b=e.vertices
        adjacent[a].append(b)
        adjacent[b].append(a)
    for _ in range(passes):
        rows=[mix([(.7,row)]+[(.3/len(adj),rows[j]) for j in adj]) for row,adj in zip(rows,adjacent)]
    for g in list(obj.vertex_groups):
        if g.name in deform:
            obj.vertex_groups.remove(g)
    slots={}
    peak=0
    for i,row in enumerate(rows):
        values=sorted(((val,k) for k,val in row.items() if val>1.e-8),reverse=True)[:4]
        total=sum(v for v,_ in values)
        if not total:
            raise ValueError('Source has unweighted vertices under '+obj.name)
        peak=max(peak,len(values))
        for val,k in values:
            if k not in slots:
                slots[k]=obj.vertex_groups.new(name=groups[k])
            slots[k].add([i],val/total,'REPLACE')
    if not obj.parent and source.parent:
        world=obj.matrix_world.copy()
        obj.parent=source.parent
        obj.matrix_world=world
    if not clothing._rig(obj):
        obj.modifiers.new('PD | Skin','ARMATURE').object=rig
    return peak


def _rims(mesh):
    """Directed loops with the cloth on the left, longest first."""
    bm=bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.verts.index_update()
        links={}
        for e in bm.edges:
            if e.is_boundary:
                loop=e.link_loops[0]
                if loop.vert.index in links:
                    raise ValueError('Cut pinches at a vertex. Separate the outlines')
                links[loop.vert.index]=loop.link_loop_next.vert.index
            elif not e.is_manifold:
                raise ValueError('Nonmanifold seam. Choose a continuous region')
        paths=[]
        while links:
            start=next(iter(links))
            p=start
            ids=[]
            while True:
                if p not in links:
                    raise ValueError('Check the face orientation at the cut')
                ids.append(p)
                p=links.pop(p)
                if p==start:break
            paths.append(ids)
        co=forms.field(mesh.vertices)
        return sorted(paths,key=lambda p:-np.linalg.norm(co[p]-np.roll(co[p],1,axis=0),axis=1).sum())
    finally:
        bm.free()


def _rolled(path,normals,width,high,offset,step,kind):
    """Periodic arc-length rounding and transported, constant-width trim sections."""
    arc=np.r_[0.,np.cumsum(np.linalg.norm(path-np.roll(path,-1,axis=0),axis=1))]
    n=max(16,math.ceil(arc[-1]/step))
    if n>40000 or width*6>=arc[-1]:
        raise ValueError('Reduce trim width or split very long hems')
    length=arc[-1]/n
    # A periodic Gaussian avoids a kink at ring zero. Smooth the normal
    # independently so a tessellation change never puts a step into the hem.
    def fair(q,radius):
        rows=np.stack([np.interp(np.arange(n)*length,arc,np.r_[v,v[0]]) for v in q.T],axis=1)
        gain=np.exp(-.5*(math.tau*np.fft.rfftfreq(n,length)*radius)**2)
        return np.fft.irfft(np.fft.rfft(rows,axis=0)*gain[:,None],n=n,axis=0)
    if kind=='strip':
        shape=np.array([[-.5,0],[-.5,1],[.5,1],[.5,0]])
    else:
        a=np.arange(8)*math.tau/8.
        shape=np.stack([-.5*np.cos(a), .5+.5*np.sin(a)],axis=1)
    # A sharp concave notch can turn the inside lip back on itself.
    # Increase the corner radius until all rows advance together.
    for smoothing in (.84,1.08,1.45,1.85,2.4):
        c=fair(path,width*smoothing)
        t=_unit(np.roll(c,-1,axis=0)-np.roll(c,1,axis=0))
        side=_unit(np.cross(fair(normals,width*smoothing),t))
        up=_unit(np.cross(t,side))
        rings=(c[:,None,:]+width*side[:,None,:]*shape[None,:,0,None]
               +up[:,None,:]*(offset+high*shape[None,:,1,None]))
        delta=np.roll(c,-1,axis=0)-c
        travel=((np.roll(rings,-1,axis=0)-rings)*delta[:,None,:]).sum(axis=2)
        if np.all(travel>.09*(delta**2).sum(axis=1)[:,None]):
            break
    else:
        raise ValueError('Trim folds on itself. Widen the turn or reduce trim_mm')
    # Guarantee the step on the outer as well as the inside edge.
    d=np.linalg.norm(np.roll(rings,-1,axis=0)-rings,axis=2).max(axis=1)
    steps=np.maximum(1,np.ceil(d/step).astype(int))
    if int(steps.sum())*len(shape)>350000:
        raise ValueError('Hem exceeds the kit mesh budget')
    i=np.repeat(np.arange(n),steps)
    a=(np.arange(len(i))-np.repeat(steps.cumsum()-steps,steps))/steps[i]
    rings=rings[i]+(rings[(i+1)%n]-rings[i])*a[:,None,None]
    max_step=np.linalg.norm(rings-np.roll(rings,-1,axis=0),axis=2).max()
    return rings,float(max_step)


def _edge(obj,spec,unit,thick):
    loops=_rims(obj.data)
    if not loops:
        raise ValueError('No open edge to trim')
    kind=spec.get('hem','rolled')
    if kind not in ('strip','rolled','welt'):
        raise ValueError('Choose strip, rolled or welt')
    width=number(spec,'trim_mm',3 if kind=='welt' else 5,.4,40)*unit
    high=number(spec,'height_mm',width/unit*(1. if kind=='welt' else .35),.1,40)*unit
    step=number(spec,'step_mm',.49,.15,.5)*unit
    co=forms.coords(obj)
    normals=forms.field(obj.data.vertices,'normal')
    which=spec.get('rim',0)
    if which!='all' and (not isinstance(which,int) or not 0<=which<len(loops)):
        raise ValueError('Choose a zero-based rim index or all')
    points,faces,uv=[],[],[]
    count=0
    peak=0.
    for i,p in enumerate(loops):
        if which not in (i,'all'):continue
        rings,measured=_rolled(co[p],normals[p],width,high,thick*.85,step,kind)
        grid,f,tex=_grid(rings,True,True)
        faces.extend((np.array(f)+len(points)).tolist())
        points.extend(grid)
        uv.extend(tex)
        count+=1
        peak=max(peak,measured/unit)
    trim=_mesh(spec['name']+' Trim',points,faces,_mat(spec,'trim_material') or obj.active_material,uv)
    trim.parent=obj.parent
    trim.matrix_world=obj.matrix_world.copy()
    tri=forms.faces(trim)
    tree=forms.tree(np.asarray(points),tri)
    # Reject any non-adjacent intersection, including where two closed
    # loops run too close to each other at a narrow lapel or notch.
    for i,j in tree.overlap(tree):
        if i<j and not set(tri[i]).intersection(tri[j]):
            raise ValueError('Trim overlaps at a tight bend. Reduce trim_mm or open the notch')
    return trim,dict(loops=count,width_mm=width/unit,max_step_mm=round(peak,5),hem=kind)


def _garment(spec):
    body=clothing._mesh(spec['body'])
    unit=1./(1000*clothing._scale(body))
    ease=number(spec,'ease_mm',3.,.1,50.)*unit
    thick=number(spec,'thickness_mm',1.,.1,12.)*unit
    outlined=spec.get('curve') or spec.get('cut') is not None
    if outlined and not any(k in spec for k in ('group','faces','pattern','reference_mask')):
        ids=set(range(len(body.data.polygons)))
    else:
        ids=pattern20.cut(body,spec,{})
    if not ids or min(ids)<0 or max(ids)>=len(body.data.polygons):
        raise ValueError('Choose a body group, face IDs, cut or clothing pattern')
    obj=tailor.extract(body,ids,0.,spec['name'])
    _clip(obj,body,spec)
    if _mat(spec):
        obj.data.materials.append(_mat(spec))
    # Implicit rest surface sampled at each candidate offset vertex. Correct
    # offset near curved faces, and reject a gap too narrow for the requested fit.
    xyz=forms.coords(obj)
    f=forms.faces(obj)
    tree=forms.guide(obj,body)
    q=xyz+forms.field(obj.data.vertices,'normal')*ease
    for _ in range(4):
        err=0.
        for i,p in enumerate(q):
            h,n,_,d=tree.find_nearest(p)
            v=Vector(p)-h
            signed=d if v.dot(n)>=0 else -d
            err=max(err,abs(signed-ease))
            if abs(signed-ease)>.003*unit:
                step=v.normalized() if signed>1.e-8 else n
                q[i]+=np.array(step)*(ease-signed)
        if err<=.01*unit:break
    if err>max(.05*unit,.05*ease):
        raise ValueError('Insufficient room for the requested ease. Reduce ease_mm')
    delta=forms.safe(xyz,f,q-xyz)
    if np.linalg.norm((q-xyz)-delta,axis=1).max()>.05*unit:
        raise ValueError('Requested offset folds the panel. Reduce ease_mm')
    obj.data.vertices.foreach_set('co',np.asarray(xyz+delta,'f').ravel())
    obj.data.update()
    parts=[obj]
    if spec.get('trim',True):
        edge,details=_edge(obj,spec,unit,thick)
        parts.append(edge)
    else:
        details={}
    passes=int(number(spec,'smooth_weights',1,0,5))
    influences=max(_skin(o,body,passes) for o in parts)
    _solid(obj,thick)
    return parts,dict(ease_mm=ease/unit,thickness_mm=thick/unit,offset_error_mm=round(err/unit,5),
                      influences=influences,trim=details)



def _validate(parts,spec):
    """Fail closed on intersecting neighbours or stretching in a requested pose."""
    from contextlib import nullcontext
    from .rig_review import pose_set
    from . import contact21
    mesh=[o for o in parts if o.type=='MESH']
    guards=[clothing._mesh(n) for n in dict.fromkeys(spec.get('neighbours',[]))]
    if len(guards)>16:
        raise ValueError('Use at most 16 named neighbours')
    tolerance=number(spec,'tolerance_mm',0.,0.,10.)
    rig=bpy.context.scene.objects[spec['rig']] if spec.get('rig') else None
    if not rig and spec.get('body'):
        rig=clothing._rig(clothing._mesh(spec['body']))
    if not rig:
        rig=next((p for p in parts if p.type=='ARMATURE'),None)
    poses=[('rest',{})]
    if spec.get('poses'):
        if not rig or rig.type!='ARMATURE':
            raise ValueError('Pose test needs a rig')
        if isinstance(spec['poses'],dict):
            poses+=playback.decode(rig,spec['poses'])
        else:
            for label,commands,missing in pose_set(rig,spec):
                if missing:
                    raise ValueError('Missing bones for '+label+': '+str(missing))
                poses.append((label,{b.name:r for b,r in commands}))
    rows=[]
    lengths={}
    with playback.preview(rig) if rig else nullcontext() as pose:
        for label,rotations in poses:
            if pose:pose(rotations)
            bpy.context.view_layer.update()
            graph=bpy.context.evaluated_depsgraph_get()
            trees={}
            for p in guards:
                g=p.evaluated_get(graph)
                edge_ids=forms.field(g.data.loops,'edge_index',1,'i').ravel()
                closed=bool(np.all(np.bincount(edge_ids,minlength=len(g.data.edges))==2))
                trees[p.name]=(contact21.surface(g),closed)
            peak=1.
            checks=[]
            for obj in mesh:
                o=obj.evaluated_get(graph)
                q=_world(o,forms.field(o.data.vertices))
                if not len(q) or not np.isfinite(q).all():
                    raise ValueError('Empty or invalid surface '+obj.name)
                e=forms.field(o.data.edges,'vertices',2,'i')
                length=np.linalg.norm(q[e[:,0]]-q[e[:,1]],axis=1)
                original=lengths.setdefault(obj.name,length)
                if len(original)!=len(length):
                    raise ValueError('Unstable topology on '+obj.name)
                scale=float(np.max(length/np.maximum(original,1.e-9)))
                if scale>number(spec,'max_stretch',1.65,1.,4.):
                    raise ValueError(f'{obj.name}: {scale:.2f}x edge stretch in {label}')
                peak=max(peak,scale)
                if not guards:continue
                item=contact21.surface(o)
                for name,(guard,closed) in trees.items():
                    hits=item[0].overlap(guard[0])
                    detail=contact21.details(item,guard,hits)
                    depth=detail['depth_mm']
                    if closed:
                        # A link can be entirely inside a solid with no crossing triangles.
                        for p in q:
                            h,n,_,d=guard[0].find_nearest(p)
                            if d>.001*_mm() and (Vector(p)-h).dot(n)<-.1*d:
                                depth=max(depth,d/_mm())
                    if depth>tolerance or (hits and not depth):
                        raise ValueError(f'{obj.name} against {name} in {label}: {len(hits)} intersections, '
                                         f'sampled depth {depth:.3f} mm. Adjust the path or ease')
                    detail['depth_mm']=round(depth,4)
                    checks.append(dict(pair=[obj.name,name],crossings=len(hits),**detail))
            rows.append(dict(pose=label,checks=checks,max_stretch=round(peak,4)))
    return rows


def run(action,design,folder):
    """Write an isolated asset library. Never invoke in a live Blender process."""
    if not bpy.app.background:
        raise ValueError('Use the Wardrobe background worker')
    if action not in ('garment_kit','accessory_kit'):
        raise ValueError('Choose garment_kit or accessory_kit')
    spec=dict(design)
    name=spec.get('name','')
    if not isinstance(name,str) or not name.strip() or len(name.encode())>52:
        raise ValueError('Provide a short output name of at most 52 bytes')
    inputs={spec.get(k) for k in ('body','rig','curve','belt')} | set(spec.get('neighbours',[]))
    suffixes=['']
    if action=='garment_kit' and spec.get('trim',True):suffixes.append(' Trim')
    if action=='accessory_kit':
        kind=spec.get('kind')
        if kind in ('scarf','cowl') and spec.get('tail',True):suffixes.append(' Tail')
        if kind=='chain' or ' Tail' in suffixes:suffixes.append(' Rig')
    outputs=[name+s for s in suffixes]
    if inputs.intersection(outputs):
        raise ValueError('Keep inputs and outputs separate')
    # Free explicit output names only in the isolated scene copy.
    for key in outputs:
        old=bpy.data.objects.get(key)
        if old:
            if old.library:
                raise ValueError('Choose a new local output name')
            old.name='PD | Previous '+key
    if action=='garment_kit':
        parts,report=_garment(spec)
    else:
        from .accessory21 import build
        parts,report=build(spec)
    names=[o.name for o in parts]
    if sorted(names)!=sorted(outputs):
        raise ValueError('Unexpected output names. Check the asset names')
    report['poses']=_validate(parts,spec)
    path=Path(folder)/'parts.blend'
    if path.exists():
        raise ValueError('Choose a fresh job folder')
    bpy.data.libraries.write(str(path),set(parts),path_remap='ABSOLUTE',compress=True)
    return dict(file=str(path),names=names,**report)
