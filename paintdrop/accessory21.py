"""Geometric accessory builders. Only called by the 0.2.1 wardrobe worker."""
import math

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import clothing, forms
from .kit21 import _grid, _mat, _mesh, _mm, _path, _sample, _skin, _solid, _unit, _world, number


def _frames(q, up):
    """Parallel-transport a frame. A Frenet frame would flip on a straight strap."""
    t=_unit(np.gradient(q,axis=0))
    v=np.asarray(up,float)
    if abs(_unit(v)@t[0])>.995:
        v=np.eye(3)[np.argmin(abs(t[0]))]
    b=[_unit(v-(t[0]@v)*t[0])]
    for a,c in zip(t,t[1:]):
        if a@c<-.95:
            raise ValueError('Guide doubles back. Use a rounded guide')
        d=a+c
        b.append(b[-1]-2.*(d@b[-1])/(d@d)*d)
    return t,np.cross(b,t),np.array(b)


def _rig(obj,joints,weights,name):
    """Author connected bones on a new rig in the worker, without editing the actor."""
    if not bpy.app.background or bpy.context.mode!='OBJECT':
        raise ValueError('Generate the rig in an isolated Object Mode worker')
    arm=bpy.data.armatures.new(name+' Rig')
    rig=bpy.data.objects.new(name+' Rig',arm)
    bpy.context.scene.collection.objects.link(rig)
    objects=bpy.context.view_layer.objects
    prior=objects.active
    objects.active=rig
    rig.select_set(True)
    try:
        bpy.ops.object.mode_set(mode='EDIT')
        prev=None
        for i,(a,b) in enumerate(zip(joints,joints[1:])):
            if np.linalg.norm(b-a)<1.e-6:
                raise ValueError('Chain has zero-length links')
            bone=arm.edit_bones.new(f'PD.Link.{i+1:03}')
            bone.head, bone.tail=a,b
            if prev:
                bone.parent=prev
                bone.use_connect=True
            prev=bone
    finally:
        if rig.mode=='EDIT':bpy.ops.object.mode_set(mode='OBJECT')
        rig.select_set(False)
        objects.active=prior
    for i,bone in enumerate(arm.bones):
        g=obj.vertex_groups.new(name=bone.name)
        amount=np.maximum(0.,1-abs(weights-i))
        for value in np.unique(amount):
            if value>0.:g.add(np.flatnonzero(amount==value).tolist(),float(value),'REPLACE')
    obj.parent=rig
    obj.modifiers.new('PD | Accessory chain','ARMATURE').object=rig
    return rig


def _attach(rig, spec, root):
    """Keep the chain base on its attachment while letting local bones animate."""
    body=clothing._mesh(spec['body']) if spec.get('body') else None
    parent=bpy.context.scene.objects[spec['rig']] if spec.get('rig') else clothing._rig(body) if body else None
    if parent is None:
        if spec.get('attach_bone'):
            raise ValueError('attach_bone requires a body rig or explicit rig')
        if body:
            rig.parent=body
            rig.matrix_parent_inverse=body.matrix_world.inverted()
        return None
    if parent.type!='ARMATURE':raise ValueError('Specify an armature')
    bone=spec.get('attach_bone')
    if not bone and body:
        points=_world(body,forms.coords(body))
        v=body.data.vertices[int(np.linalg.norm(points-root,axis=1).argmin())]
        lookup={g.index:g.name for g in body.vertex_groups if g.name in parent.data.bones}
        bone=max(((g.weight,lookup[g.group]) for g in v.groups if g.group in lookup),default=(0.,None))[1]
    if not bone:
        raise ValueError('Choose an attach_bone for the chain')
    b=parent.data.bones[bone]
    rig.parent=parent
    rig.parent_type='BONE'
    rig.parent_bone=bone
    transform=parent.matrix_world@b.matrix_local
    if not b.use_relative_parent:
        transform=transform@Matrix.Translation((0.,b.length,0.))
    else:
        transform=parent.matrix_world
    rig.matrix_parent_inverse=transform.inverted()
    return bone


def _chain(s):
    path=_path(s)
    n=int(number(s,'links',12,2,128))
    interval=int(number(s,'links_per_bone',1,1,n))
    pitch=np.linalg.norm(np.diff(path,axis=0),axis=1).sum()/n
    wire=number(s,'wire_mm',pitch/_mm()*.075,.25,12)*_mm()
    if wire>.112*pitch:
        raise ValueError('Wire is too thick for the requested link pitch')
    centers=_sample(path,(np.arange(n)+.5)/n)
    t,x,y=_frames(centers,s.get('up',[0,1,0]))
    verts,faces,uv,weights=[],[],[],[]
    def link(q,normal,k,closed):
        if closed:
            along=np.roll(q,-1,axis=0)-np.roll(q,1,axis=0)
        else:
            along=np.gradient(q,axis=0)
        radial=_unit(np.cross(along,normal))
        a=(np.arange(8)*math.tau/8.)[None,:,None]
        tube=q[:,None,:]+wire*(np.cos(a)*radial[:,None,:]+np.sin(a)*normal)
        points,polys,tex=_grid(tube,closed,True)
        if not closed:
            for row,sign in ((0,1),(len(q)-1,-1)):
                polys.append([8*row+i for i in range(8)][::sign])
                tex=np.vstack([tex,.5+.5*np.stack([np.cos(a),np.sin(a)],axis=-1).reshape(-1,2)[::sign]])
        faces.extend([[r+len(verts) for r in f] for f in polys])
        verts.extend(points)
        uv.extend(tex)
        weights.extend([k//interval]*len(points))
    a=(np.arange(28)*math.tau/28.)[:,None]
    for i,(p,c) in enumerate(zip(centers,t)):
        side=x[i] if i%2 else y[i]
        q=p+pitch*(.651*np.cos(a)*c+.345*np.sin(a)*side)
        link(q,np.cross(c,side),i,True)
    if s.get('hook'):
        c=t[-1]
        side=x[-1] if n%2 else y[-1]
        # Thread the eye through the final link in its perpendicular plane.
        # The stem leaves the eye tangentially and bends back into an open J.
        eye=np.linspace(.44,-1.5*math.pi,25)[:,None]
        curl=np.linspace(0.,1.08*math.pi,20)[:,None]
        hook=np.vstack([(.93+.49*np.cos(eye))*c+.49*np.sin(eye)*side,
                        np.linspace(1.06,2.07,9)[:,None]*c+.49*side,
                        (2.2+.76*np.sin(curl))*c+(-.27+.76*np.cos(curl))*side])
        q=centers[-1]+pitch*hook
        link(q,np.cross(c,side),n-1,False)
    obj=_mesh(s['name'],verts,faces,_mat(s),uv)
    joints=_sample(path,np.r_[np.arange(0,n,interval)/n,1.])
    rig=_rig(obj,joints,np.array(weights),s['name'])
    attached=_attach(rig,s,path[0])
    return [obj,rig],dict(links=n,bones=len(joints)-1,wire_mm=wire/_mm(),hook=bool(s.get('hook')),attach_bone=attached)


def _scarf(s):
    body=clothing._mesh(s['body']) if s.get('body') else None
    mm=_mm()
    if 'center' in s:
        center=np.asarray(s['center'],float)
    elif body:
        p=_world(body,forms.coords(body))
        center=np.median(p,axis=0)
        center[2]=p[:,2].min()+.845*np.ptp(p[:,2])
    else:
        raise ValueError('Set a neck center in world coordinates or give a body')
    if center.shape!=(3,) or not np.isfinite(center).all():
        raise ValueError('Supply an XYZ neck center')
    rx=number(s,'radius_mm',97,20,600)*mm
    ry=number(s,'depth_mm',rx/mm*.87,20,600)*mm
    cowl=s['kind']=='cowl'
    height=number(s,'height_mm',151 if cowl else 82,15,450)*mm
    angle=math.radians(number(s,'clip_degrees',-36,-360,360))
    a=np.arange(96)[:,None]*math.tau/96.
    b=np.linspace(-.5,.5,25)[None,:]
    relief=1.-.83*np.exp(-6.*(1.-np.cos(a)))
    wave=np.cos(math.tau*(3*b+.23*np.sin(a*2)+.13*np.cos(a)))
    r=height*relief*(.04*relief*wave+(.5-b)**2*(.42 if cowl else .17))
    q=center+np.stack([(rx+r)*np.sin(a+angle),-(ry+r)*np.cos(a+angle),
                       height*relief*(b-.31*np.cos(a+angle))],axis=-1)
    points,faces,tex=_grid(q,True,False)
    # The clasp is integrated in the scarf so it receives the same skinning.
    outward=np.array([math.sin(angle),-math.cos(angle),0])
    side=np.array([math.cos(angle),math.sin(angle),0])
    phi=(np.arange(28)*math.tau/28.)[:,None,None]
    eta=(np.arange(8)*math.tau/8.)[None,:,None]
    radius=height*.167
    centerline=np.cos(phi)*side+np.sin(phi)*[0.,0.,1.]
    ring=q[0,12]+(radius+radius*.18*np.cos(eta))*centerline+radius*(.47+.18*np.sin(eta))*outward
    clasp,polys,uv=_grid(ring,True,True)
    first=len(faces)
    faces.extend((np.asarray(polys)+len(points)).tolist())
    shawl=_mesh(s['name'],np.vstack([points,clasp]),faces,_mat(s),np.vstack([tex,uv]))
    if _mat(s,'trim_material'):
        shawl.data.materials.append(_mat(s,'trim_material'))
        for poly in list(shawl.data.polygons)[first:]:
            poly.material_index=len(shawl.data.materials)-1
    if body:_skin(shawl,body)
    thickness=number(s,'thickness_mm',1.6,.1,8.)*mm
    _solid(shawl,thickness)
    clip=q[0,12]
    info=dict(clip=clip.tolist())
    if not s.get('tail',True):
        return [shawl],info
    width=number(s,'width_mm',89,12,400)*mm
    if 'path' in s or 'curve' in s:
        path=_path(s)
        if np.linalg.norm(path[0]-clip)>10*mm:
            path=np.vstack([clip,path])
        else:path[0]=clip
    else:
        length=number(s,'length_mm',350,45,1500)*mm
        path=clip+np.array([0.,.22,.41,.5])[:,None]*outward*length
        path[:,2]-=np.array([0.,.24,.64,1.])*length
    f=np.linspace(0.,1.,43)
    spine=_sample(path,f)
    _,side,normal=_frames(spine,outward)
    t=np.linspace(-.5,.5,17)[None,:,None]
    q=(spine[:,None,:]+width*(.16+.84*np.sin(np.minimum(f,.4)*math.pi/.8))[:,None,None]*
       (side[:,None,:]*t+normal[:,None,:]*(np.sin(4.*math.pi*t+f[:,None,None]*2.)*.052)))
    points,faces,tex=_grid(q)
    tail=_mesh(s['name']+' Tail',points,faces,_mat(s),tex)
    n=int(number(s,'bones',5,1,24))
    joints=_sample(path,np.linspace(0.,1.,n+1))
    rig=_rig(tail,joints,np.repeat(np.clip(f*n-.5,0,n-1),q.shape[1]),s['name'])
    _solid(tail,thickness)
    attached=_attach(rig,s,clip)
    return [shawl,tail,rig],dict(info,bones=n,attach_bone=attached)


def _torn(s):
    belt=clothing._mesh(s['belt'])
    mm=_mm()
    p=_world(belt,forms.coords(belt))
    radius=number(s,'roll_mm',8.,1,60)*mm
    if 'path' in s or 'curve' in s:
        path=_path(s)
    else:
        center=np.median(p,axis=0)
        width=number(s,'width_mm',125,15,600)*mm
        x=np.linspace(-.5,.5,17)*width+center[0]
        if x[0]<p[:,0].min() or x[-1]>p[:,0].max():
            raise ValueError('Provide a narrower drape or the fold line along the belt')
        tree=forms.tree(p,forms.faces(belt))
        path=[]
        for a in x:
            ids=np.argsort(abs(p[:,0]-a))[:max(6,len(p)//24)]
            y=p[ids,1].min()+radius*.5
            z=p[ids,2].max()+2.*mm
            # Trace the front wall only. A wrapped belt can have another
            # pair of surfaces at the far side of the waist.
            hit=tree.ray_cast((a,p[:,1].min()-mm,center[2]),(0,1,0))[0]
            if hit is not None:
                y=hit.y+radius*.5
                back=tree.ray_cast(hit+Vector((0,mm*.01,0)),(0,1,0))[0]
                if back is not None and back.y-hit.y<60*mm:
                    y=(hit.y+back.y)*.5
                    radius=max(radius,(back.y-hit.y)*.5+2.*mm)
            path.append([a,y,z])
        path=np.array(path)
        for _ in range(3):
            path[1:-1]=.25*(path[:-2]+2*path[1:-1]+path[2:])
    length=number(s,'length_mm',215,30,1000)*mm
    axis=_sample(path,np.linspace(0.,1.,45))
    front=-_unit(np.cross([0.,0.,1.],np.gradient(axis,axis=0)))
    u=np.linspace(0.,1.,len(axis))
    rng=np.random.default_rng(int(number(s,'seed',21,0.,100000.)))
    rip=np.interp(u,np.linspace(0.,1.,17),rng.random(17))**2*.29
    a=np.linspace(0.,math.pi,13)
    fold=axis[:,None,:]+(radius*np.sin(a))[None,:,None]*[0.,0.,1.]
    fold-=front[:,None,:]*(radius*np.cos(a))[None,:,None]
    t=np.linspace(0.,1.,25)[1:]
    out=radius+length*t[None,:]*(.14+.057*np.sin(u[:,None]*math.tau*4.+2*t[None,:]))
    z=length*t[None,:]*(1.-rip[:,None])
    cloth=axis[:,None,:]+front[:,None,:]*out[:,:,None]-z[:,:,None]*[0.,0.,1.]
    inside=fold[:,0:1]-[0.,0.,min(.2*length,3.*radius)]
    q=np.concatenate([inside,fold,cloth],axis=1)[::-1]
    points,faces,tex=_grid(q)
    obj=_mesh(s['name'],points,faces,_mat(s),tex)
    if s.get('body'):_skin(obj,clothing._mesh(s['body']))
    _solid(obj,number(s,'thickness_mm',1.,.1,8.)*mm)
    return [obj],dict(belt=belt.name,length_mm=length/mm)


def _flat(source,s):
    """Cut the rear seam of a cylindrical belt and refine only the bending direction."""
    if source.data.shape_keys:
        raise ValueError('Use a belt without shape keys')
    data=source.data.copy()
    data.name=s['name']
    v=forms.coords(source)*np.array(source.matrix_world.to_scale())
    mid=(v.max(0)+v.min(0))*.5
    bm=bmesh.new()
    try:
        bm.from_mesh(data)
        bm.verts.index_update()
        for p in bm.verts:p.co=v[p.index]-mid
        if s.get('wrapped',False):
            angle=math.radians(number(s,'seam_degrees',180.,-360.,360.))
            tangent=Vector((math.cos(angle),math.sin(angle),0.))
            radial=Vector((tangent.y,-tangent.x,0.))
            seam=bmesh.ops.bisect_plane(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),
                         plane_co=(0.,0.,0.),plane_no=tangent,dist=1.e-7)['geom_cut']
            cuts=[e for e in seam if isinstance(e,bmesh.types.BMEdge) and e.verts[0].co.dot(radial)>0]
            if not cuts:raise ValueError('Rear seam misses the belt. Adjust seam_degrees')
            bmesh.ops.split_edges(bm,edges=cuts)
            radius=float(np.median(np.linalg.norm((v-mid)[:,:2],axis=1)))
            for p in bm.verts:
                a,b=p.co.dot(tangent),p.co.dot(radial)
                if abs(a)<1.e-6 and b>0:
                    a=1.e-9 if sum(q.co.dot(tangent) for e in p.link_edges for q in e.verts)>0 else -1.e-9
                p.co=(radius*(math.atan2(a,b)%math.tau),radius-math.hypot(a,b),p.co.z)
        step=number(s,'segment_mm',10.,1.,60.)*_mm()
        for _ in range(10):
            edges=[e for e in bm.edges if abs(e.verts[1].co.x-e.verts[0].co.x)>step]
            if not edges:break
            if len(edges)+len(bm.verts)>250000:raise ValueError('Increase segment_mm')
            bmesh.ops.subdivide_edges(bm,edges=edges,cuts=1,use_grid_fill=True)
        bm.to_mesh(data)
        data.update()
    finally:
        bm.free()
    return data


def _strap(s):
    source=clothing._mesh(s['belt'])
    path=_path(s)
    data=_flat(source,s)
    v=forms.field(data.vertices)
    if np.ptp(v[:,0])<1.e-7:raise ValueError('Align the belt length with local X')
    t=(v[:,0]-v[:,0].min())/np.ptp(v[:,0])
    off=v[:,1]
    knots=np.linspace(0.,1.,257)
    line=_sample(path,knots)
    # Blend direction changes over the strap width while fixing both ends.
    for _ in range(12):
        line[1:-1]=.25*(line[:-2]+2*line[1:-1]+line[2:])
    _,norm,up=_frames(line,s.get('up',[0,0,1]))
    def at(q):return np.stack([np.interp(t,knots,col) for col in q.T],axis=1)
    q=at(line)+at(norm)*off[:,None]+at(up)*v[:,2,None]
    edge=forms.field(data.edges,'vertices',2,'i')
    a,b=edge.T
    ratio=np.linalg.norm(q[a]-q[b],axis=1)/np.maximum(np.linalg.norm(v[a]-v[b],axis=1),1.e-9)
    if ratio.max()>number(s,'max_bend_stretch',2.,1.,5.):
        raise ValueError('Strap would stretch. Match the guide length or open the belt at the seam')
    obj=bpy.data.objects.new(s['name'],data)
    bpy.context.scene.collection.objects.link(obj)
    data.vertices.foreach_set('co',np.asarray(q,'f').ravel())
    data.update()
    for g in source.vertex_groups:obj.vertex_groups.new(name=g.name)
    for i,slot in enumerate(source.material_slots):
        obj.material_slots[i].material=slot.material
    if s.get('body'):_skin(obj,clothing._mesh(s['body']))
    elif clothing._rig(source):_skin(obj,source)
    return [obj],dict(belt=source.name,bend_stretch=float(ratio.max()))


def build(spec):
    factory={'chain':_chain,'scarf':_scarf,'cowl':_scarf,'torn':_torn,'strap':_strap}
    if spec.get('kind') not in factory:
        raise ValueError('Choose chain, scarf, cowl, torn or strap')
    return factory[spec['kind']](spec)
