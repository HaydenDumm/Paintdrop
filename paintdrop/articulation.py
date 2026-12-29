"""Local support rings and pose-responsive elbow/knee volumes on a Studio copy."""
import bpy
import bmesh
import numpy as np
from . import forms,motion,playback,clearance
from .tailor import number
from .portrait import bounded


def joints(rig,spec):
    bones=motion.mapped(rig,spec)
    for name in spec.get('joints',['farmL','farmR','shinL','shinR']):
        if name[:-1] not in ('farm','shin','uarm','thigh') or name not in bones:
            raise ValueError('Map elbow, knee, shoulder or hip landmarks')
        b=bones[name]
        parent=bones.get({'farm':'uarm','shin':'thigh'}.get(name[:-1],'')+name[-1])
        vector=np.array((b.tail_local-b.head_local).normalized())
        if parent:vector+=np.array((parent.tail_local-parent.head_local).normalized())
        yield name,b,np.array(b.head_local),vector/max(np.linalg.norm(vector),.001)


def cut(obj,rig,spec):
    """Bisect only the limb cross section. Reject partial cuts and loose ends."""
    if not rig:raise ValueError('Support loops require a rigged mesh')
    if obj.data.users>1 or any(m.type not in ('ARMATURE','CORRECTIVE_SMOOTH','SMOOTH','SUBSURF') for m in obj.modifiers):
        raise ValueError('Use an independent unbound cage for support loops')
    width=number(spec,'distance',.065,.02,.2)
    old=obj.data
    mat=np.array(rig.matrix_world.inverted()@obj.matrix_world)
    changes={}
    seams={}
    for name,b,c,d in joints(rig,spec):
        cuts=[]
        for off in [-width,width]:
            bm=bmesh.new()
            try:
                bm.from_mesh(obj.data)
                bm.verts.index_update()
                count=len(bm.verts)
                v=forms.coords(obj)@mat[:3,:3].T+mat[:3,3]
                pos=c+d*off*b.length
                # Locate connected rings in the mixed rest shape. BMesh is cut
                # in basis space so all relative keys and UVs interpolate together.
                region=np.linalg.norm(v-pos,axis=1)<b.length*(.47 if name.startswith('farm') else .28)
                faces={f for f in bm.faces if all(region[j.index] for j in f.verts)}
                if not faces:continue
                # Keep the nearest connected limb only, even near the rib cage.
                near=min(faces,key=lambda t:np.linalg.norm(v[[j.index for j in t.verts]].mean(0)-pos))
                region={near}
                queue=[near]
                while queue:
                    for e in queue.pop().edges:
                        for neighbor in e.link_faces:
                            if neighbor in faces and neighbor not in region:
                                region.add(neighbor)
                                queue.append(neighbor)
                plane=(v-pos)@d
                queue=list(region)
                while queue:
                    for e in queue.pop().edges:
                        a,z=e.verts
                        if plane[a.index]*plane[z.index]>0:continue
                        for neighbor in e.link_faces:
                            if neighbor not in region and all(np.linalg.norm(v[p.index]-pos)<b.length*.71 for p in neighbor.verts):
                                region.add(neighbor)
                                queue.append(neighbor)
                faces=region
                edges={e for f in faces for e in f.edges}
                points={v for e in edges for v in e.verts}
                normal=mat[:3,:3].T@d
                center=np.linalg.solve(mat[:3,:3],pos-mat[:3,3])
                result=bmesh.ops.bisect_plane(bm,geom=list(points|edges|faces),plane_co=center,
                                              plane_no=normal,dist=1.e-7,clear_inner=False,clear_outer=False)
                if len(bm.verts)==count:continue
                cut_edges={e for e in result['geom_cut'] if isinstance(e,bmesh.types.BMEdge)}
                loops=[]
                split=[]
                while cut_edges:
                    first=cut_edges.pop()
                    ring={first}
                    stack=[first]
                    while stack:
                        for j in stack.pop().verts:
                            for neighbor in j.link_edges:
                                if neighbor in cut_edges:
                                    cut_edges.remove(neighbor)
                                    ring.add(neighbor)
                                    stack.append(neighbor)
                    vertices={v for e in ring for v in e.verts}
                    ends=[v for v in vertices if sum(e in ring for e in v.link_edges)!=2]
                    if len(vertices)>=5 and len(ends)==2 and all(v.is_boundary for v in ends):
                        split.append(len(vertices))
                        continue
                    if len(vertices)<5 or ends:
                        loops=[]
                        split=[]
                        break
                    loops.append(len(vertices))
                if not loops and not split:continue
                if split:seams.setdefault(name,[]).extend(split)
                bm.normal_update()
                mesh=obj.data.copy()
                bm.to_mesh(mesh)
                mesh.update()
                if mesh.shape_keys and any(len(k.data)!=len(mesh.vertices) for k in mesh.shape_keys.key_blocks):
                    raise ValueError('Key interpolation failed')
                obj.data=mesh
                cuts.extend(loops)
            finally:bm.free()
        changes[name]=cuts
    bpy.context.view_layer.update()
    if old.shape_keys:
        if not obj.data.shape_keys or list(old.shape_keys.key_blocks.keys())!=list(obj.data.shape_keys.key_blocks.keys()):
            raise ValueError('Key set changed unexpectedly')
        for k in old.shape_keys.key_blocks:
            p=forms.field(obj.data.shape_keys.key_blocks[k.name].data)
            if not np.isfinite(p).all() or np.max(abs(p[:len(k.data)]-forms.field(k.data)))>1.e-5:
                raise ValueError('The mesh edit changed existing shape keys')
    return dict(rings=changes,seam_spans=seams,vertices=[len(old.vertices),len(obj.data.vertices)])


def volume(obj,rig,spec):
    """Reconstruct a bounded portion of volume lost to linear skinning at flexion."""
    if not rig:raise ValueError('Volume response requires a rig')
    arm=next(m for m in obj.modifiers if m.type=='ARMATURE' and m.object==rig)
    if arm.use_deform_preserve_volume:return dict(existing=True)
    v=forms.coords(obj)
    f=forms.faces(obj)
    coords,_=motion.local(obj,rig)
    unit=1000*forms.cf._scale(obj)
    amount=number(spec,'volume_mm',2.,.05,6.)/unit
    support=forms.bounds(obj,v,dict(action='studio',design=spec))
    keys={}
    with playback.preview(rig) as pose:
        for name,b,c,d in joints(rig,spec):
            if name[:-1] not in ('farm','shin'):continue
            # Probe LBS versus quaternion skinning on a bent joint and
            # map the measured loss back through the local skinning Jacobian.
            angle=85 if name.startswith('farm') else -80
            if spec.get('forward','+Y')=='-Y':angle=-angle
            from mathutils import Matrix
            r=b.matrix_local.to_3x3().normalized()
            pose({b.name:(r.transposed()@Matrix.Rotation(np.deg2rad(angle),3,'X')@r).to_4x4()})
            a=clearance.sample(obj)
            try:
                arm.use_deform_preserve_volume=True
                diff=clearance.sample(obj)-a
            finally:arm.use_deform_preserve_volume=False
            if len(diff)!=len(coords):raise ValueError('Volume response requires stable topology')
            w=forms.ramp(.53,.16,np.linalg.norm(coords-c,axis=1)/b.length)*support
            disp=clearance.unpose(obj,diff*w[:,None])
            disp*=np.minimum(.6,amount/np.maximum(1.e-9,np.linalg.norm(disp,axis=1,keepdims=True)))
            disp=bounded(v,f,disp)
            if np.max(abs(disp))>1.e-6:keys[b.name]=(disp,angle)
        pose({})
        if keys:
            from .portrait import apply_keys
            apply_keys(obj,{'PD | Bend '+k:d for k,(d,angle) in keys.items()},False)
            for k,(d,angle) in keys.items():
                motion.drive(obj.data.shape_keys.key_blocks['PD | Bend '+k],rig,k,angle,(1,0,0))
    return {k:round(float(np.linalg.norm(d,axis=1).max()*unit),3) for k,(d,angle) in keys.items()}


def hands(parts,rig,spec):
    """Polish existing weighted fingers. Seat nail patches on their distal surfaces."""
    from .tailor import material
    obj=parts[0]
    v=forms.coords(obj)
    f=forms.faces(obj)
    coords,inverse=motion.local(obj,rig)
    support=forms.bounds(obj,v,dict(action='studio',design=spec))
    unit=forms.cf._scale(rig)*1000
    cap=number(spec,'hands_mm',.85,.05,2.)/unit
    delta=np.zeros_like(coords)
    aliases=spec.get('bones',{})
    digits=[]
    for side in 'LR':
        palm=rig.data.bones[aliases.get('hand'+side,'hand'+side)]
        axes=[]
        for i in range(5):
            names=[f'f{side}{i}_{j}' for j in range(3)]
            chain=[rig.data.bones[aliases.get(k,k)] for k in names]
            axes.append(chain)
        wrist=np.array(palm.head_local)
        span=np.array(axes[1][0].head_local-axes[-1][0].head_local)
        direction=np.array(axes[2][-1].tail_local)-wrist
        dorsal=np.cross(direction,span)
        dorsal/=max(np.linalg.norm(dorsal),1.e-8)
        if dorsal@(np.array(axes[0][0].head_local)-wrist)>0:dorsal=-dorsal
        if 'dorsal'+side in spec:
            dorsal=np.array(spec['dorsal'+side],float)
            dorsal/=max(np.linalg.norm(dorsal),1.e-8)
        # A shallow arch on the back and a hollow at the center of the palm.
        w=forms.weights(obj,palm.name)
        dist=np.linalg.norm(coords-(wrist+np.array(palm.tail_local))*.5,axis=1)
        delta+=dorsal*(w*cap*.64*forms.ramp(palm.length,.1*palm.length,dist))[:,None]
        for i,chain in enumerate(axes):
            w=sum(forms.weights(obj,k.name) for k in chain)
            base,tip=np.array(chain[0].head_local),np.array(chain[-1].tail_local)
            length=np.linalg.norm(tip-base)
            if length<.001 or np.sum(w>.4)<12:continue
            axis=(tip-base)/length
            u=(coords-base)@axis/length
            depth=np.empty((len(coords),3))
            joints=np.zeros(len(v))
            for j,b in enumerate(chain):
                t=np.array((b.tail_local-b.head_local).normalized())
                center=np.array(b.head_local)
                k=(coords-center)@t
                if j==0:depth[:]=coords-center-k[:,None]*t
                else:depth[k>=0]=(coords-center-k[:,None]*t)[k>=0]
                joints+=np.exp(-((k/(.068*length))**2))
            rad=np.linalg.norm(depth,axis=1)
            main=(w>.55)&(u>.13)&(u<.84)
            if np.sum(main)<4:continue
            radius=np.median(rad[main])
            if radius<.01*length:continue
            # Preserve the fingertip cap. Round flats, taper the shaft and swell the knuckles.
            aim=radius*(1.06-.19*u+.12*joints)
            amount=(aim-rad)*.36*w*forms.ramp(.99,.82,u)*forms.ramp(-.16,.13,u)
            delta+=depth*(amount/np.maximum(.00001,rad))[:,None]
            digits.append((chain[-1],w,radius,dorsal))
    if not digits:raise ValueError('Map 3 segments on each weighted finger')
    delta*=np.minimum(1,cap/np.maximum(1.e-10,np.linalg.norm(delta,axis=1,keepdims=True)))
    delta*=support[:,None]
    d=bounded(v,f,delta@inverse.T)
    key=forms.key(obj,d,'Palm and knuckle')
    coords,_=motion.local(obj,rig)
    verts=[]
    faces=[]
    groups={}
    for b,weight,r,n in digits if spec.get('nails',True) else []:
        close=f[(weight[f].mean(1)>.42)&(support[f].mean(1)>.4)]
        if not len(close):continue
        tree=forms.tree(coords,close)
        axis=np.array((b.tail_local-b.head_local).normalized())
        across=np.cross(n,axis)
        across/=max(np.linalg.norm(across),1.e-9)
        outer=np.cross(axis,across)
        plate=[]
        for j,t in enumerate((.41,.58,.76,.87)):
            for s in (-1.,-.5,0.,.5,1.):
                pos=np.array(b.head_local)+axis*b.length*(t-.045*s*s)+across*r*s*(.43 if j in (0,3) else .56)
                p,normal,_,_=tree.ray_cast(pos+outer*r*2.6,-outer,r*3.1)
                if p is None or np.dot(normal,outer)<.08:break
                plate.append(np.array(p)+outer*(.22+.13*(1-s*s))/unit)
        if len(plate)!=20:continue
        first=len(verts)
        groups[b.name]=list(range(first,first+20))
        verts.extend(plate)
        for j in range(3):
            for i in range(4):
                k=first+j*5+i
                faces.append((k,k+5,k+6,k+1))
    if faces:
        m=bpy.data.meshes.new('PD | Nails')
        m.from_pydata(verts,[],faces)
        m.update()
        nails=bpy.data.objects.new('PD | Nails',m)
        bpy.context.scene.collection.objects.link(nails)
        nails.parent=rig
        for p in m.polygons:p.use_smooth=True
        for name,ids in groups.items():nails.vertex_groups.new(name=name).add(ids,1.,'REPLACE')
        nails.modifiers.new('PD | Fingertips','ARMATURE').object=rig
        mat=material('PD | Nail satin',spec.get('nail_color',(.77,.49,.42)))
        mat.node_tree.nodes.get('Principled BSDF').inputs['Roughness'].default_value=.37
        m.materials.append(mat)
        parts.append(nails)
    return dict(key=key,digits=len(digits),nails=len(groups),placed=list(groups))


def relax(obj,rig,spec):
    """Reduce extreme stretch using the evaluated skin, including existing keys."""
    from mathutils import Matrix
    from .portrait import apply_keys
    import math
    bones=motion.mapped(rig,spec)
    local,_=motion.local(obj,rig)
    cap=number(spec,'relax_mm',2.2,.05,6)/(1000*forms.cf._scale(obj))
    edges=forms.field(obj.data.edges,'vertices',2,'i')
    report={}
    outer=[bpy.context.scene.objects[b] for a,b in spec.get('checks',[]) if a==obj.name]
    with playback.preview(rig) as pose:
        pose({})
        rest=clearance.sample(obj)
        for kind in ('uarm','thigh'):
            commands={}
            plan={}
            for side in 'LR':
                bone,length,sign,x,y,z,envelope=motion.region(obj,bones,local,kind,side)
                r=bone.matrix_local.to_3x3().normalized()
                axis='Y' if kind=='uarm' else 'X'
                angle=-sign*83 if kind=='uarm' else 49*(1 if spec['forward']=='+Y' else -1)
                commands[bone.name]=(r.transposed()@Matrix.Rotation(math.radians(angle),3,axis)@r).to_4x4()
                plan[bone.name]=(angle,axis,forms.ramp(0,.23,envelope))
            pose(commands)
            q=clearance.sample(obj)
            env=np.maximum(*[w for a,t,w in plan.values()])
            a,b=edges[env[edges].max(1)>.001].T
            size=np.linalg.norm(rest[a]-rest[b],axis=1)
            use=size>1.e-6
            if not use.any():continue
            a,b,size=a[use],b[use],size[use]
            # Keep the lengths of small topology features under control without
            # flattening the macro contour. No scene-wide smoothing modifier.
            def score(v):
                stretch=np.abs(np.log(np.maximum(np.linalg.norm(v[a]-v[b],axis=1)/size,.00001)))
                return int((stretch>.4).sum()),float(np.mean(np.maximum(stretch-.18,0)**2))
            before=score(q)
            if before[0]<2:continue
            ids=np.concatenate([a,b])
            weight=np.clip(np.median(size)/size,.45,5.)
            den=np.maximum(1.,np.bincount(ids,np.tile(weight,2),minlength=len(q)))[:,None]
            start=q.copy()
            for _ in range(36):
                d=q[a]-q[b]
                norm=np.maximum(1.e-8,np.linalg.norm(d,axis=1))
                rest_edge=np.clip(norm,size*.90,size*1.12)
                change=d*((norm-rest_edge)*weight/norm)[:,None]
                grad=np.stack([np.bincount(ids,np.r_[-k,k],minlength=len(q)) for k in change.T],1)/den
                delta=.988*(q-start)+.88*grad*env[:,None]
                q=start+delta*np.minimum(1,cap/np.maximum(1.e-10,np.linalg.norm(delta,axis=1,keepdims=True)))
            disp=clearance.unpose(obj,q-start)
            # Retain tangential motion. Limit protrusions at close-fitting garments.
            normal=forms.anatomy._field(rest,forms.faces(obj))[0]
            length=np.linalg.norm(disp,axis=1,keepdims=True)
            disp-=normal*np.maximum(0,(disp*normal).sum(1,keepdims=True)+length*.34)
            disp*=np.minimum(1,cap/np.maximum(1.e-10,np.linalg.norm(disp,axis=1,keepdims=True)))
            # Protect a narrow band of skin at possible collision sites.
            # Suppress changes near contact in a family of poses including overshoot.
            if outer:
                protected=np.zeros(len(disp))
                faces=forms.faces(obj)
                for factor in (.78,1.,1.16):
                    test={k:r.to_quaternion() for k,r in commands.items()}
                    for rot in test.values():rot.angle*=factor
                    pose({k:r.to_matrix().to_4x4() for k,r in test.items()})
                    points=clearance.sample(obj)
                    for cloth in outer:
                        mat=np.array(obj.matrix_world.inverted()@cloth.matrix_world)
                        coords=clearance.sample(cloth)@mat[:3,:3].T+mat[:3,3]
                        target=forms.tree(coords,forms.faces(cloth))
                        for i in np.flatnonzero((env>.001)&(protected==0)):
                            current=points[i]
                            if target.find_nearest(current,cap*.70)[0] is not None:protected[i]=1.
                disp*=np.where(protected,.0,forms.ramp(.56,.01,forms.smooth(protected,faces,2)))[:,None]
                pose(commands)
            keys=[]
            for name,(angle,axis,w) in plan.items():
                change=bounded(forms.coords(obj),forms.faces(obj),disp*w[:,None])
                if np.max(abs(change))<1.e-7:continue
                label='PD | Elastic '+name
                apply_keys(obj,{label:change},False)
                key=obj.data.shape_keys.key_blocks[label]
                motion.drive(key,rig,name,angle,(0,1,0) if axis=='Y' else (1,0,0))
                keys.append(key)
            pose(commands)
            after=score(clearance.sample(obj))
            if after[0]>=before[0] or after[1]>=before[1]:
                playback.undo(obj,keys)
                after=before
            report[kind]=dict(severe=[before[0],after[0]],loss=[before[1],after[1]])
            pose({})
    return report
