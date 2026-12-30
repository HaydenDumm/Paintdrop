"""Cut rig-aware garment panels, build relief at seams and drive folds by strain."""
import math
import numpy as np
import bpy
import bmesh
from . import forms,clothing as cf
from .tailor import number,mask

# mass, bending, stretch, compression, shear, roughness, sheen, ripple width mm, amplitude
PRESETS={'cotton':(.18,.55,15.,12.,8.,.72,.22,45.,1.35),
         'denim':(.32,3.4,30.,25.,18.,.76,.13,62.,1.8),
         'leather':(.39,6.5,38.,31.,23.,.47,.08,77.,1.6),
         'silk':(.08,.09,10.,7.,4.,.34,.55,32.,.85),
         'armor':(.80,20.,100.,100.,80.,.31,0.,100.,0.)}


def preset(spec):
    name=spec.get('fabric','cotton')
    if name not in PRESETS:raise ValueError('Choose cotton, leather, denim, silk or armor')
    return PRESETS[name]


def pattern(body,spec):
    from . import motion
    rig,bones=motion.rig_data(body,spec)
    style=spec['pattern']
    if style not in ('tee','vest','long'):
        raise ValueError('Choose vest, tee or long')
    v,_=motion.local(body,rig)
    shoulders=np.array([bones['uarm'+s].head_local[:] for s in 'LR'])
    center=shoulders.mean(0)
    half=abs(shoulders[0,0]-center[0])
    pelvis=np.array(bones['hips'].head_local)
    height=center[2]-pelvis[2]
    if half<1.e-4 or height<=0:raise ValueError('Check shoulder and hip mapping')
    x,y,z=(v-center).T
    arms=np.zeros(len(v))
    sleeve=np.zeros(len(v),bool)
    length={'vest':-.08,'tee':.54,'long':1.87}[style]
    # Read Blender's sparse deform table once for both arms. Six separate
    # per-group scans dominated the cost of previewing a new shirt.
    arm_groups={body.vertex_groups[b.name].index:i for i,s in enumerate('LR')
                for b in (bones['uarm'+s],bones['farm'+s],bones.get('hand'+s))
                if b and b.name in body.vertex_groups}
    arm_weights=np.zeros((2,len(v)))
    for vert in body.data.vertices:
        for g in vert.groups:
            i=arm_groups.get(g.group)
            if i is not None:
                arm_weights[i,vert.index]+=g.weight
    for i,s in enumerate('LR'):
        b=bones['uarm'+s]
        elbow=bones['farm'+s]
        a,p,q=map(np.array,(b.head_local,elbow.head_local,elbow.tail_local))
        def project(a,b):
            u=b-a
            return (v-a)@u/max(1.e-9,u@u)
        t=project(a,p)
        d=project(p,q)
        travel=np.where(t<1,t,1+d)
        weight=arm_weights[i]
        arm=(weight>.44)|((x*np.sign(a[0]-center[0])>half*1.03)&(z>-.99*height))
        arms[arm]=1
        sleeve|=arm&(travel<length)&(travel>-.42)
    front=1 if shoulders[0,0]<shoulders[1,0] else -1
    neckline=.14*height-.19*height*np.exp(-(x/(half*.49))**2)*forms.ramp(-.34,.31,y*front/half)
    waist=pelvis[2]+number(spec,'waist',.13,-.18,.5)*height
    core=(arms==0)&(v[:,2]>waist)&(abs(x)<1.32*half)
    use=(core|sleeve)&(z<neckline)
    if style=='vest' and spec.get('support'):
        # Leave the inner sleeves free. Keep a wide strap over the shoulder.
        opening=number(spec,'armhole',.74,.55,1.2)
        use&=~((abs(x)>half*opening) & (np.abs(y)<height*.165) & (z>-.33*height) & (z<-.045*height))
    # Keep the largest connected component and eliminate isolated teeth.
    bm=bmesh.new()
    try:
        bm.from_mesh(body.data)
        bm.verts.index_update()
        bm.faces.index_update()
        pool={f for f in bm.faces if all(use[p.index] for p in f.verts)}
        groups=[]
        while pool:
            group={pool.pop()}
            queue=list(group)
            while queue:
                f=queue.pop()
                for e in f.edges:
                    for near in e.link_faces:
                        if near in pool:
                            pool.remove(near)
                            group.add(near)
                            queue.append(near)
            groups.append(group)
        if not groups:raise ValueError('No panel found. Try a painted selection')
        panel=max(groups,key=len)
        for _ in range(2):
            panel-={f for f in panel if sum(any(g in panel and g!=f for g in e.link_faces) for e in f.edges)<2}
        if len(panel)<8:raise ValueError('Pattern too small. Check the armature or select a panel')
        return {f.index for f in panel}
    finally:bm.free()


def seams(obj,band,dist,thick,spec):
    """Mark the front/back dividing edges and give the fold a raised lip."""
    mesh=obj.data
    bm=bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.verts.index_update()
        bm.normal_update()
        seam=np.zeros(len(bm.verts))
        count=0
        for e in bm.edges:
            if len(e.link_faces)!=2:continue
            a,b=e.link_faces
            if e.seam or (a.normal.y*b.normal.y<=0 and abs(a.normal.y-b.normal.y)>.03
                          and abs(e.verts[0].co.z-e.verts[1].co.z)>.2*e.calc_length()):
                e.seam=True
                count+=1
                for p in e.verts:seam[p.index]=1.
        bm.to_mesh(mesh)
    finally:bm.free()
    mesh.update()
    # Thickness is controlled on the outward shell, after both shrinkwraps,
    # so sculpting, cloth and hem pins cannot flatten the raised seam.
    seam=forms.smooth(seam,forms.faces(obj),1)
    fold=np.maximum(.54*seam,np.where(dist==1,band**.5,.4*band))
    mask(obj,'PD seam',seam)
    group=mask(obj,'PD fold',fold)
    return group,count


def strain(obj,rig,spec,record):
    from . import playback, motion
    from .portrait import bounded
    if cf._rig(obj)!=rig or not rig:raise ValueError('Wrinkle pass needs rigged fabric')
    if any(m.type not in ('ARMATURE','CORRECTIVE_SMOOTH','SMOOTH') for m in obj.modifiers):
        raise ValueError('Freeze the simulated garment before pose folds')
    v=forms.coords(obj)
    f=forms.faces(obj)
    edge=forms.field(obj.data.edges,'vertices',2,'i')
    a,b=edge.T
    scale=1000*cf._scale(obj)
    wavelength,amplitude=preset(spec)[-2:]
    amplitude=number(spec,'height_mm',amplitude,0,4)
    bones=motion.mapped(rig,spec)
    local,_=motion.local(obj,rig)
    normal=forms.anatomy._field(v,f)[0]
    influence=forms.bounds(obj,v,dict(action='studio',design=spec))
    poses=playback.decode(rig,record,spec.get('forward','+Y'),spec.get('bones')) if record else playback.sweep(rig,spec)
    choices={}
    def lengths():
        graph=bpy.context.evaluated_depsgraph_get()
        u=forms.field(obj.evaluated_get(graph).data.vertices)
        if len(u)!=len(v):raise ValueError('Use stable fabric topology')
        return np.linalg.norm(u[a]-u[b],axis=1)
    with playback.preview(rig) as pose:
        pose({})
        base=lengths()
        for label,rotations in poses:
            pose(rotations)
            strain=np.clip((lengths()-base)/np.maximum(base,.0001),-.55,.55)
            strain[base<.0001]=0
            density=np.maximum(1,np.bincount(edge.ravel(),minlength=len(v)))
            def spread(k):
                return forms.smooth(np.bincount(edge.ravel(),np.repeat(k,2),minlength=len(v))/density,f,2)
            compression=spread(np.maximum(-strain,0))
            tension=spread(np.maximum(strain,0))
            for side in 'LR':
                for tag in ('uarm','farm','thigh','shin'):
                    bone=bones.get(tag+side)
                    if not bone or bone.name not in rotations:continue
                    rot=rotations[bone.name].to_quaternion().normalized()
                    radius=min(.12,.73*(1.-rot.w**2))
                    if radius<.004:continue
                    offset=local-np.array(bone.head_local)
                    axis=np.array((bone.tail_local-bone.head_local).normalized())
                    region=forms.ramp(.85,.12,np.linalg.norm(offset,axis=1)/max(bone.length,.001))
                    weight=region*np.clip(compression*5.-tension*.7,0,1)*influence
                    score=float(weight@weight)
                    if score<=max(.01,choices.get(bone.name,[0])[0]):continue
                    phase=(offset@axis+.27*offset[:,1])*1000*cf._scale(rig)*math.tau/wavelength
                    relief=(.6+.4*np.cos(phase))*weight*amplitude/scale
                    delta=bounded(v,f,normal*relief[:,None])
                    choices[bone.name]=(score,rot,radius,delta,label)
        pose({})
        ordered=sorted(choices,key=lambda k:-choices[k][0])[:int(number(spec,'max_folds',4,1,8))]
        # Enforce the slider budget even when multiple folds reach full weight.
        if ordered:
            total=sum(np.linalg.norm(choices[k][3],axis=1) for k in ordered)
            factor=np.minimum(1,amplitude/scale/np.maximum(1.e-12,total))
            playback.drive_changes(obj,rig,[(k,choices[k][1],choices[k][2],choices[k][3]*factor[:,None])
                                            for k in ordered],'Strain')
        return {k:choices[k][4] for k in ordered}


def finish_cut(obj,body,spec):
    """Fair the rim of a generated panel and add a continuous cuff strip."""
    unit=1000*cf._scale(body)
    width=number(spec,'trim_mm',5.5,1.,14.)/unit
    mesh=obj.data
    bm=bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.verts.index_update()
        bm.normal_update()
        borders=[e for e in bm.edges if e.is_boundary]
        rims={v for e in borders for v in e.verts}
        if not rims or any(sum(e.is_boundary for e in p.link_edges)!=2 for p in rims):
            raise ValueError('Cut is pinched. Paint or select a continuous panel')
        # Order boundary vertices around each opening. Fit the waist to a
        # horizontal plane and the two cuffs to their anatomical axes.
        paths=[]
        todo=set(rims)
        while todo:
            loop=[todo.pop()]
            while True:
                q=next((e.other_vert(loop[-1]) for e in loop[-1].link_edges
                        if e.is_boundary and e.other_vert(loop[-1]) in todo),None)
                if q is None:break
                loop.append(q)
                todo.remove(q)
            paths.append(loop)
        v=forms.coords(obj)
        f=forms.faces(obj)
        fair=v.copy()
        rig=cf._rig(body)
        from . import motion
        bones=motion.mapped(rig,spec) if rig else {}
        mapped='uarmL' in bones and 'hips' in bones and spec.get('pattern') in ('vest','tee','long','trousers','shorts')
        if mapped:
            transform=np.array(obj.matrix_world.inverted()@rig.matrix_world)
            shoulder=transform[:3,:3]@np.array(bones['uarmL'].head_local)+transform[:3,3]
            hip=transform[:3,:3]@np.array(bones['hips'].head_local)+transform[:3,3]
        bone_hint={}
        for loop in paths:
            idx=[p.index for p in loop]
            line=v[idx].copy()
            center=line.mean(0)
            # Restrain shrinkage as irregular triangle teeth are filtered.
            for k in range(14):
                for w in (.5,-.34):
                    line+=w*(.5*(np.roll(line,1,axis=0)+np.roll(line,-1,axis=0))-line)
            axis=None
            if not mapped:
                pass
            elif spec['pattern'] in ('trousers','shorts'):
                # Distinguish the belt line from each lower cuff.
                axis=np.array([0.,0.,1. if center[2]>v[:,2].max()-.12*np.ptp(v[:,2]) else -1.])
            elif abs(center[0]-hip[0])<abs(shoulder[0]-hip[0])*.65:
                if center[2]<.5*(hip[2]+shoulder[2]):axis=np.array([0,0,-1.])
            elif spec['pattern'] in ('tee','long'):
                side='L' if (center[0]-hip[0])*(shoulder[0]-hip[0])>0 else 'R'
                b=bones[('farm' if spec['pattern']=='long' else 'uarm')+side]
                axis=transform[:3,:3]@np.array(b.tail_local-b.head_local)
                axis/=np.linalg.norm(axis)
            if axis is not None:
                line-=np.outer((line-center)@axis,axis)
                for p in loop:bone_hint[p]=axis
            fair[idx]=line
        indices=np.array([p.index for p in rims])
        edges=forms.field(mesh.edges,'vertices',2,'i')
        a,b=edges.T
        den=np.maximum(1,np.bincount(edges.ravel(),minlength=len(v)))
        delta=fair-v
        for _ in range(14):
            delta=np.column_stack([(np.bincount(a,s[b],minlength=len(v))+
                                     np.bincount(b,s[a],minlength=len(v)))/den for s in delta.T])*.87
            delta[indices]=fair[indices]-v[indices]
        moved=v+forms.safe(v,f,delta)
        for p in bm.verts:p.co=moved[p.index]
        bm.normal_update()
        # The outer strip shares the last panel ring and the source's skin weights.
        # Its width follows the tangent of curved neck and shoulder openings.
        directions={}
        for loop in paths:
            for i,p in enumerate(loop):
                a=loop[i-1]
                b=loop[(i+1)%len(loop)]
                tangent=(b.co-a.co).normalized()
                offset=tangent.cross(p.normal).normalized()
                inside=sum((e.other_vert(p).co-p.co for e in p.link_edges if not e.is_boundary),p.co*0.)
                if inside.length<1.e-8:
                    inside=sum((face.calc_center_median()-p.co for face in p.link_faces),p.co*0.)
                if offset.dot(inside)>0:offset=-offset
                directions[p]=np.array(offset)
            for _ in range(3):
                d=np.array([directions[p] for p in loop])
                d=(np.roll(d,1,axis=0)+2*d+np.roll(d,-1,axis=0))*.25
                for p,t in zip(loop,d):directions[p]=t
        outer={}
        from mathutils import Vector
        for p in rims:
            vec=bone_hint.get(p,directions[p])
            q=bm.verts.new(p.co+Vector(vec).normalized()*width,p)
            weights=bm.verts.layers.deform.active
            if weights:
                for j,k in p[weights].items():q[weights][j]=k
            outer[p]=q
        layer=bm.loops.layers.uv.active
        for edge in borders:
            start=edge.link_loops[0]
            a=start.vert
            b=start.link_loop_next.vert
            rim=bm.faces.new([b,a,outer[a],outer[b]])
            rim.smooth=True
            rim.material_index=1
            if layer:
                u=start[layer].uv.copy()
                t=start.link_loop_next[layer].uv.copy()
                d=Vector((t.y-u.y,u.x-t.x)).normalized()*.001
                for l,val in zip(rim.loops,(t,u,u+d,t+d)):l[layer].uv=val
        bm.normal_update()
        bm.to_mesh(mesh)
        mesh.update()
        return len(borders)
    finally:bm.free()
