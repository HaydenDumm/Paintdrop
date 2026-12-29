"""Extrude tapered offshoots from real hair faces with shared root vertices."""
import math
import bpy
import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from . import clothing as cf
from .tailor import number


def intersections(bm, obstacles):
    bm.faces.index_update()
    bm.faces.ensure_lookup_table()
    tree = BVHTree.FromBMesh(bm,epsilon=1.e-7)
    new = {f.index for f in bm.faces if f.tag}
    for a,b in tree.overlap(tree):
        if a>=b or (a not in new and b not in new):
            continue
        if not set(bm.faces[a].verts).intersection(bm.faces[b].verts):
            return True
    return any(any(a in new for a,b in tree.overlap(ob)) for ob in obstacles)


def extrude(bm, root, spec, scale):
    steps = int(number(spec,'segments',6,3,16))
    length = number(spec,'length_mm',35,1,400)/scale
    lift = number(spec,'lift_mm',8,.5,100)/scale
    flare = number(spec,'curl_mm',3,-100,100)/scale
    depth = number(spec,"depth_ratio",.26,.08,1.)
    end = number(spec,'taper',.09,.025,.65)
    normal = root.normal.copy()
    direction = Vector(spec.get('direction',(0,0,-1)))
    if len(direction)!=3 or not all(math.isfinite(v) for v in direction):
        raise ValueError('Use a local XYZ direction')
    along = direction-normal*normal.dot(direction)
    if along.length < 1.e-5:
        along = normal.orthogonal()
    along.normalize()
    across = normal.cross(along).normalized()
    center = root.calc_center_median()
    rim = list(root.verts)
    offsets = [v.co-center for v in rim]
    if root.calc_area()<1.e-12 or normal.length<.8:
        raise ValueError('Choose a nondegenerate root')
    # A lifted first ring clears the original surface, then the lock fans out.
    bevel = max((v.length for v in offsets))*.62
    if bevel>length*.7:
        raise ValueError('Choose a smaller patch or a longer lock')
    layer = bm.loops.layers.uv.active
    if layer:
        uv = [l[layer].uv.copy() for l in root.loops]
        pivot = sum(uv,Vector((0,0)))/len(uv)
        # Keep the existing atlas region on the extruded faces.
    material = root.material_index
    sides=[]
    bm.faces.remove(root)
    for i in range(1,steps+1):
        t=i/steps
        sweep=(t-.5/steps)/(1-.5/steps)
        path=center+along*(length*sweep**1.32)+across*(flare*t*t)
        path+=normal*(lift*(1-(1-t)**3)+bevel*math.sin(math.pi*t))
        tangent=(along*(length*1.32*sweep**.32/(1-.5/steps))+across*(2*flare*t)+
                 normal*(lift*3*(1-t)**2+bevel*math.pi*math.cos(math.pi*t))).normalized()
        rot=normal.rotation_difference(tangent)
        size=1-(1-end)*t**1.55
        ring=[]
        for base,rel in zip(rim,offsets):
            flattened=rel-along*rel.dot(along)*((1-depth)*min(t*3,1))
            v=bm.verts.new(path+rot@flattened*size)
            deform=bm.verts.layers.deform.active
            if deform:
                for key,weight in base[deform].items():
                    v[deform][key]=weight
            ring.append(v)
        for j in range(len(rim)):
            f=bm.faces.new((rim[j-1],rim[j],ring[j],ring[j-1]))
            f.smooth=True
            f.material_index=material
            f.tag=True
            if i==max(2,steps//2):sides.append(f)
            if layer:
                # Retrace the root's UV patch, preserving atlas bounds and material.
                for l,k,h in zip(f.loops,[j-1,j,j,j-1],[i-1,i-1,i,i]):
                    l[layer].uv=pivot+(uv[k]-pivot)*(1-.94*h/steps)
        rim=ring
    cap=bm.faces.new(rim)
    cap.material_index=material
    cap.smooth=cap.tag=True
    if layer:
        for l,p in zip(cap.loops,uv):
            l[layer].uv=pivot+(p-pivot)*.06
    branches=int(number(spec,'branches',0,0,2))
    if branches:
        bm.normal_update()
        # Grow the fork from a wall of the parent shaft, sharing all four vertices.
        first=max(range(len(sides)),key=lambda i:sides[i].normal.dot(across))
        for k in range(branches):
            wall=sides[(first+k*(len(sides)//2))%len(sides)]
            branch=dict(spec,branches=0,segments=max(3,steps-2),
                        direction=tuple(along+normal*.23),
                        length_mm=max(1,length*scale*.59),lift_mm=max(2,lift*scale*.64),
                        curl_mm=flare*scale*.4)
            extrude(bm,wall,branch,scale)


def grow(obj,spec,apply):
    if obj.data.shape_keys or any(m.type not in {'ARMATURE','SUBSURF','MIRROR'} for m in obj.modifiers):
        raise ValueError('Use a hair cage with no shape keys or bound topology modifiers')
    if len(obj.data.polygons)>180000 or obj.data.users!=1:
        raise ValueError('Choose a single-user hair cage under 180k faces')
    ids=spec.get('faces')
    if ids is None:
        ids=[f.index for f in obj.data.polygons if f.select]
    if not 1<=len(ids)<=12 or len(set(ids))!=len(ids):
        raise ValueError('Select 1 to 12 separate root faces, then return to Object mode')
    if any(not isinstance(i,int) or i<0 or i>=len(obj.data.polygons) for i in ids):
        raise ValueError('Check hair root face indices')
    if len(spec.get('avoid',[]))>8:
        raise ValueError('Use at most eight collision guides')
    obstacles=[]
    for name in spec.get('avoid',[]):
        from . import forms
        obstacles.append(forms.guide(obj,cf._mesh(name)))
    # Retry only collisions, keeping the selected roots and the length intact.
    # Bound the search so a complex cage cannot block the viewport indefinitely.
    lift=number(spec,'lift_mm',8,.5,100)
    attempts=[lift]
    if spec.get('auto_lift',False):
        attempts.extend(min(100,lift+d) for d in (2,5,9))
    for attempt,height in enumerate(dict.fromkeys(attempts)):
        plan=dict(spec,lift_mm=height)
        result=try_grow(obj,plan,apply,ids,obstacles)
        if result:
            return dict(result,lift_mm=height,attempts=attempt+1)
    raise ValueError('Lock crosses geometry. Increase lift, reduce length or change direction')


def try_grow(obj,spec,apply,ids,obstacles):
    bm=bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.faces.ensure_lookup_table()
        roots=[bm.faces[i] for i in ids]
        if any(len(f.verts) not in (3,4) for f in roots):
            raise ValueError('Choose a triangle or quad per lock')
        if len({v for f in roots for v in f.verts})!=sum(len(f.verts) for f in roots):
            raise ValueError('Leave space between hair roots')
        for f in roots:
            extrude(bm,f,spec,1000*cf._scale(obj))
        bm.normal_update()
        if any(f.tag and f.calc_area()<1.e-13 for f in bm.faces) or intersections(bm,obstacles):
            return None
        result=dict(roots=len(ids), branches=len(ids)*int(spec.get("branches",0)), added=len(bm.verts)-len(obj.data.vertices),crossings=0)
        if apply:
            # Keep the same object for rig, material and attachment references.
            original=obj.data
            mesh=original.copy()
            try:
                bm.to_mesh(mesh)
                mesh.update()
                obj.data=mesh
                if not obj.get('_pd_locks_original'):
                    obj['_pd_locks_original']=original
            except Exception:
                obj.data=original
                bpy.data.meshes.remove(mesh)
                raise
            result['mesh']=mesh.name
        return result
    finally:
        bm.free()
