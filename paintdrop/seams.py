"""Diagnose open seams and add a reversible, tightly scoped weld."""
import numpy as np
import bpy
from mathutils.kdtree import KDTree
from mathutils.bvhtree import BVHTree


def analyze(v,f):
    raw = f[:,[0,1,1,2,2,0]].reshape(-1,2)
    edges,first,count = np.unique(np.sort(raw,axis=1),axis=0,return_index=True,return_counts=True)
    bound = raw[first[count==1]]
    lengths = np.linalg.norm(v[edges[:,0]]-v[edges[:,1]],axis=1)
    a,b,c = v[f].transpose(1,0,2)
    area = np.linalg.norm(np.cross(b-a,c-a),axis=1)
    longest = np.maximum.reduce([np.sum((a-b)**2,1),np.sum((b-c)**2,1),np.sum((c-a)**2,1)])
    return bound, float(np.median(lengths)), dict(boundary=len(bound),nonmanifold=int((count>2).sum()),
        slivers=int((area<.02*longest).sum()),degenerate=int((area<=1e-14).sum()))


def pairs(v,bound,center,radius,distance,mask):
    ids = np.unique(bound)
    if not len(ids):
        return set()
    tree = KDTree(len(ids))
    for i in ids:
        tree.insert(v[i],int(i))
    tree.balance()
    # Exclude ambiguous junctions, masked vertices and pairs already on one edge.
    existing = set(map(tuple,bound))
    partner = {}
    for i in ids:
        if mask[i]>0 or np.linalg.norm(v[i]-center)>radius:
            continue
        near = tree.find_range(v[i],distance)
        if len(near)==2:
            other = next((j for _,j,_ in near if j!=i),None)
            if other is not None and (i,other) not in existing and (other,i) not in existing:
                partner[i] = other
    accepted = set()
    for i,j in bound:
        u,t = partner.get(i),partner.get(j)
        if (t,u) in existing and partner.get(u)==i and partner.get(t)==j:
            accepted.update((int(i),int(j),int(u),int(t)))
    return accepted


def run(obj,data):
    from .live import geometry
    geo = geometry(obj.data)
    v,f,mask = geo['v'],geo['f'],geo['mask']
    if len(f)>350000:
        raise ValueError('Isolate a part under 350k triangles for seam checks')
    bound,scale,report = analyze(v,f)
    distance = float(data.get('distance',scale*.015))
    if not 0<distance<=scale*.1:
        raise ValueError('Weld distance must be positive and at most 10% of the median edge length')
    center = data.get('center',[0,0,0])
    radius = float(data.get('radius',np.inf))
    if len(center)!=3 or not np.isfinite(center).all() or not radius>0:
        raise ValueError('Choose a local XYZ brush center and radius')
    ids = pairs(v,bound,center,radius,distance,mask)
    report.update(weld_candidates=len(ids),distance=distance)
    if data['action']=='audit':
        # Only test disjoint faces. Bound the cost of this optional diagnostic.
        if len(f)<=75000 and report['degenerate']==0:
            b = BVHTree.FromPolygons(v.tolist(),f.tolist(),all_triangles=True)
            report['crossings'] = sum(1 for i,j in b.overlap(b) if i<j and not set(f[i]).intersection(f[j]))
        return report
    if 'center' not in data or not np.isfinite(radius):
        raise ValueError('Repair requires explicit local center and radius')
    if obj.mode!='OBJECT' or obj.data.users!=1 or obj.library or obj.data.library or obj.data.shape_keys:
        raise ValueError('Repair requires a local single-user mesh in Object mode without shape keys')
    if not ids:
        return dict(report,state='unchanged')
    previous = obj.vertex_groups.active_index
    group = obj.vertex_groups.new(name='Paintdrop seam')
    mod = None
    try:
        group.add(sorted(ids),1.,'REPLACE')
        mod = obj.modifiers.new('Paintdrop seam weld','WELD')
        mod.vertex_group = group.name
        mod.merge_threshold = distance
        if obj.modifiers[0]!=mod:
            raise ValueError('Repair the unmodified base before adding other modifiers')
        bpy.context.view_layer.update()
        checked = geometry(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data)
        _,_,result = analyze(checked['v'],checked['f'])
        if (result['boundary']>=report['boundary'] or result['nonmanifold']>report['nonmanifold']
                or result['degenerate']>report['degenerate'] or len(checked['f'])!=len(f)
                or len(checked['v'])!=len(v)-len(ids)//2):
            raise ValueError('Weld validation failed. Original mesh preserved.')
        return dict(report,state='applied',after=result['boundary'],modifier=mod.name)
    except Exception:
        if mod:
            obj.modifiers.remove(mod)
        obj.vertex_groups.remove(group)
        raise
    finally:
        if 0<=previous<len(obj.vertex_groups):
            obj.vertex_groups.active_index = previous
