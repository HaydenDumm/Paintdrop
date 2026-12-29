"""Non-destructive game copy. Measure every selected triangle including trim."""
from pathlib import Path
import json
import struct
import tempfile
import numpy as np

PREFERRED=100000
TARGET=120000
LIMIT=150000


def settings(D):
    target=int(D.get('target',TARGET))
    preferred=int(D.get('preferred',PREFERRED))
    ceiling=int(D.get('budget',LIMIT))
    if min(target,preferred,ceiling)<=0 or target>LIMIT or ceiling>LIMIT:
        raise ValueError('Expected positive preferred, target and budget counts up to 150000.')
    return min(preferred,target,ceiling),min(target,ceiling),ceiling


def status(count,preferred,target,limit):
    if count>limit:
        return 'over limit'
    return 'preferred' if count<=preferred else 'within target' if count<=target else 'within limit'


def measure(path):
    """Count the indices actually serialized, including auxiliary mesh primitives."""
    with open(path,'rb') as stream:
        magic,v,size,length,kind=struct.unpack('<4sIII4s',stream.read(20))
        if magic!=b'glTF' or v!=2 or kind!=b'JSON' or size!=Path(path).stat().st_size:
            raise ValueError('Invalid export header')
        data=json.loads(stream.read(length))
    result={}
    for i,mesh in enumerate(data['meshes']):
        total=0
        for p in mesh['primitives']:
            if p.get('mode',4)!=4:
                raise ValueError('Expected triangles in export')
            acc=p.get('indices',p['attributes']['POSITION'])
            total+=data['accessors'][acc]['count']//3
        name=mesh.get('name',str(i))
        result[name]=result.get(name,0)+total
    return result


def triangles(obj):
    me=obj.data
    return len(me.loops)-2*len(me.polygons)


def reduce_copy(obj,limit,protected=None):
    """Collapse on the in-memory copy only, after saving the original."""
    import bpy
    count=triangles(obj)
    if count<=limit:
        return
    bpy.context.view_layer.objects.active=obj
    mod=obj.modifiers.new('Game triangle target','DECIMATE')
    mod.ratio=max(4,limit-4)/count
    mod.use_collapse_triangulate=True
    if protected is not None:
        # Flat spans can collapse first. Preserve hand, face and joint definition.
        group=obj.vertex_groups.new(name='reduction')
        key=group.name
        group.add(np.flatnonzero(~protected).tolist(),1.,'REPLACE')
        group.add(np.flatnonzero(protected).tolist(),.16,'REPLACE')
        mod.vertex_group=group.name
        mod.vertex_group_factor=.012
    bpy.ops.object.modifier_apply(modifier=mod.name)
    if protected is not None:
        current=obj.vertex_groups.get(key)
        if current is not None:
            obj.vertex_groups.remove(current)
    if not triangles(obj):
        raise ValueError('Empty game surface after reduction')


def material_corners(me):
    index = np.empty(len(me.loops),np.int32)
    me.loops.foreach_get('vertex_index',index)
    starts = np.empty(len(me.polygons),np.int32)
    slots = np.empty_like(starts)
    me.polygons.foreach_get('loop_start',starts)
    me.polygons.foreach_get('material_index',slots)
    return index,np.repeat(slots,np.diff(np.r_[starts,len(index)]))


def paint_source(me):
    layer = me.color_attributes.get('Garment paint')
    if layer is None:
        return
    index,slots = material_corners(me)
    colors = np.empty((len(index),4),np.float32)
    layer.data.foreach_get('color',colors.ravel())
    coords = np.empty((len(me.vertices),3),np.float32)
    me.vertices.foreach_get('co',coords.ravel())
    return index,slots,colors,coords


def restore_edges(me,source):
    # Collapse may merge UV corners that used to carry separate skin and
    # cloth paint. Reproject only the material boundary and one ring around
    # it, sampling the original color on the same material.
    if source is None:
        return
    from mathutils.kdtree import KDTree
    old,materials,rgba,source_xyz = source
    index,slots = material_corners(me)
    xyz = np.empty((len(me.vertices),3),np.float32)
    me.vertices.foreach_get('co',xyz.ravel())
    low = np.full(len(xyz),slots.max(),np.int32)
    high = np.zeros_like(low)
    np.minimum.at(low,index,slots)
    np.maximum.at(high,index,slots)
    boundary = low!=high
    if len(index)%3==0 and len(me.polygons)*3==len(index):
        boundary[index.reshape(-1,3)[boundary[index].reshape(-1,3).any(1)].ravel()] = True
    attr = me.color_attributes['Garment paint']
    colors = np.empty((len(index),4),np.float32)
    attr.data.foreach_get('color',colors.ravel())
    active = boundary[index]
    for slot in np.unique(slots[active]):
        restore = np.flatnonzero(active & (slots==slot))
        src = np.flatnonzero(materials==slot)
        if not len(src):
            continue
        ids,first = np.unique(old[src],return_index=True)
        tree = KDTree(len(ids))
        for j,i in enumerate(ids):
            tree.insert(source_xyz[i],int(src[first[j]]))
        tree.balance()
        verts,inverse = np.unique(index[restore],return_inverse=True)
        nearest = [tree.find(point)[1] for point in xyz[verts]]
        colors[restore] = rgba[np.asarray(nearest)[inverse.ravel()]]
    attr.data.foreach_set('color',colors.ravel())
    active_layer = me.color_attributes.find('Garment paint')
    me.color_attributes.active_color_index = active_layer
    me.color_attributes.render_color_index = active_layer
    me.update()
    return int(active.sum())


def game_copy(obj,D,labels):
    import bpy
    from kit import w, log
    preferred,target,limit=settings(D)
    objects=[o for o in bpy.context.selected_objects if o.type=='MESH']
    other=[o for o in objects if o!=obj]
    trim=sum(triangles(o) for o in other)
    total=triangles(obj)+trim
    repairs = 0
    if total>target:
        # Substantial allowances for trim without letting it consume the whole body.
        allowance=min(trim,round(.25*target))
        if trim>allowance:
            for o in other:
                reduce_copy(o,round(allowance*triangles(o)/trim))
        trim=sum(triangles(o) for o in other)
        preserve=np.isin(labels,['hand','eye','nose','mouth','ear','foot','fore_paw','hind_paw'])
        source = paint_source(obj.data)
        reduce_copy(obj,target-trim,preserve)
        repairs = restore_edges(obj.data,source) or 0
        if repairs:
            log('Restored',repairs,'material corners after reduction')
    bpy.context.view_layer.objects.active=obj
    for ob in objects:
        ob.select_set(True)
    dst=Path(w('reconstruction.glb'))
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        path=Path(tmp)/dst.name
        bpy.ops.export_scene.gltf(filepath=str(path),export_format='GLB',
                                  export_vertex_color='NONE' if obj.get('pd_sheet_atlas') else 'ACTIVE',export_animations=False,use_selection=True)
        meshes=measure(path)
        count=sum(meshes.values())
        report=dict(source_triangles=total,triangles=count,meshes=meshes,preferred=preferred,target=target,
                    material_corners_restored=repairs,
                    limit=limit,over=count>limit,status=status(count,preferred,target,limit))
        Path(w('export_budget.json')).write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        if not count or count>limit:
            raise ValueError(f'{count:,} exported triangles. Check export_budget.json. Existing GLB preserved.')
        path.replace(dst)
    log(f'GLB including trim: {total:,} to {count:,} triangles, {report["status"]}. Full sculpt saved separately.')
    return report
