"""Build a simulation shell without changing the user's base mesh or garment."""
import bpy
import bmesh
import math
import numpy as np
from . import clothing as cf, forms

HEM = 'PD hem'
PINS = 'PD pins'
FIT = 'PD fit'
BODY = '_pd_tailor_source'


def number(spec, key, default, lo, hi):
    x = float(spec.get(key, default))
    if not math.isfinite(x) or not lo <= x <= hi:
        raise ValueError(f'{key} must be between {lo} and {hi}')
    return x


def mask(obj, name, values):
    group = obj.vertex_groups.new(name=name)
    fill(group,values)
    return group.name


def fill(group,values):
    # Quantize to batch assignments and keep the graded falloff.
    levels = np.rint(np.clip(values, 0., 1.) * 255).astype('i')
    for value in np.unique(levels):
        if value:
            group.add(np.flatnonzero(levels == value).tolist(), value / 255., 'REPLACE')

def controls(obj):
    """Read all live tailoring masks in one sparse deform-table pass."""
    names = list(obj['pd_masks'])
    if obj.get('pd_allowance'):
        names.extend((obj['pd_allowance'],obj['pd_band']))
    result = {}
    indexed = {}
    for name in names:
        if name not in obj.vertex_groups:
            raise ValueError('Restore the garment group '+name)
        values = np.zeros(len(obj.data.vertices))
        result[name] = values
        indexed[obj.vertex_groups[name].index] = values
    for v in obj.data.vertices:
        for g in v.groups:
            values = indexed.get(g.group)
            if values is not None:
                values[v.index] = g.weight
    return result


def tune(obj,spec,apply,*,verify=None):
    """Recompute cloth and shrinkwrap influence while preserving painted offsets."""
    if not obj.get(BODY) or not obj.get('pd_masks') or '_pd_tightness' not in obj:
        raise ValueError('Choose a fitted shirt')
    cloth=obj.modifiers.get('PD | Drape')
    if cloth and cloth.point_cache.is_baked:
        raise ValueError('Free the baked simulation before changing the fit')
    fit=number(spec,'tightness',.22,0,1)
    old=obj['_pd_tightness']
    hem,pins,field=obj['pd_masks']
    values=controls(obj)
    influence=1.
    if obj.get('pd_allowance'):
        influence=forms.ramp(.68,.99,values[obj['pd_allowance']])
    entries=[]
    for name,a,b in ((pins,old**2*.94,fit**2*.94),(field,old,fit)):
        group=obj.vertex_groups.get(name)
        if not group or group.lock_weight:
            raise ValueError('Check the unlocked shirt mask '+name)
        current=values[name]
        band=values[obj.get('pd_band',hem)] if name==pins else values[hem]
        gain=1. if name==pins else influence
        nominal=np.maximum(band,a*gain)
        # Keep manual paint deviations fixed, even at extreme new slider values.
        target=np.rint(np.maximum(band,b*gain)*255)/255.
        ids=np.flatnonzero((abs(current-nominal)<.004)&(abs(current-target)>1.e-7))
        entries.append((group,ids,current[ids],target[ids]))
    if apply:
        def replace(group,ids,weight):
            # Change only the generated values. Quantizing the whole group
            # would introduce drift in hand-painted areas on every refit.
            for value in np.unique(weight):
                selected=ids[weight==value].tolist()
                if value:
                    group.add(selected,float(value),'REPLACE')
                else:
                    group.remove(selected)
        try:
            for group,ids,current,target in entries:
                replace(group,ids,target)
            obj['_pd_tightness']=fit
            obj.data.update()
            if verify is not None:verify()
        except Exception:
            obj['_pd_tightness']=old
            for group,ids,current,_ in entries:
                replace(group,ids,current)
            obj.data.update()
            raise
    return dict(previous=old,tightness=fit,note='Replay from the first frame')


def border(mesh, width):
    """Topological distance from every cuff, neck and open hem."""
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.verts.index_update()
        if any(not (e.is_boundary or e.is_manifold) for e in bm.edges):
            raise ValueError('Remove loose edges and internal walls from the pattern')
        ring = {v for e in bm.edges if e.is_boundary for v in e.verts}
        if not ring:
            raise ValueError('Use an open cloth panel without thickness')
        dist = np.full(len(bm.verts), width + 1)
        seen = set()
        for depth in range(width + 1):
            dist[[v.index for v in ring]] = depth
            seen.update(ring)
            ring = {e.other_vert(v) for v in ring for e in v.link_edges} - seen
        if not np.any(dist > 1):
            raise ValueError('Subdivide the panel so fabric can move between the edges')
        return dist
    finally:
        bm.free()


def material(name, color):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*color, 1.)
    m.use_nodes = True
    bs = m.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value = m.diffuse_color
    bs.inputs['Roughness'].default_value = .72
    if 'Sheen Weight' in bs.inputs:
        bs.inputs['Sheen Weight'].default_value = .22
    return m


def extract(source, ids, offset, name):
    """Keep UVs and deform groups. Do not inherit drivers, actions or shape keys."""
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bm = bmesh.new()
    try:
        for g in source.vertex_groups:
            obj.vertex_groups.new(name=g.name)
        bm.from_mesh(source.data)
        bm.verts.index_update()
        bm.faces.index_update()
        points = forms.coords(source)
        for v in bm.verts:
            v.co = points[v.index]
        # to_mesh on a fresh destination drops the temporary BMesh shape
        # layers. Deleting them here would repack every vertex for every key.
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.index not in ids], context='FACES')
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
        bm.normal_update()
        for v in bm.verts:
            v.co += offset * v.normal
        for f in bm.faces:
            f.smooth = True
            f.material_index = 0
        bm.to_mesh(mesh)
        if mesh.shape_keys:raise ValueError('Unexpected shape keys on cut')
        bpy.context.scene.collection.objects.link(obj)
        obj.parent = source.parent
        obj.matrix_world = source.matrix_world.copy()
        for old in source.modifiers:
            if old.type == 'ARMATURE':
                arm = obj.modifiers.new('Rig', 'ARMATURE')
                arm.object = old.object
                arm.use_deform_preserve_volume = old.use_deform_preserve_volume
        return obj
    except Exception:
        bpy.data.objects.remove(obj, do_unlink=True)
        if not mesh.users:
            bpy.data.meshes.remove(mesh)
        raise
    finally:
        bm.free()


def freeze(parts, rig, steps):
    """Evaluate the generated shirts at rest, optionally letting gravity settle them first."""
    if not bpy.app.background:
        raise ValueError('Simulated panels may only be frozen inside a rig copy')
    if not isinstance(steps, int) or not 0 <= steps <= 48:
        raise ValueError('Use 0 to 48 cloth settling frames')
    panels = [p for p in parts if p.get(BODY)]
    for p in panels:
        if p[BODY] not in parts or cf._rig(p)!=rig or p.data.shape_keys or p.data.users!=1:
            raise ValueError('Keep the original body and its skinned shirt together')
        if any(m.type not in ('SURFACE_DEFORM','ARMATURE','SHRINKWRAP','SOLIDIFY','CLOTH') for m in p.modifiers):
            raise ValueError('Finish custom modifiers first on '+p.name)
    if not panels:
        return {}
    scene = bpy.context.scene
    start = scene.frame_current
    mode = rig.data.pose_position
    report = {}
    try:
        rig.data.pose_position = 'REST'
        for p in panels:
            for m in p.modifiers:
                if m.type == 'CLOTH':
                    if steps and (m.point_cache.is_baked or m.point_cache.use_external):
                        raise ValueError('Use a fresh cloth cache for '+p.name)
                    m.show_viewport = bool(steps)
                    if steps:
                        m.point_cache.frame_start = scene.frame_start
                        m.point_cache.frame_end = scene.frame_start + steps
        for frame in range(scene.frame_start,scene.frame_start+steps+1):
            scene.frame_set(frame)
            bpy.context.view_layer.update()
        deps = bpy.context.evaluated_depsgraph_get()
        for p in panels:
            evaluated = p.evaluated_get(deps)
            mesh = bpy.data.meshes.new_from_object(evaluated,preserve_all_data_layers=True,depsgraph=deps)
            if not mesh.vertices or not np.isfinite(forms.field(mesh.vertices)).all():
                raise ValueError('Cloth simulation failed on '+p.name)
            if cf.modifier(p):
                cf.finish(p,False)
            for mod in list(p.modifiers):
                if mod.type!='ARMATURE':
                    p.modifiers.remove(mod)
            p.data = mesh
            del p[BODY]
            report[p.name]=dict(steps=steps,vertices=len(mesh.vertices))
            bpy.context.view_layer.update()
    finally:
        rig.data.pose_position=mode
        scene.frame_set(start)
    return report


def tailor(body, spec, apply, *, cut=None, trim_cut=False):
    scene = bpy.context.scene
    from . import fabric
    mass,bending,stretch,compression,shear,rough,sheen,_,_=fabric.preset(spec)
    source = cf._mesh(spec['panel']) if spec.get('panel') else body
    existing = source != body
    if existing and (cf._rig(source) != cf._rig(body) or any(m.type != 'ARMATURE' for m in source.modifiers)):
        raise ValueError('Use an open single-layer pattern in rest fit with the same armature as the body')
    if any(m.type not in {'ARMATURE','COLLISION'} and m.name!='PD | Joint response' for m in body.modifiers):
        raise ValueError('Use an unmodified body or its armature with stable topology')
    if not cf.single_source(body):
        raise ValueError('Use a single-user body')
    width = int(number(spec, 'rings', 2, 1, 8))
    fit = number(spec, 'tightness', .22, 0, 1)
    unit = 1 / (1000 * cf._scale(source))
    gap = number(spec, 'gap_mm', 3, .5, 30) * unit
    ease = number(spec, 'ease_mm', 4, 0, 30) * unit
    thick = number(spec, 'thickness_mm', 1.2, .1, 10) * unit
    mat = bpy.data.materials.get(spec['material']) if spec.get('material') else None
    if spec.get('material') and not mat:
        raise ValueError('Choose an existing fabric material')
    polys = source.data.polygons
    if cut is not None:
        if existing: raise ValueError('Use one cut source')
        ids = cut
    elif existing:
        ids = set(range(len(polys)))
    elif spec.get('group'):
        w = forms.weights(body, spec['group'])
        ids = {f.index for f in polys if min(w[i] for i in f.vertices) > .5}
    elif spec.get('pattern','selection')!='selection':
        ids = fabric.pattern(body,spec)
    elif 'faces' in spec:
        ids = set(map(int, spec['faces']))
    else:
        ids = {f.index for f in polys if f.select}
    if not ids or min(ids) < 0 or max(ids) >= len(polys) or (not existing and len(ids) == len(polys)):
        raise ValueError('Select only the shirt faces in Edit Mode, then return to Object Mode')
    if len(ids) > 40000:
        raise ValueError('Use a simulation panel below 40k faces')
    if not apply:
        return dict(faces=len(ids), body=body.name, source=source.name, physics=spec.get('physics', True))
    obj = extract(source, ids, 0 if existing or cut is not None else gap, spec.get('name') or 'PD Shirt')
    made = []
    collider = None
    try:
        generated=not existing and not spec.get('group') and spec.get('pattern','selection')!='selection'
        if cut is not None:generated=trim_cut
        trim=fabric.finish_cut(obj,body,spec) if generated else 0
        dist = border(obj.data, width)
        band = forms.ramp(width + 1, 0., dist)
        if spec.get('hem_group'):
            band = forms.weights(obj, spec['hem_group'])
            if not np.any(band > .5):
                raise ValueError('Empty hem mask')
        allowance=None
        if not existing:
            co = forms.field(obj.data.vertices)
            normals = forms.field(obj.data.vertices, 'normal')
            slack = ease * (1 - band) * (1 - fit)
            if cut is not None:
                from .pattern20 import drape
                co,allowance = drape(obj, co, gap, slack, body, thick, bool(spec.get('support')))
            else:
                co += normals * slack[:,None]
            obj.data.vertices.foreach_set('co', co.ravel())
            obj.data.update()
        fold=None
        seams=0
        if spec.get('folded',bool(spec.get('fabric') or spec.get('pattern'))):
            fold,seams=fabric.seams(obj,band,dist,thick,spec)
        if not mat and existing:
            mat = source.active_material
        if not mat:
            mat = material('PD | Woven cloth', (.055,.11,.24))
            shader=mat.node_tree.nodes.get('Principled BSDF')
            shader.inputs['Roughness'].default_value=rough
            shader.inputs['Sheen Weight'].default_value=sheen
            made.append(mat)
        edging = material('PD | Folded hem', tuple(x*.68 for x in mat.diffuse_color[:3]))
        made.append(edging)
        obj.data.materials.append(mat)
        obj.data.materials.append(edging)
        for f in obj.data.polygons:
            f.material_index = int(any(dist[i]==0 for i in f.vertices) if trim else min(band[i] for i in f.vertices)>.4)
        if allowance is not None and allowance.min()<.999:
            obj['pd_allowance']=mask(obj,'PD clearance',allowance)
            obj['pd_band']=mask(obj,'PD hem rest',band)
            influence=forms.ramp(.68,.99,np.rint(allowance*255)/255)
        else:
            influence=1.
        hem = mask(obj, HEM, band*influence)
        pinned = np.maximum(band, fit**2 * .94)
        if obj.get('pd_allowance'):
            # A narrow armhole cannot accommodate a full fabric wave.
            pinned = np.maximum(pinned, forms.ramp(1.,.9,allowance))
        pins = mask(obj, PINS, pinned)
        field = mask(obj, FIT, np.maximum(band, fit)*influence)
        # A rest guide handles sculpt edits. Posing happens exactly once on this copy.
        cf.bind(body, [obj])
        def wrap(label, group):
            mod = obj.modifiers.new(label,'SHRINKWRAP')
            mod.target = body
            mod.vertex_group = group
            mod.wrap_method = 'NEAREST_SURFACEPOINT'
            mod.wrap_mode = 'ABOVE_SURFACE'
            mod.offset = gap
        wrap('PD | Panel fit',field)
        if spec.get('physics', True):
            collider_exists = any(m.type=='COLLISION' for m in body.modifiers)
            if not collider_exists:
                collider = body.modifiers.new('PD | Cloth collider','COLLISION')
                bpy.context.view_layer.update()
                body.collision.thickness_outer = max(.001, min(.003, gap * .35))
            cloth = obj.modifiers.new('PD | Drape', 'CLOTH')
            cloth.settings.vertex_group_mass = pins
            cloth.settings.pin_stiffness = 1.
            cloth.settings.quality = 7
            cloth.settings.mass = mass
            cloth.settings.tension_stiffness = stretch
            cloth.settings.compression_stiffness = compression
            cloth.settings.shear_stiffness = shear
            cloth.settings.bending_stiffness = number(spec, 'bending', bending, .01, 20)
            cloth.collision_settings.use_collision = True
            cloth.collision_settings.distance_min = max(.001,gap*.4)
            cloth.point_cache.frame_start = scene.frame_start
            cloth.point_cache.frame_end = scene.frame_end
        if cut is not None and spec.get('physics',True):
            # Resolve the fit after each simulated frame on new garments.
            # Keep the earlier shirt stack intact on legacy calls.
            obj.modifiers.move(obj.modifiers.find('PD | Panel fit'),obj.modifiers.find('PD | Drape'))
        wrap('PD | Hem lock',hem)
        shell = obj.modifiers.new(cf.SHELL,'SOLIDIFY')
        shell.offset = 1
        shell.thickness = thick
        if fold:
            shell.thickness=thick*1.75
            shell.vertex_group=fold
            shell.thickness_vertex_group=1/1.75
        if obj.get('pd_allowance'):
            amount=(1.+.75*forms.weights(obj,fold))/1.75 if fold else np.ones(len(band))
            shell.vertex_group=mask(obj,'PD shell',amount*allowance)
            shell.thickness_vertex_group=0.
            obj['pd_gauge_scale']=1.75 if fold else 1.
        obj['pd_fabric']=spec.get('fabric','cotton')
        shell.use_rim = True
        shell.material_offset_rim = 1
        shell.thickness_clamp = .65
        obj[BODY] = body
        obj['pd_masks'] = [hem, pins, field]
        obj['_pd_tightness'] = fit
        bpy.context.view_layer.update()
        return dict(object=obj.name, fabric=obj['pd_fabric'], seams=seams, trim_faces=trim, masks=[hem,pins,field], hem_vertices=int((band==1).sum()),
                    free_vertices=int((band==0).sum()), start=scene.frame_start,
                    note='Play from start. Clear cloth cache after edits.' + (' Hide the original pattern for playback.' if existing else ''))
    except Exception:
        mod = cf.modifier(obj)
        guide = mod.target if mod else None
        mesh = obj.data
        bpy.data.objects.remove(obj,do_unlink=True)
        if not mesh.users:
            bpy.data.meshes.remove(mesh)
        if guide:
            cf._release(guide)
        if collider:
            body.modifiers.remove(collider)
        for m in made:
            if not m.users:
                bpy.data.materials.remove(m)
        raise
