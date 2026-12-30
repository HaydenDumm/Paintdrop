"""Editable fitted garments with reusable reference colors and hem controls."""
import hashlib
import json

import bpy
import numpy as np

from . import clothing as cf, fabric, forms, pattern20, persona19, tailor, textile20
from .tailor import number

GUARD='PD | Cloth clearance'
LAYER='PD | Inner layer clearance'
PANEL='PD | Panel fit'
HEM='PD | Hem lock'
DRAPE='PD | Drape'
DEFAULTS={
    # clearance, wall thickness, slack in millimetres, fit weight
    'cotton': (2.8,1.1,5.,.44),
    'denim': (2.2,1.6,3.,.72),
    'silk': (2.8,.55,9.,.26),
    'leather': (2.4,1.9,3.2,.64),
    'armor': (4.,3.4,.6,.97),
}


def stamp(obj,spec):
    """Additional dependencies for quick previews, including swatch edits."""
    h=hashlib.blake2s()
    def add(x):
        h.update(str(x).encode())
    add(persona19.palette(spec))
    for name in ('reference','reference_mask','style'):
        value=spec.get(name)
        if value and isinstance(value,str) and not (name=='style' and value in ('painterly','natural','realistic')):
            f=textile20.path(value)
            stat=f.stat()
            add((str(f),stat.st_size,stat.st_mtime_ns))
    add((bpy.context.scene.unit_settings.scale_length,obj.active_material_index,obj.get('pd_fabric')))
    for m in obj.material_slots:
        add((m.link,m.material.session_uid if m.material else None))
    for uv in obj.data.uv_layers:
        add((uv.name,uv.active_render))
        h.update(forms.field(uv.data,'uv',2).tobytes())
    rig=cf._rig(obj)
    if rig:
        add((rig.session_uid,rig.matrix_world[:]))
        if spec.get('rigid_bone'):
            pb=rig.pose.bones.get(spec['rigid_bone'])
            add((rig.data.pose_position,pb.matrix[:] if pb else None))
    if spec.get('task')=='outfit_fit' and obj.get('pd_masks'):
        for name,weights in tailor.controls(obj).items():
            add(name)
            h.update(weights.tobytes())
        add(obj.get('_pd_tightness'))
    refs=[obj]
    if spec.get('support'):
        refs.append(cf._mesh(spec['support']))
    if obj.get(tailor.BODY):
        refs.append(obj[tailor.BODY])
    layer=obj.modifiers.get(LAYER)
    if layer and layer.target:refs.append(layer.target)
    for item in refs:
        if item!=obj:
            add((item.session_uid,item.matrix_world[:]))
            h.update(forms.coords(item).tobytes())
            h.update(forms.faces(item).tobytes())
        for mod in item.modifiers:
            if mod.type=='SHRINKWRAP':
                add((mod.name,mod.target.session_uid if mod.target else None,mod.offset,mod.vertex_group))
            if mod.type=='SOLIDIFY':
                add((mod.name,mod.thickness,mod.offset,mod.thickness_vertex_group))
            if mod.type=='CLOTH':
                add((mod.name,mod.point_cache.is_baked,mod.point_cache.use_external,
                     mod.collision_settings.use_self_collision,mod.collision_settings.distance_min))
    return h.digest()


def _weights_hash(obj,h):
    # Include all groups. Changing a weight without moving any vertices
    # can move a sleeve, or change the rig weights on the new garment.
    h.update(str([g.name for g in obj.vertex_groups]).encode())
    entries=np.fromiter(((v.index,g.group,g.weight) for v in obj.data.vertices for g in v.groups),
                        dtype=[('v','i4'),('g','i4'),('w','f4')])
    h.update(entries.tobytes())


def _recipe_key(obj,spec):
    h=hashlib.blake2s()
    h.update(stamp(obj,spec))
    h.update(json.dumps(spec,sort_keys=True,allow_nan=False).encode())
    h.update(str((obj.session_uid,obj.data.session_uid,obj.matrix_world[:])).encode())
    h.update(forms.coords(obj).tobytes())
    h.update(forms.field(obj.data.loops,'vertex_index',1,'i').tobytes())
    h.update(forms.field(obj.data.polygons,'loop_start',1,'i').tobytes())
    h.update(forms.field(obj.data.polygons,'select',1,'?').tobytes())
    if spec.get('group'):
        h.update(forms.weights(obj,spec['group']).tobytes())
    rig=cf._rig(obj)
    if rig:
        if spec.get('pattern','selection')!='selection':_weights_hash(obj,h)
        h.update(str([(b.name,tuple(b.head_local),tuple(b.tail_local)) for b in rig.data.bones]).encode())
    return h.digest()


_LAST=None


def _pattern(obj,spec):
    """Only cache one bounded face set. No Blender object survives undo."""
    global _LAST
    key=_recipe_key(obj,spec)
    if _LAST and key==_LAST[0]:
        return _LAST[1:]
    colors=textile20.recipe(spec)
    ids=pattern20.cut(obj,spec,colors)
    if 0<len(ids)<=40000:
        _LAST=(key,colors,ids)
    return colors,ids


def _dispose(materials,images):
    for mat in materials:
        if not mat.users:bpy.data.materials.remove(mat)
    for image in images:
        if not image.users:bpy.data.images.remove(image)


def _as_material(obj,recipe,slot,trim=False):
    """Assign new maps only at the end. Existing materials stay independent."""
    created=[]
    images=[]
    added=None
    slots=obj.data.materials
    original=list(slots)
    try:
        main=textile20.make(recipe,created,images)
        if trim:hem=textile20.make(recipe,created,images,hem=True)
        added=textile20.textile_uv(obj,1000*cf._scale(obj),generated=trim)
        if trim and recipe['stitch']:
            textile20.stitch_uv(obj,1000*cf._scale(obj))
        if slot==len(slots):
            slots.append(main)
        else:
            slots[slot]=main
        if trim:slots[1]=hem
        obj['pd_palette']=json.dumps(recipe['tones'])
        obj['pd_textile']=recipe['fabric']
        obj.data.update()
        return main
    except Exception:
        if added:obj.data.uv_layers.remove(added)
        while len(slots)>len(original):
            slots.pop(index=len(slots)-1)
        for i,mat in enumerate(original):slots[i]=mat
        _dispose(created,images)
        raise


def textile(obj,spec,apply):
    """Change a material on the selected garment without touching its simulation."""
    spec=dict(spec)
    spec.setdefault('fabric',obj.get('pd_textile',obj.get('pd_fabric','cotton')))
    slot=int(number(spec,'slot',obj.active_material_index,0,max(0,len(obj.material_slots)-1)))
    if obj.material_slots and obj.material_slots[slot].link!='DATA':
        raise ValueError('Choose a mesh-linked material slot')
    if spec.get('stitch'):
        raise ValueError('Set stitch when cutting the new hem')
    cf._scale(obj)
    recipe=textile20.recipe(spec)
    result=dict(slot=slot,fabric=recipe['fabric'],color=recipe['tones']['hex'],tile=recipe['size'])
    if apply:
        result['material']=_as_material(obj,recipe,slot).name
    return result


def _support(body,spec):
    if not spec.get('support'):return None
    inner=cf._mesh(spec['support'])
    if inner==body or inner.get(tailor.BODY)!=body or cf._rig(inner)!=cf._rig(body):
        raise ValueError('Support must be another fitted garment on this body')
    if not inner.modifiers.get(PANEL) or not inner.modifiers.get(cf.SHELL):
        raise ValueError('Missing inner fit or shell')
    return inner


def _floor(inner):
    if inner is None:return .5
    panel=inner.modifiers[PANEL]
    shell=inner.modifiers[cf.SHELL]
    return 1000*cf._scale(inner)*(panel.offset+abs(shell.thickness))+.7


def _positions(obj):
    evaluated=obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    if len(evaluated.data.loop_triangles)>200000:
        raise ValueError('Use fewer than 200k evaluated triangles per garment')
    matrix=np.asarray(evaluated.matrix_world)
    v=forms.field(evaluated.data.vertices)@matrix[:3,:3].T+matrix[:3,3]
    if not len(v) or not np.isfinite(v).all():
        raise ValueError('Check the evaluated garment geometry')
    return v,forms.faces(evaluated)


def _cross(obj,targets):
    points,faces=_positions(obj)
    tree=forms.tree(points,faces)
    return [len(tree.overlap(target)) for target in targets],points


def _guard(obj,body,inner,gap,spec):
    """Keep the shell outside support. Reject a worsening correction."""
    targets=[body]+([inner] if inner else [])
    trees=[forms.tree(*_positions(item)) for item in targets]
    prior,points=_cross(obj,trees)
    guards=[]
    def outside(label,target,clearance,group=''):
        guard=obj.modifiers.new(label,'SHRINKWRAP')
        guards.append(guard)
        guard.target=target
        guard.wrap_method='NEAREST_SURFACEPOINT'
        guard.wrap_mode='OUTSIDE'
        guard.vertex_group=group
        guard.offset=clearance/(1000*cf._scale(obj))
        obj.modifiers.move(len(obj.modifiers)-1,obj.modifiers.find(cf.SHELL))
    if inner:
        # A sleeve must not snap to an unrelated neck or cuff. Restrict the
        # outer adjustment to panel vertices actually near the lower layer.
        tree=forms.guide(obj,inner)
        distance=number(spec,'support_mm',18.,2.,50.)/(1000*cf._scale(obj))
        d=np.asarray([tree.find_nearest(p.tolist())[3] for p in forms.coords(obj)])
        band=forms.ramp(distance,distance*.5,d)
        if not band.any():raise ValueError('Inner layer does not overlap this panel')
        group=tailor.mask(obj,'PD overlap',band)
        outside(LAYER,inner,.45,group)
        # Project along the panel normal, ignoring the inward-facing side of
        # the thickness shell. A nearest-point query might pull the vest in.
        guard=guards[-1]
        guard.wrap_method='PROJECT'
        guard.wrap_mode='ABOVE_SURFACE'
        guard.cull_face='FRONT'
        guard.use_positive_direction=True
        guard.use_negative_direction=False
        guard.project_limit=distance
    outside(GUARD,body,min(1.2,.55*gap),obj.get('pd_allowance',''))
    bpy.context.view_layer.update()
    after,current=_cross(obj,trees)
    peak=float(np.linalg.norm(current-points,axis=1).max()*1000*bpy.context.scene.unit_settings.scale_length)
    if any(b>a for a,b in zip(prior,after)) or peak>12:
        for guard in reversed(guards):obj.modifiers.remove(guard)
        if inner:obj.vertex_groups.remove(obj.vertex_groups[group])
        bpy.context.view_layer.update()
        if inner:raise ValueError('Layer guard would pull a panel through another layer. Increase gap_mm')
        return dict(before=prior,after=prior,guard=False)
    return dict(before=prior,after=after,guard=True,peak_mm=round(peak,3))


def _cloth(cloth,spec,gap,unit):
    if not cloth:return
    settings=cloth.collision_settings
    settings.use_collision=True
    settings.distance_min=max(.001,gap/unit*.4)
    settings.use_self_collision=bool(spec.get('self_collision',settings.use_self_collision))
    settings.self_distance_min=max(.001,gap/unit*.38)


def _remove(obj):
    mod=cf.modifier(obj)
    guide=mod.target if mod else None
    mesh=obj.data
    materials=[m for m in mesh.materials if m]
    images=[n.image for m in materials if m.node_tree for n in m.node_tree.nodes if n.type=='TEX_IMAGE' and n.image]
    bpy.data.objects.remove(obj,do_unlink=True)
    if not mesh.users:bpy.data.meshes.remove(mesh)
    if guide:cf._release(guide)
    _dispose(materials,images)



def _plate(obj,body,bone):
    """Preserve the tailored rest shape while turning one patch into rigid armor."""
    rig=cf._rig(body)
    shell=obj.modifiers[cf.SHELL]
    shell.show_viewport=False
    bpy.context.view_layer.update()
    source=obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    co=forms.field(source.data.vertices)
    shell.show_viewport=True
    if len(co)!=len(obj.data.vertices) or not np.isfinite(co).all():
        raise ValueError('Check the plate topology before rigging')
    # A wrap after the armature would bend even a fully rigid plate. Bake only
    # the new panel's fit, then bind it to the unposed body for future edits.
    cf.finish(obj,False)
    obj.data.vertices.foreach_set('co',co.ravel())
    obj.data.update()
    ids=list(range(len(co)))
    for group in obj.vertex_groups:
        if group.name in rig.data.bones:group.remove(ids)
    weight=obj.vertex_groups.get(bone) or obj.vertex_groups.new(name=bone)
    weight.add(ids,1.,'REPLACE')
    for mod in list(obj.modifiers):
        if mod.type=='SHRINKWRAP':obj.modifiers.remove(mod)
    cf.bind(body,[obj])
    bpy.context.view_layer.update()
    count=_cross(obj,[forms.tree(*_positions(body))])[0]
    if count[0]:
        raise ValueError('Rigid plate touches the body. Try a smaller patch or increase gap_mm')
    obj['pd_plate_bone']=bone
    return count

def garment(body,spec,apply):
    """Generate an independent, skinned outer panel from a mask or a rig cut."""
    if spec.get('panel') or spec.get('material'):
        raise ValueError('Use shirt for an existing panel or material')
    cfg=dict(spec)
    pattern=cfg.setdefault('pattern','selection' if any(k in spec for k in ('group','faces','reference_mask','trace')) else 'tee')
    fabric.preset(cfg)
    kind=cfg.setdefault('fabric','cotton')
    gap,thick,ease,tight=DEFAULTS[kind]
    support=_support(body,cfg)
    floor=_floor(support)
    default=max(9.,floor) if support else gap
    gap=number(cfg,'gap_mm',default,floor,30.)
    cfg.update(gap_mm=gap)
    cfg.setdefault('tightness',tight)
    cfg.setdefault('ease_mm',ease)
    cfg.setdefault('thickness_mm',thick)
    cfg.setdefault('name','PD | '+(pattern if pattern!='selection' else 'Panel').title())
    cfg.setdefault('physics',False)
    cfg.setdefault('folded',kind!='armor')
    if cfg.get('physics') and kind=='armor':
        raise ValueError('Use a rigid shell without cloth for armor')
    bone=cfg.get('rigid_bone')
    if bone:
        if kind!='armor' or pattern!='selection' or support:
            raise ValueError('Choose a single armor patch on the body for rigid_bone')
        rig=cf._rig(body)
        if not rig or bone not in rig.pose.bones or not rig.data.bones[bone].use_deform:
            raise ValueError('Specify the name of one deform bone on the rig')
        if not np.allclose(rig.pose.bones[bone].matrix,rig.data.bones[bone].matrix_local,atol=1.e-4):
            raise ValueError('Fit rigid plates in the rest pose')
        cfg['guard']=True
    if support and not cfg.get('guard',True):
        raise ValueError('Enable the outside guard for layered work')
    if cfg.get('self_collision') and not cfg.get('physics'):
        raise ValueError('Enable physics to use self collision')
    trim=bool(cfg.get('trim',pattern!='selection' or cfg.get('stitch')))
    if cfg.get('stitch') and not trim:
        raise ValueError('Stitch requires a tailored rim')
    recipe,cut=_pattern(body,cfg)
    summary=dict(pattern=pattern,fabric=kind,color=recipe['tones']['hex'],gap_mm=round(gap,3),
                 tightness=cfg['tightness'],thickness_mm=cfg['thickness_mm'])
    if bone:summary['rigid_bone']=bone
    if not apply:
        return dict(tailor.tailor(body,cfg,False,cut=cut,trim_cut=trim),**summary)
    before=any(m.type=='COLLISION' for m in body.modifiers)
    obj=None
    try:
        result=tailor.tailor(body,cfg,True,cut=cut,trim_cut=trim)
        obj=bpy.data.objects[result['object']]
        _cloth(obj.modifiers.get(DRAPE),cfg,gap,1000*cf._scale(obj))
        if cfg.get('guard',True):
            result['contact']=_guard(obj,body,support,gap,cfg)
        if bone:
            result['contact']['after']=_plate(obj,body,bone)
            result['note']='Rigid plate. Test articulation before export.'
        old=list(obj.data.materials)
        obj['pd_cut']=pattern
        _as_material(obj,recipe,0,trim=True)
        _dispose(old,[])
        obj['pd_gap_mm']=gap
        obj['pd_thickness_mm']=cfg['thickness_mm']
        result.update(summary)
        return result
    except Exception:
        if obj:_remove(obj)
        if not before:
            collider=body.modifiers.get('PD | Cloth collider')
            if collider and collider.type=='COLLISION':body.modifiers.remove(collider)
        raise


def fit(obj,spec,apply):
    """Tune a managed panel without remeshing or overwriting painted pin masks."""
    if obj.get('pd_plate_bone'):
        raise ValueError('Edit the rigid armor patch directly or cut a new piece at rest')
    body=obj.get(tailor.BODY)
    panel,hem,shell,cloth,guard,layer=[obj.modifiers.get(k) for k in (PANEL,HEM,cf.SHELL,DRAPE,GUARD,LAYER)]
    if not body or not panel or not hem or not shell or panel.target!=body or hem.target!=body:
        raise ValueError('Use the original fitted garment with its panel, hem and solidify stack')
    if cloth and (cloth.point_cache.is_baked or cloth.point_cache.use_external):
        raise ValueError('Free the baked or external garment cache first')
    if not cloth and spec.get('self_collision'):
        raise ValueError('Self collision requires cloth')
    mm=1000*cf._scale(obj)
    inner=layer.target if layer else None
    if layer and not inner:raise ValueError('Restore the support garment')
    gap=number(spec,'gap_mm',panel.offset*mm,_floor(inner)-.0001,30.001)
    factor=1./obj['pd_gauge_scale'] if obj.get('pd_gauge_scale') else shell.thickness_vertex_group if shell.vertex_group else 1.
    if factor<=0:raise ValueError('Check nominal solidify thickness')
    gauge=number(spec,'thickness_mm',shell.thickness*factor*mm,.0999,10.001)
    effective=gauge/factor
    supports=[body]+([inner] if inner else [])
    for outer in bpy.context.scene.objects:
        mod=outer.modifiers.get(LAYER)
        if mod and mod.type=='SHRINKWRAP' and mod.target==obj:
            supports.append(outer)
            wrap=outer.modifiers.get(PANEL)
            if wrap and wrap.offset*1000*cf._scale(outer)+.0001<gap+effective+.7:
                raise ValueError('Increase the outer layer gap first on '+outer.name)
    new=dict(spec,tightness=spec.get('tightness',obj.get('_pd_tightness')))
    measure=dict(gap_mm=round(gap,3),thickness_mm=round(gauge,3))
    if not apply:return dict(tailor.tune(obj,new,False),**measure)
    # Small fit-weight changes stay cheap. Verify larger offsets and changes
    # affecting more than one layer against the evaluated scene before accepting.
    large=abs(panel.offset*mm-gap)>1. or abs(shell.thickness*mm-effective)>.75
    verify=None
    if spec.get('verify_fit',large or len(supports)>1):
        def count():
            bpy.context.view_layer.update()
            v,f=_positions(obj)
            tree=forms.tree(v,f)
            values=[len(tree.overlap(forms.tree(*_positions(q)))) for q in supports]
            if len(f)<=60000:
                pairs=np.asarray(tree.overlap(tree),dtype='i').reshape(-1,2)
                pairs=pairs[pairs[:,0]<pairs[:,1]]
                a,b=pairs.T
                adjacent=(f[a,:,None]==f[b,None,:]).any((1,2))
                values.append(int((~adjacent).sum()))
            return values
        before=count()
        def verify():
            after=count()
            if any(b>a for a,b in zip(before,after)):
                raise ValueError('The refit increased triangle crossings. Try a smaller edit')
            measure['contact']=dict(before=before,after=after)
    props=[(panel,'offset'),(hem,'offset'),(shell,'thickness')]
    if guard:props.append((guard,'offset'))
    if cloth:
        props.extend((cloth.collision_settings,k) for k in
                     ('use_self_collision','self_distance_min','distance_min','use_collision'))
    previous=[(owner,key,getattr(owner,key)) for owner,key in props]
    try:
        panel.offset=hem.offset=gap/mm
        shell.thickness=effective/mm
        if guard:guard.offset=min(1.2,.55*gap)/mm
        _cloth(cloth,new,gap,mm)
        result=tailor.tune(obj,new,True,verify=verify)
    except Exception:
        for owner,key,value in previous:setattr(owner,key,value)
        bpy.context.view_layer.update()
        raise
    obj['pd_gap_mm']=gap
    obj['pd_thickness_mm']=gauge
    return dict(result,**measure)


TASKS={'garment':garment,'outfit_fit':fit,'textile':textile}
