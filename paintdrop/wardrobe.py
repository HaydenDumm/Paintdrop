"""Live adapter for newly generated, independent clothing and hair objects."""
import json
from pathlib import Path
import bpy
import numpy as np


def prepare(obj,data,scope,db):
    from . import profile
    if bpy.context.mode!='OBJECT':
        raise ValueError('Start construction in Object mode')
    action=data['action']
    spec=dict(data.get('design',{}))
    key=action+':'+scope
    remembered=db.get(key,{}).get('design',{})
    if not spec.get('fit') or spec['fit']==remembered.get('fit'):
        for k,v in remembered.items():
            spec.setdefault(k,v)
    name=spec.setdefault('name','PD '+action+' '+obj.name[:37])
    if not name or len(name.encode())>62 or name in bpy.data.objects:
        raise ValueError('Choose a short unused design.name')
    cfg=dict(data,design=spec,object=obj.name,scope=key,labels=[name,scope,obj.name])
    cfg.setdefault('fabric','hair' if action=='hair' else 'canvas')
    cfg.setdefault('relief',.65)
    cfg.setdefault('strength',1.)
    if not cfg.get('style') and __package__ in bpy.context.preferences.addons:
        style=profile.current().get('style_skill')
        if style:
            cfg['style']=str(profile.resolve(style))
    for k in ('reference','style'):
        if cfg.get(k):
            path=Path(bpy.path.abspath(cfg[k])).resolve()
            if not path.is_file():
                raise ValueError('Missing '+k)
            cfg[k]=str(path)
    if cfg.get('reference'):
        x,y,r,b=cfg.setdefault('crop',[0,0,1,1])
        if not (0<=x<r<=1 and 0<=y<b<=1):
            raise ValueError('Use normalized swatch bounds')
    if action=='hair' and cfg.get('parts'):
        raise ValueError('Hair uses the source scalp and guides only')
    if action=='garment':
        if spec.get('fit')=='panel':
            if not spec.get('group') or cfg.get('parts'):
                raise ValueError('Panel needs a vertex group on one UV-mapped source')
        elif spec.get('fit','fitted') not in ('tight','fitted','loose','flowing','strap') or 'z' not in spec:
            raise ValueError('Specify design.z and fit')
    elif spec.get('curve'):
        spec['guides']=curve_guides(obj,spec['curve'])
    elif not spec.get('guides'):
        raise ValueError('Supply root-to-tip guides')
    return cfg


def snapshot(obj,job,data):
    from .live import geometry,digest,target
    cfg=job['options']
    peers=cfg.get('parts',[])
    if len(peers)>8 or obj.name in peers:
        raise ValueError('Use up to eight other clothing layers')
    state=[]
    spec=cfg['design']
    if cfg['action']=='refit':
        state.append(tuple((m.offset,m.thickness) for m in obj.modifiers
                           if m.type=='SOLIDIFY' and m.show_viewport))
    if cfg['action']=='hair' and spec.get('curve'):
        if curve_guides(obj,spec['curve'])!=spec['guides']:
            raise ValueError('Guide changed. Rebuild hair from the current paths.')
    if cfg['action']=='garment' and spec.get('fit')=='panel':
        from .live import array
        group=obj.vertex_groups.get(spec['group'])
        mesh=obj.data
        if not group or not mesh.uv_layers.active:
            raise ValueError('Panel requires a named vertex group and active UV map')
        data['panel_mask']=np.array([any(g.group==group.index and g.weight>=.5 for g in v.groups)
                                     for v in mesh.vertices])
        data['panel_uv']=array(mesh.uv_layers.active.data,'uv',2)[array(mesh.loop_triangles,'loops',3,'i')]
        state.append(digest(data['panel_mask'],data['panel_uv']))
    for i,name in enumerate([obj.name]+peers):
        ob=target(name)
        # Layers include the artist's current Solidify, bevel and deformation.
        geo=data if not i else geometry(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).data)
        matrix=obj.matrix_world.inverted()@ob.matrix_world
        state.append((ob.session_uid,ob.data.session_uid,digest(geo['v'],geo['f'],np.array(matrix))))
        if i:
            if len(geo['v'])>250000 or matrix.to_3x3().determinant()<=0:
                raise ValueError('Use a smaller layer with applied positive scale')
            data['v'+str(i-1)]=geo['v']@np.array(matrix)[:3,:3].T+np.array(matrix.translation)
            data['f'+str(i-1)]=geo['f']
    if 'inputs' in job and state!=job['inputs']:
        raise ValueError('Source or layer changed. Rebuild from current geometry.')
    job['inputs']=state


def material(mat,job,result):
    mat.use_nodes=True
    nodes,links=mat.node_tree.nodes,mat.node_tree.links
    bs=next(n for n in nodes if n.type=='BSDF_PRINCIPLED')
    bs.inputs['Metallic'].default_value=.88 if result['fabric']=='metal' else 0
    bs.inputs['Emission Strength'].default_value=result['emission']
    for i,key in enumerate(('paint','relief','roughness')):
        tex=nodes.new('ShaderNodeTexImage')
        tex.location=(-740,320-i*340)
        im=bpy.data.images.load(str(job['path']/(key+'.png')),check_existing=False)
        im.name=mat.name+' '+key
        im.colorspace_settings.name='Non-Color' if i else 'sRGB'
        im.pack()
        if not im.packed_file:
            raise ValueError('Image packing failed')
        im.filepath_raw='//Paintdrop/'+bpy.path.clean_name(im.name)+'.png'
        tex.image=im
        if i==0:
            links.new(tex.outputs[0],bs.inputs['Base Color'])
            if result['emission']:
                links.new(tex.outputs[0],bs.inputs['Emission Color'])
            nodes.active=tex
        elif i==1:
            norm=nodes.new('ShaderNodeNormalMap')
            norm.location=(-370,-120)
            links.new(tex.outputs[0],norm.inputs['Color'])
            links.new(norm.outputs[0],bs.inputs['Normal'])
        else:
            links.new(tex.outputs[0],bs.inputs['Roughness'])
            tex['pd_map']='roughness'


def fingerprint(o):
    from .live import geometry,digest,array,pixels
    from .history import material_key
    m=o.data
    g=geometry(m)
    uv=[array(u.data,'uv',2) for u in m.uv_layers]
    props=[]
    for mod in o.modifiers:
        props.append([(p.identifier,str(getattr(mod,p.identifier))) for p in mod.bl_rna.properties
                      if p.type in ('FLOAT','INT','BOOLEAN','ENUM','STRING') and not p.is_readonly])
    materials=[]
    for mat in m.materials:
        if not mat or not mat.node_tree:
            return None
        materials.append((mat.session_uid,material_key(mat,digest,pixels)))
    return o.session_uid,m.session_uid,digest(g['v'],g['f'],g['mask'],*uv),props,materials,tuple(map(tuple,o.matrix_world)),o.parent.session_uid if o.parent else None


def commit(obj,job,result,rollback):
    from .live import geometry
    from .after import changed
    if bpy.context.mode!='OBJECT':
        return dict(state='waiting',reason='Waiting for Object mode')
    spec=job['options']['design']
    name=spec['name']
    if rollback:
        o=bpy.context.scene.objects.get(name)
        if (not job.get('applied') or job.get('reverted') or not o or o.type!='MESH'
                or o.children or o.data.users!=1 or o.data.shape_keys or o.vertex_groups
                or fingerprint(o)!=job['created']):
            raise ValueError('Generated object changed or unavailable. Preserved edits.')
        bpy.data.objects.remove(o,do_unlink=True)
        job['reverted']=True
        changed()
        return dict(state='reverted')
    if name in bpy.data.objects:
        raise ValueError('Object name already used')
    snapshot(obj,job,geometry(obj.data))
    if result.get('triangle_pairs',[0,0])[1] and not job['options'].get('confirmed'):
        raise ValueError('Intersections remain. Adjust the band or review and confirm.')
    with np.load(job['path']/'shell.npz') as src:
        p,q,uv=src['v'],src['faces'],src['uv']
    caps=[]
    if 'locks' in result:
        n=result['sides']
        for i in range(0,len(p),n*(result['steps']+1)):
            caps.extend((list(range(i,i+n))[::-1],list(range(i+n*result['steps'],i+n*(result['steps']+1)))))
    m=bpy.data.meshes.new(name)
    o=bpy.data.objects.new(name,m)
    try:
        m.from_pydata(p.tolist(),[],q.tolist()+caps)
        if m.validate():
            raise ValueError('Invalid generated mesh')
        layer=m.uv_layers.new(name='PD flow')
        coords=uv.reshape(-1,2)
        if caps:
            coords=np.vstack([coords,np.load(job['path']/'caps.npy')])
        layer.data.foreach_set('uv',coords.astype('f').ravel())
        m.polygons.foreach_set('use_smooth',np.ones(len(m.polygons),bool))
        mat=bpy.data.materials.new(name)
        m.materials.append(mat)
        material(mat,job,result)
        if result['thickness']:
            solid=o.modifiers.new('Fabric gauge','SOLIDIFY')
            solid.offset=1
            solid.thickness=result['thickness']
            bevel=o.modifiers.new('Hem softness','BEVEL')
            bevel.width=solid.thickness*.32
            bevel.segments=3
        o.parent=obj
        o['paintdrop_design']=json.dumps(spec)
        bpy.context.collection.objects.link(o)
        bpy.context.view_layer.update()
        job['created']=fingerprint(o)
    except Exception:
        bpy.data.objects.remove(o,do_unlink=True)
        if not m.users:
            bpy.data.meshes.remove(m)
        raise
    job['applied']=True
    changed()
    return dict(state='applied',object=name,triangles=len(m.loop_triangles))


def learn(job):
    """Only learn a robust overall size correction, never store a person's mesh."""
    from .live import geometry
    cfg=job['options']
    spec=cfg['design']
    o=bpy.context.scene.objects.get(spec['name'])
    if not o or o.session_uid!=job['created'][0] or o.data.session_uid!=job['created'][1] or o.mode!='OBJECT':
        raise ValueError('Choose the original generated mesh in Object mode')
    with np.load(job['path']/'shell.npz') as initial:
        before=initial['v']
        faces=initial['faces']
    now=geometry(o.data)['v']
    if (now.shape!=before.shape or len(o.data.polygons)<len(faces) or
            not np.array_equal([p.vertices[:] for p in o.data.polygons[:len(faces)]],faces)):
        raise ValueError('Topology changed. Cannot infer the correction.')
    settings={k:spec[k] for k in ('wear','paint','depth','twist','taper','hem_mm','tilt','fit') if k in spec}
    units=spec.get('mm_per_unit',1000)
    if cfg['action']=='garment':
        settings['thickness_mm']=next((float(np.clip(m.thickness*units,.1,30)) for m in o.modifiers
                                       if m.type=='SOLIDIFY'),2.)
        if spec.get('fit')=='panel':
            settings['gap_mm']=spec.get('gap_mm',3)
            return settings
        n=int(spec.get('sides',80))
        angle=np.arange(len(now))*2*np.pi/n
        offset=((now-before)[:,:2]*np.stack([np.sin(angle),-np.cos(angle)],1)).sum(1)
        gap=spec.get('gap_mm',{'tight':2,'fitted':5,'loose':13,'flowing':18,'strap':3}[spec.get('fit','fitted')])
        settings['gap_mm']=round(float(np.clip(gap+np.median(offset)*units,.1,120)),3)
    else:
        n=int(spec.get('sides',12))
        def width(p):
            rings=p.reshape(-1,n,3)
            return np.linalg.norm(rings-rings.mean(1,keepdims=True),axis=2).mean(1)
        scale=np.median(width(now)/np.maximum(width(before),1.e-8))
        settings['width_mm']=round(float(np.clip(spec.get('width_mm',19)*scale,.25,250)),3)
    return settings


def curve_guides(obj,name):
    """Sample user-drawn paths in head space. The source curve stays editable."""
    from mathutils.geometry import interpolate_bezier
    curve=bpy.context.scene.objects.get(name)
    if not curve or curve.type!='CURVE' or curve.mode!='OBJECT':
        raise ValueError('Use an existing Curve in Object mode')
    matrix=obj.matrix_world.inverted()@curve.matrix_world
    lines=[]
    for spline in curve.data.splines:
        if spline.use_cyclic_u:
            raise ValueError('Use open splines from roots to tips')
        if spline.type=='BEZIER':
            points=list(spline.bezier_points)
            samples=[]
            if len(points)>32:
                raise ValueError('Use at most 32 Bezier control points')
            for a,b in zip(points,points[1:]):
                samples.extend(interpolate_bezier(a.co,a.handle_right,b.handle_left,b.co,5)[:-1])
            samples.append(points[-1].co)
        elif spline.type=='POLY':
            samples=[p.co.to_3d() for p in spline.points]
        else:
            raise ValueError('Choose Bezier or polyline splines')
        if not 2<=len(samples)<=128 or len(lines)>=256:
            raise ValueError('Use 2-128 samples and at most 256 paths')
        lines.append(dict(points=[list(matrix@p) for p in samples]))
    return lines


def budget(obj,cfg):
    """Report the actual evaluated triangle count without modifying the asset."""
    deps=bpy.context.evaluated_depsgraph_get()
    rows=[]
    for part in asset_parts(obj,cfg):
        ob=part.evaluated_get(deps)
        if part.type=='CURVE':
            try:
                evaluated=len(ob.to_mesh().loop_triangles)
                base=0
            finally:
                ob.to_mesh_clear()
        else:
            base=len(part.data.loop_triangles)
            evaluated=len(ob.data.loop_triangles)
        rows.append((part.name,base,evaluated))
    total=sum(row[2] for row in rows)
    return dict(base=sum(row[1] for row in rows),evaluated=total,target=120000,limit=150000,
                over_limit=max(total-150000,0),over_target=max(total-120000,0),
                parts=len(rows),largest=sorted(rows,key=lambda r:-r[2])[:8],
                note='Viewport triangles with converted curves. Count all export parts and check the export copy separately.')

def asset_parts(obj,cfg):
    for name in dict.fromkeys([obj.name]+cfg.get('parts',[])):
        ob=bpy.context.scene.objects.get(name)
        if not ob or ob.type not in ('MESH','CURVE') or ob.mode!='OBJECT':
            raise ValueError('Choose named mesh or curve parts in Object mode')
        yield ob


def bake_snapshot(obj,job):
    """No live object references are handed to the worker or the export."""
    deps=bpy.context.evaluated_depsgraph_get()
    root=job['path']
    meta={}
    temp=[]
    try:
        for part in asset_parts(obj,job['options']):
            evaluated=part.evaluated_get(deps)
            mesh=bpy.data.meshes.new_from_object(evaluated,preserve_all_data_layers=True,depsgraph=deps)
            temp.append(mesh)
            if not mesh.loop_triangles:
                raise ValueError('No surface on '+part.name)
            for i,slot in enumerate(evaluated.material_slots):
                if slot.link=='OBJECT':
                    mesh.materials[i]=slot.material
            meta[part.name]=[mesh.name,list(map(list,evaluated.matrix_world))]
        bpy.data.libraries.write(str(root/'sources.blend'),set(temp),path_remap='ABSOLUTE')
        (root/'snapshot.json').write_text(json.dumps(meta))
    finally:
        for mesh in temp:
            if not mesh.users:
                bpy.data.meshes.remove(mesh)
