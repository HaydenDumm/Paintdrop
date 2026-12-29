"""Contact-conditioned fit on a Studio copy and artist controls for live garments."""
import math
import bpy
import numpy as np
from . import clothing as cf, forms, layers, motion, playback, tailor
from .portrait import bounded, apply_keys


def settings(options):
    return {k: tailor.number(options, k, default, 0., upper)
            for k, default, upper in (('tension', .55, 1.), ('looseness', .2, 1.),
                                      ('thickness_mm', 1.4, 10.), ('weight', .45, 1.))}


def _mesh(obj):
    item = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mat = np.array(item.matrix_world)
    v = forms.field(item.data.vertices) @ mat[:3, :3].T + mat[:3, 3]
    if len(v) != len(obj.data.vertices) or not np.isfinite(v).all():
        raise ValueError("Use stable garment topology for " + obj.name)
    return v


def _spread(x, f, rings):
    return np.column_stack([forms.smooth(k, f, rings) for k in x.T])


def _unit(x):
    return x / np.maximum(1.e-9, np.linalg.norm(x, axis=1, keepdims=True))


def _regions(obj, rig, spec, hit):
    """Partition the cloth by distance to articulated segments, not left/right names."""
    v, _ = motion.local(obj, rig)
    regions = {}
    for name, b in motion.mapped(rig, spec).items():
        if name[:-1] not in ('thigh', 'uarm', 'farm', 'shin'):
            continue
        a = np.array(b.head_local)
        axis = np.array(b.tail_local) - a
        t = np.clip((v-a) @ axis / max(1.e-9, axis @ axis), 0., 1.)
        distance = np.linalg.norm(v - a - t[:, None]*axis, axis=1)
        regions[b.name] = np.exp(-((distance/max(.001, .45*b.length))**2))
    total = sum(regions.values())
    return {k: q/np.maximum(.04, total) for k, q in regions.items() if (hit @ q) > .4}


def _contacts(objects, pairs, poses, pose, mm, n):
    """Collect measurements and training masks in one pass without replaying the rig."""
    pose({})
    base = {k: _mesh(o) for k, o in objects.items()}
    values = {k: np.zeros(len(p)) for k,p in base.items()}
    folds = {k: np.zeros_like(w) for k,w in values.items()}
    before = []
    for i, (label, rotations) in enumerate(poses):
        pose(rotations)
        # Hold odd clip samples out, even when their contact count is high.
        if i == 0 or (i >= n and (i-n)%2):
            counts = playback.measure(objects,pairs)
            data = {a+'/'+b:v for (a,b),v in zip(pairs,counts) if v}
        else:
            data = {}
            deps = bpy.context.evaluated_depsgraph_get()
            pos = {k: _mesh(o) for k,o in objects.items()}
            faces = {k: forms.faces(o.evaluated_get(deps)) for k,o in objects.items()}
            trees = {k: forms.tree(v, faces[k]) for k,v in pos.items()}
            for a,b in pairs:
                overlap = trees[a].overlap(trees[b])
                if not overlap:
                    continue
                data[a+'/'+b] = len(overlap)
                left,right = np.asarray(overlap).T
                p, q = faces[a][left], faces[b][right]
                # Distant hands passing through a jacket in the animation
                # count in the metric but must not inflate the torso.
                distance = np.linalg.norm(base[a][p].mean(1)-base[b][q].mean(1),axis=1)*mm
                near = distance < 380.
                values[a][np.unique(p[near])] += 1.
                values[b][np.unique(q[near])] += 1.
                # Local edge strain only. Long-range self-contact must not
                # imprint phantom folds across free cloth.
                ib = q[distance<42.]
                if len(ib):
                    other = np.roll(ib,1,axis=1)
                    span = np.linalg.norm(pos[b][ib] - pos[b][other],axis=2)
                    rest = np.linalg.norm(base[b][ib] - base[b][other],axis=2)
                    compression = np.maximum(0., 1.-span/np.maximum(rest,1.e-6))
                    np.maximum.at(folds[b], ib, compression)
        before.append(dict(label=label,crossings=sum(data.values()),pairs=data))
    pose({})
    return before, values, folds


def _drive(key, rig, bone):
    """Quaternion magnitude is signed-axis independent and continuous at rest."""
    driver = key.driver_add('value').driver
    driver.type = 'SCRIPTED'
    var = driver.variables.new()
    var.type = 'TRANSFORMS'
    var.name = 'w'
    t = var.targets[0]
    t.id = rig
    t.bone_target = bone
    t.transform_space = 'LOCAL_SPACE'
    t.rotation_mode = 'QUATERNION'
    t.transform_type = 'ROT_W'
    driver.expression = '1-(1-min(1,max(0,(1-w*w-0.003)/0.15)))**2'


def _build(obj, body, rig, spec, opt, weights, compression):
    v, f = forms.coords(obj), forms.faces(obj)
    mm = cf._scale(obj)*1000
    spread = 4 + round(opt['tension']*5)
    mask = forms.bounds(obj, v, dict(action='studio',design=spec['drape'].get('masks',{}).get(obj.name,{})))
    w = np.minimum(1., forms.smooth(np.minimum(1.,weights/2.),f,spread)*2.3)*mask
    if not w.any():
        return []
    if obj == body:
        normal = -forms.anatomy._field(v,f)[0]
        rise = tailor.number(spec['drape'],'compression_mm',8.,0.,12.)
        # Only compress skin actually covered by the nominated layers.
        # Raycast in rest space along the outward skin normal. Smooth the
        # zone inwards but keep the exposed side of the opening fixed.
        rows = []
        ids = np.flatnonzero(forms.smooth((w>0.).astype(float),f,3)>0.)
        rays = _unit(_spread(normal,f,3))
        for a,b in spec['checks']:
            if a!=obj.name:continue
            g=forms.guide(obj,bpy.data.objects[b])
            # Sample the raw and faired normal across creases where the
            # original triangle fan can point into the neighbouring limb.
            rows.append([min(g.ray_cast(v[i],-n[i],42./mm)[3] or 1.e6
                             for n in (normal,rays))*mm for i in ids])
        cover = np.zeros_like(w)
        cover[ids] = forms.ramp(41.,22.,np.min(rows,axis=0))
        w *= np.minimum(cover,forms.smooth(cover,f,4)*1.2)
    else:
        guide = forms.guide(obj,body)
        normal = np.array([tuple(guide.find_nearest(q)[1]) for q in v])
        rise = 1.65+.5*opt['thickness_mm']+3.*opt['looseness']
        region = forms.smooth(compression,f,3).clip(0.,.35)/.35
        phase = (v[:,2]+.14*v[:,1])*mm*math.tau/(46.+30.*opt['weight'])
        rise += region*(.6+.4*np.cos(phase))*(1.-opt['tension'])*2.2
    normal = _unit(_spread(normal, f, 3))
    delta = normal*(w*rise/mm)[:,None]
    keys = {}
    drivers = {}
    for bone, region in _regions(obj,rig,spec,w).items():
        name = 'PD | Contact ' + str(len(keys))
        d = bounded(v, f, delta*region[:,None])
        if np.max(np.linalg.norm(d,axis=1))*mm < .1:
            continue
        keys[name] = d
        drivers[name] = bone
    if not keys:
        return []
    apply_keys(obj,keys,False)
    result = []
    for name, bone in drivers.items():
        k = obj.data.shape_keys.key_blocks[name]
        _drive(k,rig,bone)
        result.append(k)
    return result



def _prune(objects, created, pairs, poses, pose, n, prior, after):
    """Remove pressure around a failing pair on the training frames only."""
    affected = {}
    for i, (label, rotations) in enumerate(poses):
        if i >= n and (i-n)%2:
            continue
        changed = [(a,b) for a,b in pairs
                   if after[i]['pairs'].get(a+'/'+b,0)>prior[i]['pairs'].get(a+'/'+b,0)]
        if not changed:
            continue
        pose(rotations)
        for a,b in changed:
            va, vb = (_mesh(objects[k]) for k in (a,b))
            fa, fb = (forms.faces(objects[k]) for k in (a,b))
            hits = forms.tree(va, fa).overlap(forms.tree(vb, fb))
            if not hits:
                continue
            left, right = np.asarray(hits).T
            for k,rows in ((a,fa[left]),(b,fb[right])):
                if k in created:
                    affected.setdefault(k,set()).update(np.unique(rows))
    pose({})
    for name, indices in affected.items():
        obj = objects[name]
        f = forms.faces(obj)
        v = forms.coords(obj)
        mask = np.zeros(len(v))
        mask[list(indices)] = 1.
        for _ in range(2):
            mask[np.unique(f[mask[f].max(1)>0])] = 1.
        permit = 1.-np.minimum(1.,forms.smooth(mask,f,6)*1.75)
        for key in created[name]:
            base = forms.field(key.relative_key.data)
            d = (forms.field(key.data)-base)*permit[:,None]
            key.data.foreach_set('co',(base+bounded(v,f,d)).astype('f').ravel())
        obj.data.update()
    bpy.context.view_layer.update()
    return {k:len(v) for k,v in affected.items()}

def _totals(rows, pairs):
    return {'/'.join(k):sum(r['pairs'].get('/'.join(k), 0) for r in rows) for k in pairs}


_BEFORE = 'PD | Preserve garment keys'
_AFTER = 'PD | Restore garment keys'
_BASE = '_pd_drape_reference'
_SHIFT = '_pd_drape_shape'
_FLAG = '_pd_drape_link'


def _compensate(obj, strength):
    """Carry gesture and key deltas through Surface Deform at full amplitude.

    Its blend scales a garment's own key displacement by (1 - strength).
    Capture the difference from bind geometry before it runs. Add the missing
    strength fraction back before skinning. This also handles future keys.
    """
    mod = cf.modifier(obj)
    if obj.get(_FLAG):
        if not obj.modifiers.get(_AFTER) or not managed(obj,obj.modifiers[_AFTER]):
            raise ValueError('Check the garment key helpers')
        obj.modifiers[_AFTER].node_group.nodes['Influence'].inputs['Scale'].default_value = strength
        return
    if not mod or obj.modifiers[0] != mod or not cf.single_source(obj):
        raise ValueError('Use an unshared garment with its binding first')
    if obj.modifiers.get(_BEFORE) or obj.modifiers.get(_AFTER) or any(
            obj.data.attributes.get(k) for k in (_BASE,_SHIFT)):
        raise ValueError('Check the existing garment key helpers')
    att = obj.data.attributes.new(_BASE,'FLOAT_VECTOR','POINT')
    att.data.foreach_set('vector',forms.coords(obj).astype('f').ravel())
    obj[_FLAG] = {}
    try:
        for pre, name in ((True,_BEFORE),(False,_AFTER)):
            m = obj.modifiers.new(name,'NODES')
            obj[_FLAG][name] = int(m.persistent_uid)
            tree = bpy.data.node_groups.new(name,'GeometryNodeTree')
            tree[_FLAG] = int(m.persistent_uid)
            m.node_group = tree
            for io in ('INPUT','OUTPUT'):
                tree.interface.new_socket(name='Geometry',in_out=io,socket_type='NodeSocketGeometry')
            def node(kind,x,y=0):
                q = tree.nodes.new(kind)
                q.location = (x,y)
                return q
            wire = tree.links.new
            geo = node('NodeGroupInput',-500,250).outputs[0]
            out = node('NodeGroupOutput',500,250).inputs[0]
            att = node('GeometryNodeInputNamedAttribute',-500,-150)
            att.data_type = 'FLOAT_VECTOR'
            att.inputs['Name'].default_value = _BASE if pre else _SHIFT
            vec = node('ShaderNodeVectorMath',-200,0)
            if pre:
                vec.operation = 'SUBTRACT'
                wire(node('GeometryNodeInputPosition',-500,40).outputs[0],vec.inputs[0])
                wire(att.outputs['Attribute'],vec.inputs[1])
                store = node('GeometryNodeStoreNamedAttribute',70,250)
                store.data_type = 'FLOAT_VECTOR'
                store.domain = 'POINT'
                store.inputs['Name'].default_value = _SHIFT
                wire(geo,store.inputs['Geometry'])
                wire(vec.outputs[0],store.inputs['Value'])
                wire(store.outputs['Geometry'],out)
            else:
                vec.operation = 'SCALE'
                vec.name = 'Influence'
                wire(att.outputs['Attribute'],vec.inputs[0])
                vec.inputs['Scale'].default_value = strength
                move = node('GeometryNodeSetPosition',20,250)
                wire(geo,move.inputs['Geometry'])
                wire(vec.outputs[0],move.inputs['Offset'])
                remove = node('GeometryNodeRemoveAttribute',250,250)
                remove.inputs['Name'].default_value = _SHIFT
                wire(move.outputs['Geometry'],remove.inputs['Geometry'])
                wire(remove.outputs['Geometry'],out)
            obj.modifiers.move(len(obj.modifiers)-1,0 if pre else 2)
        obj.data.update()
        bpy.context.view_layer.update()
    except Exception:
        release(obj)
        raise


def managed(obj, modifier):
    ids = obj.get(_FLAG, {})
    return (modifier.type == 'NODES' and modifier.name in (_BEFORE,_AFTER)
            and hasattr(ids,'get') and ids.get(modifier.name) == modifier.persistent_uid)


def release(obj):
    if _FLAG not in obj:
        return
    for m in reversed(list(obj.modifiers)):
        if managed(obj,m):
            tree = m.node_group
            owned = tree and tree.get(_FLAG) == m.persistent_uid
            obj.modifiers.remove(m)
            if owned and not tree.users:
                bpy.data.node_groups.remove(tree)
    att = obj.data.attributes.get(_BASE)
    if att:
        obj.data.attributes.remove(att)
    del obj[_FLAG]


def finish(obj, fit, keep):
    """Flatten only our first three modifiers. Keep all user keys and modifiers."""
    if (len(obj.modifiers)<3 or obj.modifiers[1]!=fit or
            not all(managed(obj,obj.modifiers[i]) for i in (0,2))):
        raise ValueError('Restore the original key helpers around the binding first')
    if keep:
        if obj.data.users!=1 or not fit.target or not fit.is_bound or not all(
                item.show_viewport for item in list(obj.modifiers)[:3]):
            raise ValueError('Use a single-user garment with its fit enabled')
        later = [(m,m.show_viewport) for m in list(obj.modifiers)[3:]]
        try:
            for m,_ in later:
                m.show_viewport = False
            bpy.context.view_layer.update()
            data = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
            delta = forms.field(data.vertices) - forms.coords(obj)
            if not np.isfinite(delta).all():
                raise ValueError('Non-finite garment fit')
        finally:
            for m,show in later:
                m.show_viewport = show
        if obj.data.shape_keys:
            for key in obj.data.shape_keys.key_blocks:
                co = forms.field(key.data)
                key.data.foreach_set('co',(co+delta).astype('f').ravel())
            coords = forms.field(obj.data.shape_keys.reference_key.data)
        else:
            coords = forms.field(obj.data.vertices)+delta
        obj.data.vertices.foreach_set('co',coords.astype('f').ravel())
        obj.data.update()
    release(obj)
    obj.modifiers.remove(fit)


def _validate_support(support,cloth):
    chain = {cloth}
    while support:
        if support in chain:
            raise ValueError('Circular clothing support')
        chain.add(support)
        mod = cf.modifier(support)
        if not mod or not mod.target:
            break
        support = mod.target.get(cf.OWNER,mod.target)


def _bind(support, cloth, strength):
    """Bind the sculpt, excluding pose drivers from the rest guide.

    The hidden object shares its mesh with the sculpt. Pinning the reference key
    on that object only keeps animated corrective keys from moving the outfit
    twice. Changing an existing guide would invalidate earlier bindings.
    """
    _validate_support(support,cloth)
    earlier = any(cf.guide_for(o,support) for o in bpy.data.objects)
    cf.bind(support,[cloth],strength=strength,layered=True)
    mod = cf.modifier(cloth)
    guide = mod.target
    if not earlier and cf.guide_for(guide,support):
        try:
            with bpy.context.temp_override(object=cloth,active_object=cloth):
                bpy.ops.object.surfacedeform_bind(modifier=mod.name)
                guide.active_shape_key_index = 0
                guide.show_only_shape_key = True
                bpy.context.view_layer.update()
                bpy.ops.object.surfacedeform_bind(modifier=mod.name)
                if not mod.is_bound:
                    raise ValueError('Cannot follow the rest shape on '+cloth.name)
        except Exception:
            cf.finish(cloth,False)
            raise
    try:
        _compensate(cloth,strength)
    except Exception:
        cf.finish(cloth,False)
        raise


def controls(garment, body, options, apply=True):
    """Update a chosen layer in Object mode. The body can itself be a bound shirt."""
    opt = settings(options)
    p, support = cf._mesh(garment.name), cf._mesh(body.name)
    _validate_support(support,p)
    if p == support or cf._rig(p) != cf._rig(support):
        raise ValueError('Select two different meshes using the same armature')
    if p.modifiers.get(layers.RIGID) or p.get(cf.OWNER):
        raise ValueError('Choose a flexible garment')
    fit = cf.modifier(p)
    if fit and (not fit.is_bound or not fit.target or fit.target.get(cf.OWNER, fit.target) != support):
        raise ValueError('Choose the current support or release the existing binding')
    if not fit and (not cf.single_source(p) or not cf.single_source(support) or
                    any(m.type in ('SURFACE_DEFORM','CLOTH','MULTIRES','SOFT_BODY','MESH_DEFORM')
                        for m in p.modifiers)):
        raise ValueError('Use an unshared garment and support with no existing simulation')
    cloth = next((m for m in p.modifiers if m.type == 'CLOTH'), None)
    if cloth and (cloth.point_cache.is_baked or cloth.point_cache.use_external):
        raise ValueError('Free the existing cloth cache before changing the fit')
    tailored = bool(p.get(tailor.BODY))
    if tailored and (not fit or p[tailor.BODY] != support):
        raise ValueError('Check the fitted shirt link before tuning')
    # The snug zone follows the support even on loose garments. Existing
    # painted hem and pin masks remain editable in Blender.
    taut = opt['tension'] * (1. - .88*opt['looseness'])
    strength = 1. if tailored else .45 + .55*taut
    if tailored:
        tailor.tune(p, dict(tightness=taut), False)
    shell = p.modifiers.get(cf.SHELL)
    if shell and shell.type != 'SOLIDIFY':
        raise ValueError('Check the fabric thickness modifier')
    mm = 1000*cf._scale(p)
    gauge = opt['thickness_mm']
    owned = not any(m.type == 'SOLIDIFY' and m != shell for m in p.modifiers)
    loops = forms.field(p.data.loops,'edge_index',1,'i').ravel()
    counts = np.bincount(loops, minlength=len(p.data.edges))
    # A closed garment or an artist's custom shell must not be doubled.
    add = owned and not shell and not p.data.shape_keys and gauge > 0 and (counts == 1).any() and counts.max() <= 2
    mode = 'existing' if shell else ('panel' if add else 'preserved')
    report = dict(state='adjusted' if apply else 'preview', garment=p.name,
                  support=support.name, simulation=bool(cloth), follow=round(strength,3),
                  shell=mode, **opt)
    if not apply:
        return report
    if not fit:
        _bind(support,p,strength)
        fit = cf.modifier(p)
    if tailored:
        tailor.tune(p,dict(tightness=taut),True)
    if p.get(_FLAG):
        _compensate(p,strength)
    fit.strength = strength
    if cloth:
        s = cloth.settings
        s.mass = .05 + .6*opt['weight']
        s.tension_stiffness = 6. + 52.*opt['tension']
        s.compression_stiffness = 4. + 36.*taut
        s.shear_stiffness = 3. + 18.*taut
        s.bending_stiffness = .08 + 6.*taut**2
        cloth.collision_settings.use_collision = True
        cloth.collision_settings.distance_min = max(.001, (.5+.5*gauge)/mm)
    if add:
        shell = p.modifiers.new(cf.SHELL,'SOLIDIFY')
        shell.offset = 1.
        shell.use_rim = True
        shell.thickness_clamp = .65
    if shell:
        # Preserve the raised fold ratio on a cut shirt.
        shell.thickness = gauge/mm*(1.75 if shell.vertex_group == 'PD fold' else 1.)
        shell.show_viewport = shell.show_render = bool(gauge)
    p.data.update()
    bpy.context.view_layer.update()
    return report


def _bake(parts, rig, options):
    """Resolve live panels before training on their final skinned topology."""
    from . import rig_review
    if not bpy.app.background:
        raise ValueError('Bake on a detached copy')
    steps = int(tailor.number(options,'settle_frames',0,0,48))
    panels = tailor.freeze(parts,rig,steps)
    frozen = []
    # Blender's Apply Modifier refuses a keyed garment. Translate each key
    # by the rest-space fit delta to keep UVs, rig, drivers and relative keys.
    pending = [o for o in parts if cf.modifier(o)]
    while pending:
        ready = [o for o in pending if not any(cf.guide_for(g,o) for g in bpy.data.objects)]
        if not ready:
            raise ValueError('Include the outer layers in the Studio selection')
        for obj in ready:
            mod = cf.modifier(obj)
            if obj.data.shape_keys and not obj.get(_FLAG):
                if (obj.modifiers[0] != mod or obj.data.users != 1 or not mod.is_bound or
                    any(m != mod and m.type != 'ARMATURE' for m in obj.modifiers)):
                    raise ValueError('Use a single keyed panel with just the binding and armature')
                bpy.context.view_layer.update()
                data = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
                delta = forms.field(data.vertices) - forms.coords(obj)
                cf.finish(obj,False)
                for key in obj.data.shape_keys.key_blocks:
                    v = forms.field(key.data)
                    key.data.foreach_set('co',(v+delta).astype('f').ravel())
                obj.data.vertices.foreach_set('co',forms.field(obj.data.shape_keys.reference_key.data).ravel())
                obj.data.update()
            else:
                guard = obj.modifiers.get('Paintdrop | Outside guard')
                if guard:
                    obj.modifiers.remove(guard)
                cf.finish(obj,True)
            pending.remove(obj)
            frozen.append(obj.name)
    rig_review.bake(parts,cf)
    report = dict(panels=panels, fits=frozen)
    if 'target' in options:
        goal = int(tailor.number(options,'target',120000,100,150000))
        protect = list(set(options.get('protect',[]))|{parts[0].name})
        report['triangles'] = rig_review.budget(parts, goal, protect)
        if sum(x[1] for x in report['triangles'].values()) > goal:
            raise ValueError('Unable to meet the target without reducing protected or keyed pieces')
    bpy.context.view_layer.update()
    return report


def _plan(parts, cfg):
    """Work only with the named layers. Explicit supports override role heuristics."""
    pairs = cfg.get('checks')
    options = cfg['drape']
    body = parts[0]
    requested = options.get('garments',[])
    allowed = {o.name:o for o in parts}
    if requested and (body.name in requested or set(requested)-allowed.keys()):
        raise ValueError("List only selected garments")
    if not pairs:
        if not requested:
            raise ValueError('Specify checks or drape.garments')
        rows = layers.plan(body,[allowed[k] for k in requested],options)
        pairs = [[row['support'],row['part']] for row in rows]
    if not 1 <= len(pairs) <= 24 or any(not isinstance(pair,(tuple,list)) or len(pair)!=2
                                        or not all(isinstance(k,str) for k in pair) for pair in pairs):
        raise ValueError('Use 1 to 24 inner/outer pairs')
    if len(set(map(tuple,pairs)))!=len(pairs):
        raise ValueError('Remove duplicate drape checks')
    names = set(n for row in pairs for n in row)
    if names - allowed.keys() or any(a==b or b==body.name for a,b in pairs):
        raise ValueError('Use selected inner/outer layers with the body inside')
    objects = {k:o for k,o in allowed.items() if k in names}
    if any(cf._rig(o)!=cfg['rig'] for o in objects.values()):
        raise ValueError('Use a single character armature for all contact pairs')
    pending = {b for a,b in pairs}
    order = []
    while pending:
        ready = sorted(k for k in pending if not any(a in pending for a,b in pairs if b==k))
        if not ready:
            raise ValueError('Circular contact order')
        for k in ready:
            choices = [a for a,b in pairs if b==k]
            source = options.get('supports',{}).get(k, next((a for a in choices if a!=body.name), choices[0]))
            if source not in choices:
                raise ValueError('Supports must be selected inner layers')
            order.append((source,k))
            pending.remove(k)
    return pairs, objects, order


def _sum(rows, n):
    return [sum(r['crossings'] for r in chunk)
            for chunk in (rows[:1],rows[1:n],rows[n::2],rows[n+1::2])]



def _belt_response(objects, body, rig, spec, weights, poses, pose, guards, before):
    """Take pressure off a waist strap as a bent thigh approaches it.

    A narrow strap at the iliac crest needs a few millimetres of outward
    travel. With the knee above the hip, the main collision is instead the
    mid-thigh hitting the waistband. Let the leg open to the side slightly,
    moving skin and denim together without flattening either cross section.
    """
    options = spec['drape']
    pairs = spec['checks']
    roles = {**spec.get('roles',{}), **options.get('roles',{})}
    def role(k):
        return roles.get(k, layers.classify(objects[k]))
    straps = [(a,b) for a,b in pairs if role(b) in ('strap','belt') and
              role(a) in ('denim','trousers','pants') and
              any(x==body.name and y==a for x,y in pairs) and weights[b].any()]
    if not options.get('belts',True) or not straps:
        return before, {}, {}
    bones = motion.mapped(rig,spec)
    if not all(k in bones for k in ('thighL','thighR','hips')):
        return before, {}, {}
    if any(o.data.shape_keys and any(k.name.startswith('PD | Belt ') for k in o.data.shape_keys.key_blocks)
           for o in objects.values()):
        return before, {}, dict(existing=True)
    gap = tailor.number(options,'belt_mm',4.,0.,6.)
    travel = tailor.number(options,'belt_turn_mm',22.,0.,24.)
    forward = 1 if spec.get('forward','+Y') == '+Y' else -1
    scale = cf._scale(rig)*1000
    pose({})
    plans = {}
    pivot = bones['hips'].head_local.x
    for side in 'LR':
        bone = bones['thigh'+side]
        length = bone.length
        sign = np.sign(bone.head_local.x - pivot)
        if not sign or length<1.e-6:
            continue
        for a,b in straps:
            coords, _ = motion.local(objects[b], rig)
            x = (coords[:,0]-pivot)*sign/length
            z = (coords[:,2]-bone.head_local.z)/length
            # Reject ankle, chest and shoulder straps even when named "belt".
            if abs(np.median(z))>.42 or np.ptp(z)>.65:
                continue
            hit = (weights[b]>0.) & (x>.02)
            if not hit.any():
                continue
            # Only lift a strap with a contact during ordinary hip flexion.
            # A close waistband can be threaded through fixed belt loops.
            flex = [math.degrees(rot[bone.name].to_quaternion().angle)
                    for i,(row,(_,rot)) in enumerate(zip(before,poses))
                    if (i<guards or (i-guards)%2==0) and
                    row['pairs'].get(a+'/'+b,0) and bone.name in rot]
            if gap and any(25<t<80 for t in flex) and np.any(hit & (x>.30) & (z<.22)):
                band = forms.ramp(.25,.35,x)*forms.ramp(.28,.08,z)
                plans[b,side] = (band,min(gap,.012*length*scale),25,45)
            if not travel:
                continue
            if any(t>90 for t in flex):
                for k in (body.name,a):
                    q,_ = motion.local(objects[k],rig)
                    side_x = (q[:,0]-pivot)*sign/length
                    depth = (bone.head_local.z-q[:,2])/length
                    band = (forms.ramp(.005,.14,side_x)*forms.ramp(.04,.32,depth)*
                            forms.ramp(1.,.58,depth))
                    plans[k,side] = (band,min(travel,.055*length*scale),90,105)
    if not plans:
        return before, {}, {}
    created = {}
    for (k,side),(band,amount,start,end) in plans.items():
        obj = objects[k]
        v = forms.coords(obj)
        mask = options.get('masks',{}).get(k,{})
        band *= forms.bounds(obj,v,dict(action='studio',design=mask))
        _, inverse = motion.local(obj,rig)
        bone = bones['thigh'+side]
        direction = np.sign(bone.head_local.x-pivot)
        delta = (band*direction*amount/scale)[:,None]*inverse[:3,0]
        name = 'PD | Belt relief '+side
        if not np.any(delta):
            continue
        apply_keys(obj,{name:bounded(v,forms.faces(obj),delta)},False)
        key = obj.data.shape_keys.key_blocks[name]
        motion.drive(key,rig,bone.name,end,(forward,0,0),start)
        created.setdefault(k,[]).append(key)
    bpy.context.view_layer.update()
    after = playback.evaluate(objects,pairs,poses,pose)
    old, new = _totals(before,pairs), _totals(after,pairs)
    # Validate all layers and every split. A belt improvement cannot mask
    # a regression in the body or jacket.
    accepted = (all(new[k]<=old[k] for k in old) and
                all(b<=a for a,b in zip(_sum(before,guards),_sum(after,guards))) and
                any(new[a+'/'+b]<old[a+'/'+b] for a,b in straps))
    report = dict(accepted=accepted, proposed={a+'/'+b:[old[a+'/'+b],new[a+'/'+b]] for a,b in straps})
    if not accepted:
        for k,keys in created.items():
            playback.undo(objects[k],keys)
        return before, {}, report
    return after, created, report


def run(cfg):
    """Fit contact correctives on alternating samples, validating unseen frames."""
    if not bpy.app.background:
        raise ValueError("Use a Studio copy for animation fitting")
    parts, rig = cfg['parts'], cfg['rig']
    if not rig or not parts or cf._rig(parts[0])!=rig:
        raise ValueError("Select a skinned body and its garments")
    options = cfg['drape']
    if options is True:
        options = {}
    if not isinstance(options,dict):
        raise ValueError('Provide drape as an options object')
    cfg = dict(cfg,drape=options)
    opt = settings(options)
    body = parts[0]
    pairs, objects, order = _plan(parts,cfg)
    cfg['checks'] = pairs
    record = cfg.get('motion')
    samples = playback.decode(rig,record,cfg.get('forward','+Y'),cfg.get('bones')) if record else []
    guards = [('neutral',{})] + playback.sweep(rig,cfg)
    poses = guards + samples
    mm = 1000*bpy.context.scene.unit_settings.scale_length
    report = dict(guards=len(guards), clip_count=len(samples), settings=dict(opt,
                  compression_mm=tailor.number(options,'compression_mm',8.,0.,12.)))
    original = rig.data.pose_position
    needs_bake = any(o.get(tailor.BODY) or (cf.modifier(o) and o.modifiers.get(cf.SHELL))
                     for o in objects.values())
    bake = options.get('bake',needs_bake)
    try:
        if options.get('follow') or bake:
            rig.data.pose_position = 'REST'
            bpy.context.view_layer.update()
            if options.get('follow'):
                report['following'] = []
                for a,b in order:
                    src,dst = objects[a],objects[b]
                    if not cf.modifier(dst) and layers.classify(dst) != 'hardware':
                        # Keep authored thickness. Contact keys need stable topology.
                        _bind(src,dst,.45+.55*opt['tension']*(1.-.88*opt['looseness']))
                        report['following'].append([a,b])
            if bake:
                report['bake'] = _bake([body]+[o for o in objects.values() if o!=body],rig,options)
    finally:
        rig.data.pose_position = original
        bpy.context.view_layer.update()
    with playback.preview(rig) as pose:
        before,weights,folds = _contacts(objects,pairs,poses,pose,mm,len(guards))
        created = {}
        report['existing'] = []
        outermost = {b for a,b in pairs} - {a for a,b in pairs}
        for name,obj in objects.items():
            if obj!=body and (name not in outermost or layers.classify(obj) in ('strap','hardware')):
                continue
            if obj.data.shape_keys and any(k.name.startswith('PD | Contact ') for k in obj.data.shape_keys.key_blocks):
                report['existing'].append(name)
                continue
            keys = _build(obj,body,rig,cfg,opt,weights[name],folds[name])
            if keys:
                created[name] = keys
        bpy.context.view_layer.update()
        after = playback.evaluate(objects,pairs,poses,pose) if created else before
        prior,current = _totals(before,pairs),_totals(after,pairs)
        old,new = _sum(before,len(guards)),_sum(after,len(guards))
        # Guard every motion split. A small per-pair slack can be set for
        # self-intersections that include an unrelated limb hitting a jacket.
        slack = tailor.number(options,'pair_slack',0.,0.,.25)
        worse = [k for k in prior if current[k] > prior[k]*(1.+slack)]
        if worse or new[1]>old[1]:
            failed = [pair for pair in pairs if '/'.join(pair) in worse or
                      any(b['pairs'].get('/'.join(pair),0)>a['pairs'].get('/'.join(pair),0)
                          for a,b in zip(before[:len(guards)],after[:len(guards)]))]
            report['restored'] = _prune(objects,created,failed,poses,pose,len(guards),before,after)
            if report['restored']:
                after = playback.evaluate(objects,pairs,poses,pose)
                current = _totals(after,pairs)
                new = _sum(after,len(guards))
                worse = [k for k in prior if current[k] > prior[k]*(1.+slack)]
        if worse or any(b>a for a,b in zip(old,new)) or sum(new)>=sum(old):
            for k, keys in reversed(list(created.items())):
                playback.undo(objects[k],keys)
            created.clear()
            after = before
        after, extra, belt = _belt_response(objects,body,rig,cfg,weights,poses,pose,len(guards),after)
        if belt:
            report['belts'] = belt
        for k,rows in extra.items():
            created.setdefault(k,[]).extend(rows)
        if extra:
            new = _sum(after,len(guards))
        report.update(before=prior,after=_totals(after,pairs),regressed=worse,
                      groups=dict(before=old,proposed=new,after=_sum(after,len(guards))),
                      keys={k:len(v) for k,v in created.items()},accepted=bool(created))
        return report
