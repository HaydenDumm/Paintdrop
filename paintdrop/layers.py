"""Plan, bind and inspect a layered outfit, in unposed mesh space."""
import re
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from . import clothing as cf

RIGID = "Paintdrop | Rigid detail"
REST = "_pd_rigid_rest"
GROUP = "_pd_rigid_piece"
# role, match, suggested supporting layers, stiffness for optional dynamics
ROLES = {
    'hardware': ('buckle|cartridge|button|stud|pouch|clasp|badge|ammo(?!belt)', (), 0),
    'strap': ('strap|belt|harness|bandolier', ('denim','skirt'), 22),
    'outer': ('coat|jacket|vest|armor|armour|blazer', ('shirt',), 35),
    'drape': ('scarf|cape|cloak|sash|veil', (), 3),
    'shirt': ('shirt|tunic|top|blouse', (), 8),
    'denim': ('pants|trouser|jean|denim|legging|shorts', (), 28),
    'skirt': ('dress|skirt|robe', (), 7),
    'boot': ('boot|shoe', (), 30),
    'fabric': ('.*', (), 12),
}


def classify(o):
    name = o.name.lower()
    if 'sole' in name:
        return 'hardware'
    if 'ammobelt' in name:
        return 'strap'
    return next(role for role,(pattern,_,_) in ROLES.items() if re.search(pattern,name))


def plan(body, pieces, design):
    if not 1 <= len(pieces) <= 32 or len(set(pieces)) != len(pieces) or body in pieces:
        raise ValueError("Select 1–32 distinct garments and the body last")
    roles = design.get('roles', {})
    supports = design.get('supports', {})
    if (set(roles) | set(supports)) - {p.name for p in pieces}:
        raise ValueError("Overrides require selected garment names")
    roles = {p: roles.get(p.name, classify(p)) for p in pieces}
    if set(roles.values()) - set(ROLES):
        raise ValueError("Unknown garment role")
    by_name = {o.name:o for o in [body]+pieces}
    pending = {}
    for p, role in roles.items():
        follow = ROLES[role][1]
        if role == 'hardware':
            follow = ('strap','boot') if 'button' not in p.name.lower() else ('outer','shirt')
        if role == 'hardware' and re.search('boot|ankle|sole',p.name.lower()):
            follow = ('strap','boot') if 'ankle' in p.name.lower() else ('boot',)
        if role == 'strap' and re.search('boot|ankle',p.name.lower()):
            follow = ('boot',)
        anchor = body
        for kind in follow:
            candidates = [o for o in pieces if roles[o]==kind and o != p]
            if kind=='strap':
                footwear = bool(re.search('boot|ankle',p.name.lower()))
                candidates = [o for o in candidates if bool(re.search('boot|ankle',o.name.lower())) == footwear]
            if role=='outer':
                # Don't hang long sleeves on a cropped sleeveless undershirt.
                def span(o):
                    return np.ptp([tuple(o.matrix_world @ Vector(c)) for c in o.bound_box],axis=0)
                candidates = [o for o in candidates if np.all(span(p) <= 1.35*span(o)+1e-6)]
            if candidates:
                def dist(o):
                    return (p.matrix_world @ Vector(np.mean(p.bound_box,axis=0)) -
                            o.matrix_world @ Vector(np.mean(o.bound_box,axis=0))).length
                anchor = min(candidates,key=lambda o: (dist(o),o.name))
                break
        name = supports.get(p.name,anchor.name)
        if name not in by_name or roles.get(by_name[name]) == 'hardware':
            raise ValueError("Use the body or a selected flexible layer as support")
        pending[p] = by_name[name]
    rows = []
    done = {body}
    while pending:
        ready = [p for p in pending if pending[p] in done]
        if not ready:
            raise ValueError("Circular clothing support")
        for p in ready:
            rows.append(dict(part=p.name, role=roles[p], support=pending.pop(p).name))
            done.add(p)
    return rows


def _rigid(p, mode):
    """Keep shape by translating each piece by its mean bound displacement."""
    if p.data.users != 1 or any(p.data.attributes.get(n) for n in (REST,GROUP)) or p.modifiers.get(RIGID):
        raise ValueError("Use a unique garment without rigid attributes")
    tree = bpy.data.node_groups.new(RIGID,'GeometryNodeTree')
    mod = p.modifiers.new(RIGID, 'NODES')
    mod.node_group = tree
    try:
        attr = p.data.attributes.new(REST,'FLOAT_VECTOR','POINT')
        n = len(p.data.vertices)
        pos = np.empty(n*3,'f')
        p.data.vertices.foreach_get('co',pos)
        attr.data.foreach_set('vector',pos)
        label = np.arange(n,dtype=np.int32)
        def root(i):
            while label[i] != i:
                label[i] = label[label[i]]
                i = label[i]
            return i
        if mode == 'islands':
            for e in p.data.edges:
                i,j = e.vertices
                label[root(i)] = root(j)
            label = np.array([root(i) for i in range(n)],dtype=np.int32)
        elif mode == 'sides':
            label=(pos.reshape(-1,3)[:,0]>0).astype(np.int32)
        elif mode == 'whole':
            label.fill(0)
        else:
            raise ValueError("rigid must be whole, sides or islands")
        p.data.attributes.new(GROUP,'INT','POINT').data.foreach_set('value',label)
        for io in ('INPUT','OUTPUT'):
            tree.interface.new_socket(name='Geometry',in_out=io,socket_type='NodeSocketGeometry')
        def node(name,x,y):
            item = tree.nodes.new(name)
            item.location=(x,y)
            return item
        wire = tree.links.new
        src=node('NodeGroupInput',-600,350)
        out=node('NodeGroupOutput',860,350)
        pos=node('GeometryNodeInputPosition',-800,0)
        def named(name,kind,y):
            item=node('GeometryNodeInputNamedAttribute',-800,y)
            item.data_type=kind
            item.inputs['Name'].default_value=name
            return item.outputs['Attribute']
        ref=named(REST,'FLOAT_VECTOR',-150)
        group=named(GROUP,'INT',-370)
        def vec(op,a,b,x):
            calc=node('ShaderNodeVectorMath',x,0)
            calc.operation=op
            wire(a,calc.inputs[0])
            wire(b,calc.inputs['Scale'] if op=='SCALE' else calc.inputs[1])
            return calc.outputs[0]
        def total(dtype,source,y):
            acc=node('GeometryNodeAccumulateField',-330,y)
            acc.data_type=dtype
            if source is None:
                acc.inputs['Value'].default_value=1.
            else:
                wire(source,acc.inputs['Value'])
            wire(group,acc.inputs['Group ID'])
            return acc.outputs['Total']
        delta=total('FLOAT_VECTOR',vec('SUBTRACT',pos.outputs[0],ref,-560),30)
        inv=node('ShaderNodeMath',-95,-240)
        inv.operation='DIVIDE'
        inv.inputs[0].default_value=1.
        wire(total('FLOAT',None,-235),inv.inputs[1])
        result=vec('ADD',ref,vec('SCALE',delta,inv.outputs[0],105),310)
        move=node('GeometryNodeSetPosition',585,350)
        wire(src.outputs[0],move.inputs['Geometry'])
        wire(result,move.inputs['Position'])
        wire(move.outputs[0],out.inputs[0])
        p.modifiers.move(len(p.modifiers)-1,1)
        p.data.update()
    except Exception:
        _remove_rigid(p,mod)
        raise


def _remove_rigid(p,mod):
    tree=mod.node_group
    p.modifiers.remove(mod)
    if tree and not tree.users:
        bpy.data.node_groups.remove(tree)
    for name in (REST,GROUP):
        a=p.data.attributes.get(name)
        if a is not None:
            p.data.attributes.remove(a)


def finish_rigid(p,fit,mod,keep):
    target=fit.target
    if not p.data.attributes.get(REST) or mod.type!='NODES':
        raise ValueError("Inspect the modified hardware stack first")
    if keep:
        if (p.data.users!=1 or p.data.shape_keys or not fit.is_bound or not target
                or list(p.modifiers)[:2]!=[fit,mod] or not fit.show_viewport or not mod.show_viewport):
            raise ValueError("Keep rigid hardware on a single unkeyed mesh with both original modifiers active")
        later=list(p.modifiers)[2:]
        flags=[m.show_viewport for m in later]
        try:
            for m in later:
                m.show_viewport=False
            bpy.context.view_layer.update()
            vert=p.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices
            if len(vert)!=len(p.data.vertices):
                raise ValueError('Hardware topology changed')
            data=np.empty(3*len(vert),'f')
            vert.foreach_get('co',data)
        finally:
            for m,flag in zip(later,flags):
                m.show_viewport=flag
        p.data.vertices.foreach_set('co',data)
    _remove_rigid(p,mod)
    p.modifiers.remove(fit)
    del p[cf.LINK]
    cf._release(target)
    p.data.update()
    bpy.context.view_layer.update()
    return dict(state='kept' if keep else 'released',object=p.name)


def dress(body,rows,cfg):
    spec=cfg.get('design',{})
    attached=[]
    added=[]
    try:
        for row in rows:
            p=cf._mesh(row['part'])
            inner=cf._mesh(row['support'])
            rigid=row['role']=='hardware'
            mm=0 if rigid else float(spec.get('thickness_mm',0))
            cf.bind(inner,[p],mm,cfg.get('strength',1.), spec.get('groups',{}).get(p.name,spec.get('group','')),layered=True)
            attached.append(p)
            if mm:
                added.append((p,p.modifiers[-1]))
            if spec.get('guard') and row['role'] in ('shirt','denim','fabric'):
                guard(p,{'gap_mm':spec.get('gap_mm',.4)})
                added.append((p,p.modifiers[-1]))
            if rigid:
                default = 'sides' if re.search('boot|ankle|sole|ammo',p.name.lower()) else 'whole'
                _rigid(p,spec.get('rigid_parts',{}).get(p.name,spec.get('rigid',default)))
        bpy.context.view_layer.update()
    except Exception:
        for p,m in added:
            p.modifiers.remove(m)
        for p in reversed(attached):
            cf.finish(p,False)
        raise
    return dict(state='layered',body=body.name,layers=rows)

def contacts(pairs, evaluated=True, *, detailed=False, occluders=()):
    deps=bpy.context.evaluated_depsgraph_get()
    cache={}
    def get(name):
        if name not in cache:
            o=cf._mesh(name)
            if evaluated:
                o=o.evaluated_get(deps)
            mesh=o.data
            if len(mesh.loop_triangles)>200000:
                raise ValueError("Isolate a smaller surface for contact checks")
            points=[o.matrix_world@v.co for v in mesh.vertices]
            faces=[t.vertices[:] for t in mesh.loop_triangles]
            cache[name]=(BVHTree.FromPolygons(points,faces,all_triangles=True),points,faces)
        return cache[name]
    result=[]
    if not 1<=len(pairs)<=48:
        raise ValueError("Provide 1–48 pairs of mesh names")
    if len(occluders)>6:
        raise ValueError('List up to six occluders')
    for a,b in pairs:
        if a==b:
            raise ValueError("Check different layers")
        t,v,f=get(a)
        u,_,_=get(b)
        hits=t.overlap(u)
        row=dict(pair=[a,b],crossings=len(hits))
        if detailed:
            from .contact21 import details
            row.update(details(get(a),get(b),hits,[get(n)[0] for n in occluders if n not in (a,b)]))
        if hits:
            touched={idx for i,j in hits for idx in f[i]}
            q=np.array([v[idx][:] for idx in touched])
            row['bounds']=np.stack((q.min(0),q.max(0))).round(5).tolist()
        result.append(row)
    return result


def run(obj,cfg):
    design=cfg.get('design',{})
    op=design.get('mode')
    names=cfg.get('parts',[])
    if op=='contacts':
        pairs=design.get('checks',[[obj.name,n] for n in names])
        return dict(state='checked',contacts=contacts(pairs,cfg.get('evaluated',True), detailed=True, occluders=design.get('occluders',[])))
    if op=='guard':
        return guard(obj,design)
    if op in ('trim','drape'):
        return finish_panel(obj,design)
    rows=plan(obj,[cf._mesh(name) for name in names],design)
    if op=='plan':
        return dict(state='planned',layers=rows)
    return dress(obj,rows,cfg)

def finish_panel(p,spec):
    """Optional panel effects. Existing simulated garments are never reset."""
    if any(cf.guide_for(g,p) for g in bpy.data.objects):
        raise ValueError('Set up panel effects before layering anything over this mesh')
    if p.get(cf.OWNER) or p.modifiers.get(RIGID):
        raise ValueError('Choose flexible fabric')
    mm=cf._scale(p)*1000
    group=spec.get('group')
    if group and not p.vertex_groups.get(group):
        raise ValueError('Choose an existing pin or trim group')
    if spec['mode']=='drape':
        if any(m.type in {'CLOTH','SOFT_BODY'} for m in p.modifiers) or not group:
            raise ValueError('Select an unsimulated panel and name a pin group')
        if not any(g.group==p.vertex_groups[group].index and g.weight>0
                   for v in p.data.vertices for g in v.groups):
            raise ValueError('The pin group is empty')
        bending=ROLES[classify(p)][2]
        name='Paintdrop | Drape'
        m=p.modifiers.new(name,'CLOTH')
        try:
            m.settings.vertex_group_mass=group
            m.settings.quality=6
            m.settings.mass=.22
            m.settings.bending_stiffness=bending
            m.collision_settings.use_collision=True
            m.collision_settings.distance_min=3/mm
            index=next((i for i,item in enumerate(p.modifiers) if item.type=='SOLIDIFY'),len(p.modifiers)-1)
            p.modifiers.move(len(p.modifiers)-1,index)
        except Exception:
            p.modifiers.remove(m)
            raise
        return dict(state='simulated',part=p.name,pins=group)
    thickness=float(spec.get('thickness_mm',1.4))
    edge=float(spec.get('hem_mm',.45))
    if not 0<thickness<=15 or not 0<=edge<=thickness/2:
        raise ValueError("Use a positive gauge up to 15 mm and a bevel at most half that gauge")
    if any(m.type=='SOLIDIFY' for m in p.modifiers):
        raise ValueError("A shell already exists. Adjust its thickness instead")
    # Only open panels can grow a hem. Avoid doubling closed clothes.
    counts=np.bincount([l.edge_index for l in p.data.loops],minlength=len(p.data.edges))
    if not (counts==1).any() or (counts>2).any():
        raise ValueError('Use an open panel with manifold edges')
    added=[]
    try:
        m=p.modifiers.new(cf.SHELL,'SOLIDIFY')
        added.append(m)
        m.thickness=thickness/mm
        m.offset=1.
        m.use_even_offset=True
        m.use_rim=True
        if edge:
            bevel=p.modifiers.new('Paintdrop | Rolled hem','BEVEL')
            added.append(bevel)
            bevel.width=edge/mm
            bevel.segments=2
            bevel.use_clamp_overlap=True
            if group:
                bevel.limit_method='VGROUP'
                bevel.vertex_group=group
            else:
                bevel.limit_method='ANGLE'
                bevel.angle_limit=1.22
    except Exception:
        for item in reversed(added):
            p.modifiers.remove(item)
        raise
    return dict(state='hemmed',part=p.name,thickness_mm=thickness,hem_mm=edge)

def guard(p,spec):
    """Opt-in outside-only correction evaluated on the deformed clothing."""
    name='Paintdrop | Outside guard'
    if p.modifiers.get(name) or p.modifiers.get(RIGID):
        raise ValueError('Use a flexible piece without a guard')
    bound=cf.modifier(p)
    if not bound or not bound.target:
        raise ValueError('Link the fabric first')
    support=bound.target.get(cf.OWNER,bound.target)
    group=spec.get('group','')
    if group and not p.vertex_groups.get(group):
        raise ValueError('Missing guard group')
    gap=float(spec.get('gap_mm',.4))
    if not 0<=gap<=5:
        raise ValueError('Use 0–5 mm outside clearance')
    scale=cf._scale(p)
    pairs=[[p.name,support.name]]
    before=contacts(pairs)[0]['crossings']
    def positions():
        o=p.evaluated_get(bpy.context.evaluated_depsgraph_get())
        x=np.empty(len(o.data.vertices)*3,'f')
        o.data.vertices.foreach_get('co',x)
        return x.reshape(-1,3)
    a=positions()
    mod=p.modifiers.new(name,'SHRINKWRAP')
    try:
        mod.target=support
        mod.wrap_method='NEAREST_SURFACEPOINT'
        mod.wrap_mode='OUTSIDE'
        mod.vertex_group=group
        mod.offset=gap/(scale*1000)
        bpy.context.view_layer.update()
        new=positions()
        worst=float(np.linalg.norm(new-a,axis=1).max())*scale*1000
        after=contacts(pairs)[0]['crossings']
        if after>before or worst>float(spec.get('limit_mm',6)):
            raise ValueError('Guard would worsen contact or move fabric too far. Restrict the group or refit')
    except Exception:
        p.modifiers.remove(mod)
        raise
    return dict(state='guarded',before=before,after=after,max_mm=round(worst,3))
