"""Lightweight woven PBR fabrics and rolled, topstitched garment boundaries.
Lengths in metres. The tile is shared across all pieces of a given fabric."""
import re
import bpy
import numpy as np
import tailor
import brush
from kit import CHAR, add, around, edges, mesh, normals, save, w, log

_paint_report = {}


def paint_report():
    return _paint_report.copy()


def paint_surface(X,T,labels,who,parts,options,rgb,scale,tag=None):
    """Apply the same object-space shading to any reconstructed vertex paint.

    Surface positions in metres, colours in linear RGB. No object mutation.
    """
    global _paint_report
    settings = brush.config(options.get('painterly'))
    if settings['strength']==0:
        _paint_report = dict(strength=0.,changed=0,materials={})
        return rgb
    if tag is None:
        tag = np.zeros(len(X),np.int32)
    E = edges(T)
    palette = {}
    if settings['palette']:
        import style
        palette = style.read_palette(CHAR)
    painted, _paint_report = brush.surface(
        X,normals(X,T),E,around(E,len(X)),rgb,labels,who,parts,tag,scale,
        options.get('mode')=='quadruped',settings,palette)
    return painted


def shade(obj,X,T,labels,who,parts,options,rgb,scale,tag=None):
    original = rgb.copy()
    rgb[:] = paint_surface(X,T,labels,who,parts,options,rgb,scale,tag)
    if _paint_report['changed']:
        obj.data.color_attributes['Reference'].data.foreach_set('color',
            np.c_[rgb,np.ones(len(X))].astype(np.float32).ravel())
    # The style stage can render either paint pass on the same geometry.
    names, ids = np.unique(labels,return_inverse=True)
    np.savez(w('style_surface.npz'), rgb=rgb.astype(np.float32),
             original=original.astype(np.float32),scale=scale,
             names=names,labels=ids.astype(np.int32).ravel())

# roughness, relief, physical repeat and binding half-width
FABRICS = {'knit':(.72,.16,.068,.0024), 'canvas':(.79,.21,.085,.0036),
           'satin':(.38,.07,.048,.002), 'leather':(.51,.11,.096,.003)}
TERMS = [('knit',r'briefs?|swimsuit|bikini|shirt|leggings?|tights|bodysuit|jersey|sweater'),
         ('canvas',r'jacket|sleeves?|cuffs?|coat|trousers?|pants?|hood|pocket|hem|denim'),
         ('satin',r'skirt|scarf|ribbon|sash|dress|gown|silk'),
         ('leather',r'leather|boots?|gloves?|belts?')]


def preset(name, overrides):
    if name in overrides:
        return overrides[name]
    if re.search(r'buckle|metal|zipper|snap|stud|button|cut|opening|pin\b',name,re.I):
        return None
    for key,rule in TERMS:
        if re.search(r'\b('+rule+r')\b',name.replace('_',' '),re.I):
            return key


def validate(options):
    brush.config(options.get('painterly'))
    overrides = options.get('materials',{})
    if not isinstance(overrides,dict) or any(v is not None and v not in FABRICS for v in overrides.values()):
        raise ValueError('materials maps labels to knit, canvas, satin, leather or null.')
    bands = options.get('bands',[])
    if not isinstance(bands,list):
        raise ValueError('bands must be an array of fitted clothing panels.')
    for b in bands:
        if not isinstance(b,dict) or not isinstance(b.get('name'),str) or not b['name'].strip():
            raise ValueError('Give each clothing band a name.')
        if b.get('fabric','knit') not in FABRICS:
            raise ValueError('Invalid band fabric.')
        for v in ('front','back'):
            a = np.asarray(b.get(v),float)
            if (a.ndim!=2 or a.shape[1]!=3 or len(a)<2 or not np.isfinite(a).all()
                    or (np.diff(a[:,0])<=0).any() or (a[:,1]>=a[:,2]).any()):
                raise ValueError('Bands require ordered [absolute x, upper row, lower row] controls in both views.')


def tile(name, stitched=False):
    """Periodic yarn relief. Pack roughness into G for glTF metallic-roughness."""
    n = 512
    t = (np.arange(n)+.5)/n
    x,y = np.meshgrid(t,t)
    tau = 2*np.pi
    rough, strength, repeat, width = FABRICS[name]
    u,v = x*tau*64,y*tau*64
    if name=='knit':
        height = np.cos(u+.82*np.cos(v))+.38*np.sin(v-u*.5)
    elif name=='leather':
        height = .47*np.sin(u+np.cos(.75*v))+.4*np.cos(.5*v+2*np.sin(u*.25))+.25*np.sin(1.5*v-u)
    else:
        phase = .5+.5*np.sin(.5*u)*np.sin(.5*v)
        height = phase*np.cos(u)+(1-phase)*np.cos(v)
        if name=='satin':
            height = .75*np.cos(u+.5*v)+.25*height
    grain = .24*np.sin(.25*u+.5*v)+.15*np.sin(v*1.5-.5*u)
    height += grain
    thread = np.zeros_like(x)
    if stitched:
        # u is arc length along the trim, v goes around the rolled section.
        strand = ((y%.5)-.25)*32
        thread = np.exp(-strand**2)*(np.clip((.39-abs((x*12)%1-.5))*20,0,1))
        height += thread*5
    dx,dy = [np.roll(height,-1,i)-np.roll(height,1,i) for i in (1,0)]
    normal = .5+.5*tailor.unit(np.stack((-dx*strength,-dy*strength,np.ones_like(dx)),2))
    orm = np.stack((np.ones_like(x),np.clip(rough+height*.025-thread*.19,.16,.96),np.zeros_like(x)),2)
    albedo = np.clip(.87+grain*.06+height*.014+.06*np.cos(tau*y*4)+thread*.52,0,1)
    return normal,orm,albedo


def texture(nodes, array, key, channel, data=True):
    file = w('fabric_'+key+'_'+channel+'.png')
    save(array,file)
    node = nodes.new('ShaderNodeTexImage')
    im = bpy.data.images.load(file,check_existing=False)
    if data:
        im.colorspace_settings.name='Non-Color'
    im.pack()
    node.image = im
    return node


def material(key, binding=False):
    label = key + ('_binding' if binding else '')
    mat = bpy.data.materials.new('DotSculpt '+label)
    mat.use_nodes=True
    nodes,links = mat.node_tree.nodes,mat.node_tree.links
    bsdf = nodes.get('Principled BSDF')
    norm,orm,albedo = tile(key,binding)
    bump = texture(nodes,norm,label,'normal')
    bump.location=(-780,-140)
    normal = nodes.new('ShaderNodeNormalMap')
    normal.location=(-440,-150)
    links.new(bump.outputs[0],normal.inputs['Color'])
    links.new(normal.outputs[0],bsdf.inputs['Normal'])
    packed = texture(nodes,orm,label,'orm')
    packed.location=(-780,210)
    channels = nodes.new('ShaderNodeSeparateColor')
    channels.location=(-440,210)
    links.new(packed.outputs[0],channels.inputs[0])
    links.new(channels.outputs[1],bsdf.inputs['Roughness'])
    links.new(channels.outputs[2],bsdf.inputs['Metallic'])
    color = nodes.new('ShaderNodeVertexColor')
    color.layer_name='Reference'
    color.location=(-780,720)
    out = color.outputs[0]
    if binding:
        tex = texture(nodes,np.repeat(albedo[:,:,None],3,2),label,'thread',False)
        tex.location=(-780,520)
        mix = nodes.new('ShaderNodeMixRGB')
        mix.location=(-415,490)
        mix.blend_type='MULTIPLY'
        mix.inputs[0].default_value=1.
        links.new(out,mix.inputs[1])
        links.new(tex.outputs[0],mix.inputs[2])
        out=mix.outputs[0]
    links.new(out,bsdf.inputs['Base Color'])
    return mat


def loops(T, active):
    """Closed paths along a material interface. Reject branches and tiny chips."""
    mixed = T[active[T].any(axis=1)&~active[T].all(axis=1)]
    if not len(mixed):
        return
    a,b = mixed,mixed[:,[1,2,0]]
    k = active[a]!=active[b]
    pairs = np.sort(np.column_stack([a[k],b[k]]),axis=1)
    unique,idx = np.unique(pairs,axis=0,return_inverse=True)
    links = [[] for _ in unique]
    for i,j in idx.reshape(-1,2):
        links[i].append(j)
        links[j].append(i)
    used = set()
    for start in range(len(links)):
        if start in used:
            continue
        chain = []
        i = start
        while i not in used and len(links[i])==2:
            used.add(i)
            chain.append(i)
            a,b = links[i]
            i = b if len(chain)>1 and a==chain[-2] else a
        if len(chain)>=16 and i==start:
            yield unique[chain]


def binding(X,T,active,key,rgb,N,panels=None):
    width = FABRICS[key][3]
    for ring in loops(T,active):
        path = X[ring].mean(axis=1)
        length = np.linalg.norm(path-np.roll(path,1,axis=0),axis=1).sum()
        if length<.065:
            continue
        count = int(np.clip(length/.003,36,1200))
        path = tailor.loop(path,n=count,it=10)
        for _ in range(16):
            path = .5*path+.25*(np.roll(path,1,axis=0)+np.roll(path,-1,axis=0))
        basis = tailor.unit(N[ring].mean(axis=1))
        # Search a narrow local band, so smoothing stays on this garment
        # even when another layer hides it or an arm passes close by.
        points = X[ring].mean(axis=1)
        tree = tailor.tree(points)
        sample = np.array([tree.find(p)[1] for p in path])
        ns = basis[sample]
        for _ in range(4):
            ns = tailor.unit(.5*ns+.25*(np.roll(ns,-1,axis=0)+np.roll(ns,1,axis=0)))
        path += ns*np.einsum('ij,ij->i',points[sample]-path,ns)[:,None]
        sides=8
        # A fitted knit panel needs flat binding across its stepped border.
        # Only widen loops on that panel, leaving cuffs and other rolls alone.
        flat = key=='knit' and panels is not None and panels[ring].any(axis=1).mean()>.5
        half, rise = (.010,.00155) if flat else (width,width*.49)
        verts,faces,_ = tailor.hem(path,ns,half,rise,sink=.29,sides=sides)
        # Equal repeats around the loop prevent a broken stitch at the join.
        uv = np.stack(((faces//sides)/count, (faces%sides)/sides),axis=2)
        uv += (np.ptp(uv,axis=1)[:,None,:]>.5)&(uv<.5)
        uv[:,:,0] *= max(1,round(length/.054))
        inner = np.where(active[ring[:,0]],ring[:,0],ring[:,1])
        base = np.median(rgb[inner],axis=0)
        thread = np.clip(base*.79+.008,0.,1.)
        colors = np.broadcast_to(thread,verts.shape).copy()
        colors[2::sides] = np.minimum(1.,base*1.18+.022)
        yield verts,faces,uv,colors,length


def bind_object(key, loops_):
    V,T,UV,C = [],[],[],[]
    start = 0
    for v,t,uv,c,_ in loops_:
        V.append(v)
        T.append(t+start)
        start += len(v)
        UV.append(uv)
        C.append(c)
    me = mesh('Rolled hem',np.vstack(V),np.vstack(T),np.vstack(UV))
    obj = add('Hem · '+key,me)
    layer = me.color_attributes.new(name='Reference',type='FLOAT_COLOR',domain='POINT')
    layer.data.foreach_set('color',np.c_[np.vstack(C),np.ones(start)].astype(np.float32).ravel())
    me.materials.append(material(key,True))
    obj.select_set(True)
    return obj


def finish(obj,X,T,labels,who,parts,options,rgb,scale):
    overrides = options.get('materials',{})
    if options.get('fabric',True) is False:
        shade(obj,X,T,labels,who,parts,options,rgb,scale)
        return {}
    types = ['']+list(FABRICS)
    tag = np.zeros(len(X),np.int32)
    fitted = {}
    for i,p in enumerate(parts):
        owner = p['name'].rstrip("'")
        if p.get('kind')=='fitted':
            key = overrides.get(owner,p.get('fabric','knit'))
            if key and key not in FABRICS:
                raise ValueError('Invalid fitted fabric for '+owner)
            if key:
                fitted.setdefault(key,[]).append(p)
        else:
            key = preset(owner,overrides)
            # Leg, flap and fold volumes may share a cut of cloth even
            # though their owner names describe different parts. Exclude
            # hardware and keep explicit owner exclusions authoritative.
            group = p.get('group','')
            if (not key and owner not in overrides and not p.get('cut') and
                    not re.search(r'buckle|metal|zipper|snap|stud|button|opening|pin\b',owner,re.I)):
                key = preset(group,overrides)
        if key:
            tag[who==i] = types.index(key)
    for label in np.unique(labels):
        key = preset(str(label),overrides)
        if key or label in overrides:
            mask = labels==label
            if label not in overrides and fitted:
                mask &= ~np.isin(who,[j for j,p in enumerate(parts) if p.get('kind')=='fitted'])
            tag[mask] = types.index(key) if key else 0
    # A fitted band follows the sculpt around both sides independently.
    # Mask ownership keeps a nearby wrist from receiving a waistband.
    x,d,z = X.T/scale
    y = 1000-z
    panels = np.zeros(len(X),bool) if options.get("bands") else None
    for band in options.get('bands',[]):
        blend = tailor.ease((d+35)/70)
        def bounds(view):
            u,a,b = np.array(band[view],float).T
            return np.interp(abs(x),u,a),np.interp(abs(x),u,b)
        f,g = bounds('front'),bounds('back')
        lo,hi = [p*(1-blend)+q*blend for p,q in zip(f,g)]
        allowed = band.get('on',['torso','pelvis','glutes','thigh'])
        match = (y>=lo)&(y<=hi)&np.isin(labels,allowed)
        if not match.any():
            raise ValueError('Clothing band missed its owner labels: '+band['name'])
        panels[match] = True
        tag[match] = types.index(band.get('fabric','knit'))
        # Reduce photographed skin leaking across a modeled garment edge.
        # Keep the fabric's low-frequency shading under the new grain.
        edge_distance=np.minimum(y[match]-lo[match],hi[match]-y[match])
        rgb[match]=brush.band_tone(rgb[match],edge_distance,brush.config(options.get('painterly'))['strength'])
        me = obj.data
        me.color_attributes['Reference'].data.foreach_set('color',
            np.c_[rgb,np.ones(len(X))].astype(np.float32).ravel())
        obj.vertex_groups.new(name='garment.'+band['name']).add(np.flatnonzero(match).tolist(),1.,'REPLACE')
    inferred = None
    shading_labels = labels
    shading_tag = tag
    if (options.get('_fabric_views') and options.get('auto_fabric',True)
            and not any(options.get(k) for k in ('bands','masks','regions','aliases','materials','fitted'))
            and not tag.any() and not fitted and brush.config(options.get('painterly'))['strength']>0):
        inferred = brush.garments(options['_fabric_views'], X, scale, labels)
    if inferred is not None:
        shirt, tights, _ = inferred
        brush.tidy_knit(rgb,X,T,scale,shirt,tights)
        tag[shirt|tights] = types.index('knit')
        shading_tag = tag.copy()
        shading_tag[shirt] += len(types)
        shading_labels = np.where(shirt,'shirt',np.where(tights,'tights',labels))
        for garment,mask in [('shirt',shirt),('tights',tights)]:
            obj.vertex_groups.new(name='garment.'+garment).add(np.flatnonzero(mask).tolist(),1.,'REPLACE')
    shade(obj,X,T,shading_labels,who,parts,options,rgb,scale,shading_tag)
    if not tag.any():
        return {}
    me = obj.data
    me.attributes.new(name='fabric_id',type='INT',domain='POINT').data.foreach_set('value',tag)
    N = normals(X,T)
    idx = np.empty(len(me.loops),np.int32)
    me.loops.foreach_get('vertex_index',idx)
    first = np.empty(len(me.polygons),np.int32)
    me.polygons.foreach_get('loop_start',first)
    count = np.diff(np.r_[first,len(idx)])
    uv = np.zeros((len(idx),2),np.float32)
    slots = np.zeros(len(first),np.int32)
    report = {}
    for i in np.unique(tag[tag>0]):
        active = tag==i
        key = types[i]
        sel = np.add.reduceat(active[idx].astype(int),first)*2>=count
        slots[sel] = len(me.materials)
        me.materials.append(material(key))
        # One dominant axis per face. Centimetre scale is stable across
        # mirrored limbs, texture density changes and character heights.
        faces = np.repeat(sel,count)
        axis = np.abs(np.add.reduceat(N[idx],first,axis=0)).argmax(axis=1)
        u = np.repeat(np.where(axis==0,1,0),count)
        v = np.repeat(np.where(axis==2,1,2),count)
        uv[faces] = np.column_stack((X[idx[faces],u[faces]],X[idx[faces],v[faces]]))/FABRICS[key][2]
        # The shirt and tights share their knit tile but need a waist seam.
        cords = list(binding(X,T,inferred[0] if inferred is not None else active,key,rgb,N,panels))
        # A closed jacket with a rolled-under lining has no naked boundary.
        # Pick up the inner edge of its existing authored hem band or cuff.
        if key=='canvas':
            trim = [j for j,p in enumerate(parts) if re.search(r'hem band|front edge|cuff',p['name'],re.I)]
            if trim:
                cords.extend(binding(X,T,np.isin(who,trim),key,rgb,N))
        if not cords:
            # An isolated closed garment may have no interface with skin.
            # Follow a cross-section above its rolled-under bottom instead.
            for j,p in enumerate(parts):
                section = (who==j)&active
                if p.get('rings') and section.sum()>50 and not p.get('cut'):
                    edge = float(p['rings'][-1][0])-FABRICS[key][3]*1.6/scale
                    cords.extend(binding(X,T,section&(y<edge),key,rgb,N))
        if cords:
            # A cuff can be both an authored border and a material boundary.
            # Identical rolls would z-fight and become nonmanifold after welding.
            unique = {}
            for cord in cords:
                vertices=cord[0]
                order=np.lexsort(vertices.T)
                unique.setdefault(vertices[order].tobytes(),cord)
            cords=list(unique.values())
            bind_object(key,cords)
        hems = sum(int(p.get('_hem_count',0)) for p in fitted.get(key,[]))
        length = sum(float(p.get('_hem_length',0.))*scale for p in fitted.get(key,[]))
        report[key] = dict(faces=int(sel.sum()),rolled_hems=len(cords)+hems,binding_hems=len(cords),
                           hem_metres=round(sum(c[-1] for c in cords)+length,4),
                           repeat_mm=round(1000*FABRICS[key][2],1))
        if inferred is not None:
            report[key]['inferred'] = inferred[2]
    # Authored waistband/hem layers often form a complete shell of
    # their own. Lay the two topstitch rows along the course of that shell.
    for j,p in enumerate(parts):
        if not (p.get('kind')=='layer' and p.get('rows') and
                re.search(r'hem|waistband|cuff',p['name'],re.I)):
            continue
        low,high = p['rows'][:2]
        if not np.isscalar(low) or not np.isscalar(high) or high<=low:
            continue
        member = who==j
        zone = np.add.reduceat(member[idx].astype(int),first)*2>=count
        mask = np.repeat(zone,count)
        if not mask.any() or not tag[member].any():
            continue
        key = types[np.bincount(tag[member]).argmax()]
        if not key:
            continue
        slots[zone] = len(me.materials)
        me.materials.append(material(key,True))
        radius = np.median(np.hypot(x[member],d[member]))*scale
        cycles = max(1,round(2*np.pi*radius/.054))
        angles = np.arctan2(x[idx],-d[idx])/(2*np.pi)
        wrap = np.maximum.reduceat(angles,first)-np.minimum.reduceat(angles,first)>.5
        angles[(angles<0)&np.repeat(wrap,count)] += 1
        uv[mask,0] = cycles*angles[mask]
        uv[mask,1] = np.clip((y[idx[mask]]-low)/(high-low),.005,.995)
        report[key].setdefault('stitched_bands',[]).append(p['name'])
    # A point color interpolating into a neighboring material leaves
    # triangular flashes along a hem. Face-corner paint can split there
    # without opening the underlying mesh or changing other vertex data.
    corners,changed = brush.hem_colors(rgb,idx,first,shading_tag)
    if changed:
        layer = me.color_attributes.new(name='Garment paint',type='FLOAT_COLOR',domain='CORNER')
        layer.data.foreach_set('color',np.c_[corners,np.ones(len(idx))].astype(np.float32).ravel())
        index = me.color_attributes.find('Garment paint')
        me.color_attributes.active_color_index = index
        me.color_attributes.render_color_index = index
        for mat in me.materials:
            for node in mat.node_tree.nodes:
                if node.type=='VERTEX_COLOR':
                    node.layer_name = 'Garment paint'
        log('Garment paint: repaired',changed,'boundary corners')
    me.uv_layers.new(name='Fabric').data.foreach_set('uv',uv.ravel())
    me.polygons.foreach_set('material_index',slots)
    me.update()
    return report
