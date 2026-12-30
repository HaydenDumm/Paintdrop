"""Reference swatches and compact tileable PBR maps for the garment tools.

The base color is the specified or sampled pigment in sRGB. We use the
variation of the sample for the brushwork, never its lighting direction.
"""
import json
from pathlib import Path

import bpy
import numpy as np

from . import fabric, forms, persona19, projection, swatches
from .tailor import number


def path(value):
    source = Path(bpy.path.abspath(str(value))).resolve()
    if not source.is_file():
        raise ValueError('Choose an existing local reference or style profile')
    return source


def style(spec):
    settings = spec.get('style', 'painterly')
    if settings in ('realistic', 'natural'):
        return dict(strength=0., seed=20)
    if settings == 'painterly':
        settings = {}
    if isinstance(settings, str):
        file = path(settings)
        if file.suffix.lower() != '.json' or file.stat().st_size > 262144:
            raise ValueError('Use a compiled Paintdrop style profile')
        settings = json.loads(file.read_text(encoding='utf-8'))
    if not isinstance(settings, dict):
        raise ValueError('Choose painterly, natural or a style profile')
    profile = settings.get('profile', settings)
    profile = profile.get('painterly', profile)
    if not isinstance(profile, dict):
        raise ValueError('Check the painterly section in your profile')
    return dict(strength=number(profile, 'strength', 1., 0, 2),
                seed=int(number(profile, 'seed', 20, 0, 2**31-1)),
                stroke=number(profile, 'stroke', 1., 0, 2),
                steps=int(number(profile, 'steps', 5, 2, 20)),
                width=number(profile, 'width_mm', 26, 1, 250),
                length=number(profile, 'length_mm', 100, 1, 500))


def swatch(spec):
    selected = [key for key in ('color', 'swatch', 'reference') if spec.get(key)]
    if len(selected) > 1:
        raise ValueError('Specify one of color, palette swatch or a reference crop')
    palette = persona19.palette(spec)
    if palette:
        return palette
    if spec.get('reference'):
        source = path(spec['reference'])
        patch = projection._read({'reference': str(source), 'crop': spec.get('crop', [0, 0, 1, 1])}, 256**2)
        picks = patch[patch[:, :, 3] > .8]
        if len(picks) < 4:
            raise ValueError('Choose a crop with at least four opaque cloth pixels')
        rgb = np.clip(picks[:, :3] / picks[:, 3:], 0, 1)
        # Stabilize tone estimates around the central chroma, ignoring logos,
        # glare, dark outlines and stray skin near the crop boundary.
        lab = swatches.lab(rgb)
        d = np.linalg.norm((lab - np.median(lab, axis=0)) * [.38, 1., 1.], axis=1)
        sample = rgb[d <= max(3., np.percentile(d, 77))]
        tones = swatches.tones(sample)
    else:
        tones = swatches.agreed(spec.get('color', '#466293'))
    return dict(zip(('shadow', 'hex', 'light'), map(swatches.to_hex, tones)))


def recipe(spec):
    fabric.preset(spec)
    size = int(number(spec, 'resolution', 256, 128, 512))
    if size not in (128, 256, 512):
        raise ValueError('Use a 128, 256 or 512 pixel seamless fabric tile')
    return dict(fabric=spec.get('fabric', 'cotton'), style=style(spec), tones=swatch(spec),
                size=size, stitch=bool(spec.get('stitch', False)))


def _field(size, width, length, rng):
    # Interpolate a periodic grid with a smoothstep kernel. Each edge
    # matches the opposite edge in value and tangent for repeating UVs.
    def indices(n):
        t = np.arange(size, dtype='f') * n / size
        i = t.astype('i')
        d = t - i
        return i, (i+1)%n, d*d*(3-2*d)
    x, u, t = indices(width)
    y, v, s = indices(length)
    value = rng.standard_normal((length, width)).astype('f')
    row = value[:, x]*(1-t)+value[:, u]*t
    brush = row[y]*(1-s[:, None])+row[v]*s[:, None]
    return (brush - brush.mean()) / max(.001, brush.std())


def fields(data):
    """Tonal pigment, tangent normal, and packed glTF roughness/metallic."""
    kind, size, opts = data['fabric'], data['size'], data['style']
    rng = np.random.default_rng(opts['seed'])
    color = data['tones']
    base, low, high = map(swatches.from_hex, (color['hex'],color['shadow'],color['light']))
    roughness = fabric.PRESETS[kind][5]
    y, x = np.mgrid[:size, :size] * (2*np.pi/size)
    fleck = _field(size, size//2, size//2, rng)
    broad = _field(size, 9, 6, rng)
    if kind == 'denim':
        height = .18*np.cos(55*(x-y)+.8*broad)+.08*np.sin(50*y)+.43*fleck
    elif kind == 'cotton':
        height = .52*np.sin(42*x)*np.cos(46*y)+.32*fleck
    elif kind == 'silk':
        height = .17*np.sin(46*x+.4*broad)+.09*fleck
    elif kind == 'armor':
        height = .1*fleck+.1*_field(size, 4, 54, rng)
    else:
        height = .33*fleck+.51*_field(size, 52, 44, rng)
    pigment = .035*height+.017*broad
    if opts['strength']:
        density = np.clip(520/opts['width'], 4, 60)
        aspect = np.clip(520/opts['length'], 2, 60)
        strokes = _field(size, int(density), int(aspect), rng)
        # Smoothly bend the strokes, then soft quantize in a few tonal bands.
        shift = np.rint(broad*size*.012).astype('i')
        strokes = np.take_along_axis(strokes, (np.arange(size)+shift)%size, axis=1)
        tone = np.tanh(.45*strokes+.4*broad)
        tone -= .12*np.sin(opts['steps']*np.pi*tone)/opts['steps']
        pigment += .23*opts['strength']*opts['stroke']*tone
    lo = np.minimum(np.maximum(low, base-.22), base-.022)
    hi = np.maximum(np.minimum(high, base+.22), base+.022)
    rgb = base+np.maximum(0, pigment[..., None])*(hi-base)+np.minimum(0, pigment[..., None])*(base-lo)
    rgb = np.clip(rgb + (base-rgb.mean((0,1))), 0, 1)
    roughness += (.115 if kind=='leather' else .025)*opts['strength']
    rough = np.clip(roughness-.05*height+.025*broad, .15, .98)
    metal = .84 if kind == 'armor' else 0.
    mr = np.stack((np.ones_like(rough), rough, np.full_like(rough,metal)), -1)
    dx,dy = [.084*(np.roll(height,1,axis=i)-np.roll(height,-1,axis=i)) for i in (1,0)]
    normals = np.stack((dx,dy,np.ones_like(dx)), -1)
    normals /= np.linalg.norm(normals,axis=2,keepdims=True)
    return rgb, normals*.5+.5, mr


def _image(name, rgb, images, srgb=False):
    size = len(rgb)
    pic = bpy.data.images.new(name, size, size, alpha=False)
    images.append(pic)
    pic.colorspace_settings.name = 'sRGB' if srgb else 'Non-Color'
    rgba = np.ones((size,size,4),'f')
    rgba[:, :, :3] = np.clip(rgb,0,1)
    pic.pixels.foreach_set(rgba.ravel())
    pic.update()
    pic.pack()
    if not pic.packed_file:
        raise RuntimeError('Could not pack fabric maps')
    pic.filepath_raw = '//Paintdrop/'+bpy.path.clean_name(pic.name)+'.png'
    return pic


def _linear(code):
    rgb = swatches.from_hex(code)
    return (*np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4),1.)


def make(data, materials, images, hem=False):
    name = 'PD | '+data['fabric'].title()+(' hem' if hem else '')
    mat = bpy.data.materials.new(name)
    materials.append(mat)
    mat.use_nodes = True
    mat['pd_textile'] = json.dumps(data)
    nodes, link = mat.node_tree.nodes, mat.node_tree.links.new
    bs = nodes.get('Principled BSDF')
    bs.location = (30,150)
    bs.inputs['Roughness'].default_value = fabric.PRESETS[data['fabric']][5]
    bs.inputs['Sheen Weight'].default_value = fabric.PRESETS[data['fabric']][6]
    bs.inputs['Metallic'].default_value = .84 if data['fabric']=='armor' else 0
    mat.diffuse_color = _linear(data['tones']['shadow' if hem else 'hex'])
    bs.inputs['Base Color'].default_value = mat.diffuse_color

    def texture(pic, x, y):
        node = nodes.new('ShaderNodeTexImage')
        node.image = pic
        node.label = pic.name
        node.location = (x,y)
        return node
    if hem:
        if data['stitch']:
            # The strip UV travels in seam order with an integral repeat count.
            y,x = np.mgrid[:64,:64]/64
            d = ((x-.5)/.36)**6+((y-.5)/.085)**2
            w = np.clip((1.5-d)*2,0,1)[:,:,None]
            a,b = map(swatches.from_hex,(data['tones']['shadow'],data['tones']['light']))
            node = texture(_image(name+' thread',a+(b-a)*w*.74,images,True),-380,330)
            link(node.outputs['Color'],bs.inputs['Base Color'])
        return mat
    paint,normal,mr = fields(data)
    color = texture(_image(name+' pigment',paint,images,True),-750,585)
    link(color.outputs['Color'],bs.inputs['Base Color'])
    tex = texture(_image(name+' tangent',normal,images),-750,225)
    norm = nodes.new('ShaderNodeNormalMap')
    norm.location = (-344,80)
    link(tex.outputs['Color'],norm.inputs['Color'])
    link(norm.outputs['Normal'],bs.inputs['Normal'])
    tex = texture(_image(name+' roughness metal',mr,images),-750,-120)
    split = nodes.new('ShaderNodeSeparateColor')
    split.location = (-305,-203)
    link(tex.outputs['Color'],split.inputs['Color'])
    link(split.outputs['Green'],bs.inputs['Roughness'])
    link(split.outputs['Blue'],bs.inputs['Metallic'])
    nodes.active = color
    return mat


def _panel_uv(obj, pattern):
    """Cylindrical grain on fitted panels. Put the wrap seam on the back.

    Body UVs often tile individual parts of a source atlas at very different
    scales. The garment owns its UVs, so a new continuous projection can span
    those old breaks. Keep arm and leg grain centered on their own bones.
    """
    from . import clothing, motion
    rig = clothing._rig(obj)
    if not rig or pattern not in ('tee','vest','long','shorts','trousers'):
        return None
    bones = motion.mapped(rig,{})
    keys=('hips','uarmL','uarmR','farmL','farmR','thighL','thighR','shinL','shinR')
    if not all(k in bones for k in keys):return None
    coords, _ = motion.local(obj, rig)
    x, y, z = coords.T
    root = np.array(bones['hips'].head_local)
    facing = 1 if bones['uarmL'].head_local.x < root[0] else -1
    centers = np.tile(root[:2], (len(x),1))
    repeat = np.full(len(x), 2.)
    for side in 'LR':
        limb = ('thigh','shin') if pattern in ('shorts','trousers') else ('uarm','farm')
        a, b = [bones[key+side] for key in limb]
        pts = np.array([a.head_local[:],b.head_local[:],b.tail_local[:]])[::-1]
        if np.min(np.diff(pts[:,2]))<=0:continue
        select = (x-root[0])*np.sign(pts[-1,0]-root[0])>0
        if limb[0]=='thigh':
            fade = forms.ramp(root[2],pts[-1,2]-.42*(pts[-1,2]-pts[1,2]),z)
        else:
            width = abs(pts[-1,0]-root[0])
            fade = forms.ramp(.83*width,1.24*width,abs(x-root[0]))
        center = np.column_stack([np.interp(z,pts[:,2],pts[:,i]) for i in (0,1)])
        centers[select] += (center[select]-root[:2])*fade[select,None]
        # Keep an integral repeat count along the rear seam.
    ids = forms.field(obj.data.loops,'vertex_index',1,'i').ravel()
    start = forms.field(obj.data.polygons,'loop_start',1,'i').ravel()
    u = np.arctan2(x-centers[:,0], facing*(y-centers[:,1]))[ids]/(2*np.pi)
    crossing = np.maximum.reduceat(u,start)-np.minimum.reduceat(u,start)>.5
    u[np.repeat(crossing, np.diff(np.r_[start,len(ids)])) & (u<0)] += 1
    return np.ascontiguousarray(np.column_stack((u*repeat[ids],z[ids]*clothing._scale(rig)/.48)),'f')


def textile_uv(obj, mm, generated=False):
    """Reuse authored UVs. Provide local-space tiled UVs when none exist."""
    me = obj.data
    if generated:
        panel = _panel_uv(obj,obj.get('pd_cut',''))
        if panel is not None:
            layer=me.uv_layers.active
            if not layer:layer=me.uv_layers.new(name='PD Cloth',do_init=False)
            layer.data.foreach_set('uv',panel.ravel())
            layer.active_render=True
            return layer
    if me.uv_layers.active:
        if not generated:return None
        # Only a new cut may rescale its own copied UVs. The source body and
        # already-authored garments keep every original coordinate unchanged.
        layer=me.uv_layers.active
        uv=forms.field(layer.data,'uv',2)
        ids=forms.field(me.loops,'vertex_index',1,'i').ravel()
        pos=forms.field(me.vertices)[ids]
        tris=forms.field(me.loop_triangles,'loops',3,'i')
        i,j=tris[:,0],tris[:,1]
        lengths=np.linalg.norm(pos[i]-pos[j],axis=1)*mm
        density=np.linalg.norm(uv[i]-uv[j],axis=1)/np.maximum(lengths,1.e-9)
        if np.median(density)>1.e-8:
            uv*=np.clip(1/(520*np.median(density)),.1,20.)
            layer.data.foreach_set('uv',uv.ravel())
            return None
    if len(me.uv_layers)>=8:
        raise ValueError('Free one UV channel for the fabric tile')
    faces = me.polygons
    start = forms.field(faces,'loop_start',1,'i').ravel()
    indices = forms.field(me.loops,'vertex_index',1,'i').ravel()
    v = forms.field(me.vertices)[indices] * (mm/525)
    normals = forms.field(faces,'normal')
    # Project each face along its dominant axis. A top view supplies UVs on
    # horizontal surfaces where a character-front projection has zero area.
    main = np.argmax(abs(normals),axis=1)
    axis = np.repeat(main, np.diff(np.r_[start,len(indices)]))
    coords = np.where(axis[:,None]==2, v[:,[0,1]], v[:,[0,2]])
    coords[axis==0,0] = v[axis==0,1]
    layer = me.uv_layers.new(name='PD Cloth', do_init=False)
    try:
        layer.data.foreach_set('uv', np.ascontiguousarray(coords,'f').ravel())
        me.uv_layers.active = layer
        layer.active_render = True
    except Exception:
        me.uv_layers.remove(layer)
        raise
    return layer


def stitch_uv(obj, mm):
    """Map the outer quad ring to a continuous thread on new tailored panels."""
    me = obj.data
    layer = me.uv_layers.active
    borders = {}
    idx = forms.field(me.loops,'edge_index',1,'i').ravel()
    count = np.bincount(idx,minlength=len(me.edges))
    for f in me.polygons:
        if f.material_index!=1: continue
        li = list(f.loop_indices)
        edge = [i for i in li if count[idx[i]]==1]
        if len(li)!=4 or len(edge)!=1:
            raise ValueError('Stitching needs one continuous quad rim')
        i = li.index(edge[0])
        li = li[i:]+li[:i]
        a,b = (me.loops[k].vertex_index for k in li[:2])
        length = (me.vertices[a].co-me.vertices[b].co).length*mm
        borders[a] = (b,li,length)
    while borders:
        root = i = next(iter(borders))
        chain = []
        while True:
            if i not in borders:raise ValueError('Check hem continuity before stitching')
            i,li,length = borders.pop(i)
            chain.append((li,length))
            if i==root:break
        perimeter = sum(x[1] for x in chain)
        factor = max(1,round(perimeter/6.))/max(perimeter,1.e-6)
        pos = 0
        for li,length in chain:
            end = pos+length*factor
            for k,uv in zip(li,((pos,0),(end,0),(end,1),(pos,1))):
                layer.data[k].uv = uv
            pos = end
