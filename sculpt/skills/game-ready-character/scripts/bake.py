"""Stage: every map in one go from the full sculpt onto the light mesh (one Blender session: loading twice costs more than baking).
bake.py -- <char> <work> [color normal place curv ao shine part]   default: all that make sense for the source.
Results are .npy arrays, rows from the bottom; -1 or nan where nothing was hit."""
import json
from kit import *
c = settings(); R = c.SIZE; bpy.ops.wm.open_mainfile(filepath=w('low.blend')); sc = bpy.context.scene; low = bpy.data.objects['low']; P, G, d = sculpt(c); info = json.load(open(w('materials.json'))); mats = info['materials']; many = len(info['parts']) > 1 or len(mats) > 1
me = mesh('high', P, G, corner_uv(d), d['mat']); high = add('high', me); log('loaded'); passes = REST or ['color', 'normal', 'place', 'curv', 'ao'] + (['part'] if many else []) + (['label'] if 'label' in d else [])
if 'curv' in passes: # height above the smoothed surface: ridges (piping, quilting) brighter than .5, grooves darker; r fine, g wide
    n = len(P); nb = around(edges(G), n); VN = normals(P, G); Y = P.copy(); Hs = []
    for k in range(1, 61):
        Y += (nb(Y) - Y) * .6
        if k in (6, 60): Hs.append(((P - Y) * VN).sum(1) * 1000)
    col = np.ones((n, 4), np.float32); col[:, 0] = np.clip(.5 + Hs[0] / .5, 0, 1); col[:, 1] = np.clip(.5 + Hs[1] / 3, 0, 1); col[:, 2] = .5; me.color_attributes.new('curv', 'FLOAT_COLOR', 'POINT').data.foreach_set('color', col.ravel()); log('relief heights')
for q_ in ('part', 'label'):
    if q_ in passes: me.attributes.new(q_, 'FLOAT', 'FACE').data.foreach_set('value', d[q_].astype(np.float32))
BM = []
for i, k in enumerate(mats):
    m = bpy.data.materials.new(f'high{i}'); m.use_nodes = True; me.materials.append(m); BM.append(m)
def nodes(what):
    for m, k in zip(BM, mats):
        nt = m.node_tree; nt.nodes.clear(); out = nt.nodes.new('ShaderNodeOutputMaterial'); new = nt.nodes.new; link = nt.links.new
        def tex(f): t = new('ShaderNodeTexImage'); t.image = bpy.data.images.load(w(f), check_existing=True); t.image.colorspace_settings.name = 'Non-Color'; return t.outputs[0]
        if what == 'normal':
            b = new('ShaderNodeBsdfDiffuse'); link(b.outputs[0], out.inputs[0])
            if k['normal']: q = new('ShaderNodeNormalMap'); q.uv_map = 'u'; link(tex(k['normal']), q.inputs['Color']); link(q.outputs[0], b.inputs['Normal'])
            continue
        e = new('ShaderNodeEmission'); link(e.outputs[0], out.inputs[0])
        if what == 'color':
            if k['color']: link(tex(k['color']), e.inputs[0])
            else: e.inputs[0].default_value = (*srgb(k['factor']), 1)
        elif what == 'shine': # g roughness, b metal
            if k['rough']: link(tex(k['rough']), e.inputs[0])
            else: e.inputs[0].default_value = (1, k['roughness'], k['metallic'], 1)
        elif what == 'place': g = new('ShaderNodeNewGeometry'); a = new('ShaderNodeVectorMath'); a.inputs[1].default_value = (2, 2, 2); link(g.outputs['Position'], a.inputs[0]); link(a.outputs[0], e.inputs[0])
        elif what in ('curv', 'part', 'label'): q = new('ShaderNodeAttribute'); q.attribute_name = what; link(q.outputs['Color' if what == 'curv' else 'Fac'], e.inputs[0])
        elif what == 'ao': a = new('ShaderNodeAmbientOcclusion'); a.samples = 4; a.inputs['Distance'].default_value = .05; link(a.outputs['AO'], e.inputs[0])
lm = bpy.data.materials.new('low'); lm.use_nodes = True; im = bpy.data.images.new('bake', R, R, alpha=True, float_buffer=True); im.colorspace_settings.name = 'Non-Color'; t = lm.node_tree.nodes.new('ShaderNodeTexImage'); t.image = im; lm.node_tree.nodes.active = t; low.data.materials.clear(); low.data.materials.append(lm); low.data.polygons.foreach_set('material_index', np.zeros(len(low.data.polygons), np.int32))
sc.render.engine = 'CYCLES'; pr = bpy.context.preferences.addons['cycles'].preferences
for kind in ('OPTIX', 'CUDA', 'HIP', 'METAL', 'ONEAPI'):
    try: pr.compute_device_type = kind; pr.get_devices(); use = [v for v in pr.devices if v.type == kind]
    except TypeError: use = []
    if use: break
for v in pr.devices: v.use = v in use
sc.cycles.device = 'GPU' if use else 'CPU'; print('baking on', [v.name for v in use] or 'the processor (slow)'); sc.cycles.use_denoising = False; sc.render.use_persistent_data = True; b = sc.render.bake; b.margin = 0; b.use_selected_to_active = True; b.cage_extrusion = getattr(c, 'CAGE', .0016); b.max_ray_distance = getattr(c, 'REACH', .0045); b.use_clear = True
for o in sc.objects: o.select_set(True)
bpy.context.view_layer.objects.active = low
for what in passes:
    nodes(what); sc.cycles.samples = dict(color=8, normal=8, place=1, part=1, label=1, curv=4, ao=6, shine=4)[what]; bpy.ops.object.bake(type='NORMAL' if what == 'normal' else 'EMIT', normal_space='TANGENT'); a = np.empty(R * R * 4, np.float32); im.pixels.foreach_get(a); a = a.reshape(R, R, 4); hit = a[..., 3] > .5
    if what == 'place': np.save(w('place.npy'), np.where(hit[..., None], a[..., :3] - 2, np.nan).astype(np.float32))
    elif what == 'ao': np.save(w('ao.npy'), a[..., 0].astype(np.float16))
    elif what in ('part', 'label'): np.save(w(what + '.npy'), np.where(hit, np.round(a[..., 0]), -1).astype(np.int16))
    else: np.save(w(what + '.npy'), np.where(hit[..., None], a[..., :3], -1).astype(np.float16))
    log(f'{what}: covered {hit.mean() * 100:.1f}%')
