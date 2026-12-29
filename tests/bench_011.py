"""Isolated, local release comparison on a project's own fixtures.

Run with Blender in the project root. Each process uses only one staged
extension directory and reads only saved meshes. No add-on installation.
Example (using each extraction of the installable ZIP as a stage)::

    blender -b --factory-startup --disable-autoexec -t 2 --python-exit-code 1 \
        -P tests/bench_011.py -- --stage dist/baseline/paintdrop --project P --label 010
    blender -b --factory-startup --disable-autoexec -t 2 --python-exit-code 1 \
        -P tests/bench_011.py -- --stage dist/stage/paintdrop --project P --label 011

Optional --cases juno pobi leshra elizabeth. Run baseline first to generate
a shared Leshra test fixture from the project's reference sheet. The Source
rig diagnostic produces aggregate numbers only, and no raw model data.
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import bpy
import numpy as np

REPO = Path(__file__).resolve().parents[1]
CASES = ['elizabeth', 'pobi', 'leshra', 'juno']


def load_mesh(path, name):
    with bpy.data.libraries.load(str(path)) as (src, dest):
        if name not in src.objects:
            raise ValueError(f'{name} missing in {path}')
        dest.objects = [name]
    obj = dest.objects[0]
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    bpy.context.view_layer.update()
    return obj


def run_task(obj, action, **kwargs):
    start = time.monotonic()
    result = live.dispatch(dict(action=action, object=obj.name, **kwargs))
    job_id = result['job']
    while result['state'] == 'running' and time.monotonic() - start < 300:
        time.sleep(.1)
        result = live.dispatch(dict(action='status', job=job_id))
    if result['state'] != 'ready':
        raise RuntimeError(result)
    commit_start = time.monotonic()
    result = live.dispatch(dict(action='apply', job=job_id))
    result['apply_seconds'] = round(time.monotonic()-commit_start,3)
    if result['state'] != 'applied':
        raise RuntimeError(result)
    result.pop('job', None)
    result['seconds'] = round(time.monotonic() - start, 3)
    return result


def juno():
    # Orthogonal regression check on the reconstruction classifier. The rig
    # supplies only coarse limb ownership. Compare to finer bone assignments.
    sys.path.insert(0, str(REPO/'sculpt/tests'))
    from train_anatomy import load
    sys.path.insert(0, str(stage/'sculpt/engine'))
    import recognition
    rules = {
        'shoulder': ('bip_upperarm_hlp_01',),
        'upper_arm': ('bip_upperarm_hlp_02', 'bip_upperarm_hlp_03'),
        'forearm': ('bip_lowerarm',),
        'hand': ('bip_hand', 'bip_pinky', 'bip_ring', 'bip_thumb', 'bip_middle', 'bip_index'),
        'thigh': ('bip_hip_hlp',),
        'shin': ('bip_knee',),
        'foot': ('bip_foot', 'toe_', 'bip_toe'),
    }
    records = {}
    for path in sorted((project/'references/models').rglob('*juno*.mdl')):
        p, bone = load(path)
        slots = np.full(len(p), -1)
        truth = np.full(len(p), '', dtype='U16')
        for i, (region, prefixes) in enumerate(rules.items()):
            match = np.fromiter((s.startswith(prefixes) for s in bone), bool)
            slots[match] = 0 if i < 4 else 1
            truth[match] = region
        for owner, prefixes in [
            (2, ('bip_spine', 'bip_hips', 'bip_ass', 'bip_breast', 'breast_nipp', 'bip_collar')),
            (3, ('bip_head', 'c_eyelid', 'c_eye_offset', 'c_nose', 'c_lips', 'c_chin', 'c_cheek')),
        ]:
            slots[np.fromiter((s.startswith(prefixes) for s in bone), bool)] = owner
        raw = path.with_suffix('.vvd').read_bytes()
        offset = int.from_bytes(raw[56:60], 'little')
        normals = np.ndarray((len(p), 3), '<f4', raw, offset + 28, strides=(48, 4))
        p[:, 2] = p[:, 2].max() - p[:, 2]
        p *= 1000 / np.ptp(p[:, 2])
        labels, idx, *_ = recognition.classify(
            p, normals * [1, 1, -1], slots,
            [dict(name=k) for k in ['arm', 'leg', 'torso', 'head']], dict(mode='humanoid'))
        mask = truth != ''
        matches = (labels[idx] == truth)[mask]
        records[str(len(p))] = dict(mapped=int(mask.sum()), correct=int(matches.sum()),
                                    accuracy=round(float(matches.mean()), 5))
    if not records:
        raise FileNotFoundError('Missing Source MDL/VVD pair')
    return dict(rigs=records, note='Conditional limb labels vs dominant bones. '
                'The 29734-point rig supplied the prior. The two rigs are related.')


def build_leshra(fresh=False):
    path = root / ('branch-test' if fresh else 'leshra')
    fixture = path/'work/reconstruction.blend'
    if fixture.exists() and not fresh:
        return fixture
    if label != '010' and not fresh:
        raise FileNotFoundError('Run baseline first to generate a shared test fixture')
    (path/'work').mkdir(parents=True, exist_ok=True)
    engine = stage / 'sculpt/engine'
    sheet = project/'references/champions/leshra/leshra_costume_body.png'
    (path/'front.png').write_bytes(sheet.read_bytes())
    pictures = {k: dict(file='front.png', box=box)
                for k, box in [('front', [0, 0, 644, 941]), ('side', [644, 0, 1008, 941]),
                               ('back', [1008, 0, 1672, 941])]}
    pictures['side']['flip'] = True
    (path/'dots.json').write_text(json.dumps(dict(
        height=2.286, head=[0, 230], pictures=pictures, parts=[])), encoding='utf8')
    subprocess.run([bpy.app.binary_path, '-b', '--factory-startup', '--disable-autoexec',
                    '-t', '2', '--python-use-system-env', '--python-exit-code', '1',
                    '-P', str(engine/'dots.py'), '--', str(path), str(path/'work'),
                    'reconstruct', 'fast', 'mode=humanoid'], check=True,
                   env=dict(os.environ, PYTHONPATH=str(engine)))
    return fixture


def geometry_case(name):
    if name == 'pobi':
        obj = load_mesh(project/'art/pobi/dots/base.blend', 'head')
    else:
        obj = load_mesh(build_leshra(), 'Reconstruction')
    mesh = obj.data
    g = live.geometry(mesh)
    regions = [r['region'] for r in live.regions(obj)] if label == '011' else []
    clean, f = g['v'].copy(), g['f']
    normal = live.array(mesh.vertices, 'normal', 3)
    # Repeatable injected noise limited to 12% of the local shortest edge.
    edges = live.array(mesh.edges, 'vertices', 2, 'i')
    lens = np.linalg.norm(clean[edges[:, 0]] - clean[edges[:, 1]], axis=1)
    local = np.full(len(clean), np.inf)
    np.minimum.at(local, edges[:, 0], lens)
    np.minimum.at(local, edges[:, 1], lens)
    local[~np.isfinite(local)] = 0
    err = np.random.default_rng(117).uniform(-.12, .12, len(clean)) * local
    noisy = (clean + normal * err[:, None]).astype('f')
    mesh.vertices.foreach_set('co', noisy.ravel())
    mesh.update()
    start = time.monotonic()
    obj_label = 'Pobi head' if name == 'pobi' else 'Leshra reconstruction'
    task = run_task(obj, 'polish', region=obj_label, strength=.65)
    elapsed = time.monotonic() - start
    after = live.geometry(mesh)
    if not np.isfinite(after['v']).all():
        raise ValueError('Non-finite coordinates after polish')
    def rms(a):
        return round(float(np.sqrt(np.mean(a.astype(float)**2))) * 1000, 5)
    def metrics(v):
        disp = v - clean
        d = np.linalg.norm(disp, axis=1)
        return dict(normal_rmse_mm=rms(np.sum(disp * normal, axis=1)),
                    distance_rmse_mm=rms(d), p95_mm=round(float(np.percentile(d, 95))*1000, 5))
    render_clay(name, clean, noisy, after['v'], f)
    return dict(target=obj_label, regions=regions, vertices=len(clean), triangles=len(f),
                topology_preserved=bool(np.array_equal(f, after['f'])),
                seconds=round(elapsed, 3), before=metrics(noisy), after=metrics(after['v']),
                job=task, note='Perturbation recovery against original sculpt. '
                'This does not grade anatomical correctness or prove shape quality.')


def ray_map(v, f, width, height, side, padding=0):
    """Independent orthographic visibility and interpolation for comparisons."""
    from mathutils.bvhtree import BVHTree
    tree = BVHTree.FromPolygons(v.tolist(), f.tolist(), all_triangles=True)
    lo, hi = v.min(axis=0), v.max(axis=0)
    xs = (np.arange(width)+.5)/width
    zs = (np.arange(height)+.5)/height
    if side > 0:
        xs = 1-xs
    x0, y0, z0 = lo
    dx, dy, dz = hi-lo
    x = x0 + dx * (xs*(1+padding*2)-padding)
    z = z0 + dz * (1+padding-zs*(1+padding*2))
    y = (hi[1]+1) if side > 0 else (lo[1]-1)
    direction = (0, -side, 0)
    idx = np.full((height, width), -1, 'i')
    for j, zz in enumerate(z):
        for i, xx in enumerate(x):
            face = tree.ray_cast((xx, y, zz), direction)[2]
            if face is not None:
                idx[j, i] = face
    visible = idx >= 0
    row, col = np.where(visible)
    ids = idx[visible]
    pts = v[f[ids]][:, :, [0, 2]].astype(float)
    a, b, c = pts.transpose(1, 0, 2)
    q = np.column_stack((x[col], z[row]))
    det = lambda l, r: l[:, 0]*r[:, 1]-l[:, 1]*r[:, 0]
    d = det(b-a, c-a)
    d[np.abs(d)<1e-16] = 1e-16
    beta = det(q-a, c-a)/d
    gamma = det(b-a, q-a)/d
    weights = np.clip(np.column_stack((1-beta-gamma, beta, gamma)), 0, 1)
    weights /= weights.sum(axis=1, keepdims=True)
    return visible, ids, weights


def write_rgb(filename, buf):
    h, w, _ = buf.shape
    im = bpy.data.images.new('Bench', width=w, height=h, alpha=False)
    try:
        rgba = np.ones((h, w, 4), 'f')
        rgba[:, :, :3] = np.clip(buf[::-1], 0, 1)
        im.pixels.foreach_set(rgba.ravel())
        im.filepath_raw = str(output/filename)
        im.file_format = 'PNG'
        im.save()
    finally:
        bpy.data.images.remove(im)


def render_clay(name, clean, noisy, polished, f):
    if label == '011':
        render_wire(name, polished, f, -1, 880 if name == 'pobi' else 540)
    frames = []
    for v in [clean, noisy, polished]:
        a, b, c = v[f].transpose(1, 0, 2)
        n = np.cross(b-a, c-a)
        normal = np.zeros_like(v)
        for i in range(3):
            np.add.at(normal, f[:, i], n)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
        w = 410 if name == 'pobi' else 290
        h = round(w*np.ptp(v[:, 2])/np.ptp(v[:, 0]))
        vis, ids, bary = ray_map(v, f, w, h, -1, .025)
        pix = np.einsum('ijk,ij->ik', normal[f[ids]], bary)
        light = np.clip(.62 + pix @ [-.38, -.18, .42], .18, 1)
        img = np.full((h, w, 3), [.085, .093, .12], 'f')
        img[vis] = light[:, None] * [.89, .9, .97]
        frames.append(img)
    write_rgb(name + '.png', np.column_stack([x[:min(map(len, frames))] for x in frames]))


def render_wire(name, v, f, side, width):
    """Depth-test triangulation. Width below is in screen pixels."""
    height = round(width * np.ptp(v[:, 2])/np.ptp(v[:, 0]))
    keep, ids, bary = ray_map(v, f, width, height, side, .025)
    triangles = v[f][:, :, [0, 2]] * width / (1.05*np.ptp(v[:, 0]))
    a, b, c = triangles.transpose(1, 0, 2)
    area = abs((b-a)[:, 0]*(c-a)[:, 1] - (b-a)[:, 1]*(c-a)[:, 0])
    lengths = np.stack([np.linalg.norm(p-q, axis=1) for p, q in [(b, c), (a, c), (a, b)]], axis=1)
    altitude = area[:, None]/np.maximum(lengths, 1e-7)
    distance = (bary*altitude[ids]).min(axis=1)
    mix = np.clip(.87-distance, 0., 1.)[:, None]
    image = np.full((height, width, 3), [.082, .09, .12], 'f')
    image[keep] = [.11, .16, .2] + mix * [.46, .68, .67]
    write_rgb(name+'-wire.png', image)


def elizabeth():
    obj = load_mesh(project/'art/elizabeth/0.3.4/work/Elizabeth - Paintdrop 0.1.blend',
                    'Cloth_trousers')
    mesh = obj.data
    g = live.geometry(mesh)
    sheet = project/'references/champions/elizabeth/The Huntress/elizabeth_costume_body.png'
    reference = bpy.data.images.load(str(sheet), check_existing=False)
    w, h = reference.size
    assert (w, h) == (1536, 1024), 'Review the garment crop for the new sheet'
    src = live.pixels(reference)[::-1, :, :3]
    # Star buckle is at +Y on this specific mesh, opposite Blender's default
    # front view. Front art goes on local +Y and back art on local -Y.
    boxes = [('back', 220, 344, 410, 780), ('front', 1128, 344, 1318, 780)]
    views = [dict(view=side, crop=[l/w, t/h, r/w, b/h], reference=str(sheet))
             for side, l, t, r, b in boxes]
    options = dict(slot=0, strength=.65, relief=.7, reference=str(sheet), weave=True,
                   crop=[.806, .496, .849, .58], region='indigo jeans')
    if label == '011':
        options.update(views=views, fabric='denim', maps=True)
    task = run_task(obj, 'texture', **options)
    after = live.geometry(mesh)
    assert all(np.array_equal(g[k], after[k]) for k in ['v', 'f'])
    mat = mesh.materials[0]
    maps = live.images(mat)
    images = [n.image for n in mat.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image]
    color = live.pixels(maps['color'].image)
    uv = live.array(mesh.uv_layers.active.data, 'uv', 2)[
        live.array(mesh.loop_triangles, 'loops', 3, 'i')]
    def sample(side, w, h):
        keep, ids, bary = ray_map(g['v'], g['f'], w, h, side)
        coord = np.einsum('ijk,ij->ik', uv[ids], bary)
        uw = color.shape[1]
        uh = color.shape[0]
        x, y = np.clip(coord * [uw, uh] - .5, 0, [uw-1.001, uh-1.001]).T
        u, v = x.astype(int), y.astype(int)
        dx, dy = (x-u)[:, None], (y-v)[:, None]
        a = color[v, u]*(1-dx)+color[v, u+1]*dx
        b = color[v+1, u]*(1-dx)+color[v+1, u+1]*dx
        view = np.full((h, w, 3), [.09, .1, .13], 'f')
        view[keep] = (a*(1-dy)+b*dy)[:, :3]
        return view, keep
    visual = []
    score = {}
    for side, l, t, r, b in boxes:
        sign = 1 if side == 'back' else -1
        name = 'front_art' if sign > 0 else 'rear_art'
        view, keep = sample(sign, r-l, b-t)
        target = src[t:b, l:r]
        # Fixed, release-independent patch test. Exclude the belt, boots,
        # warm accessories, blue scarf and neutral pixels around the legs.
        red, green, blue = 255 * target.transpose(2, 0, 1)
        rows = np.arange(t, b)[:, None]
        mask = keep & (rows >= (448 if sign > 0 else 428)) & (rows < 750)
        mask &= (blue-red > 6) & (blue-red < 29) & (blue-green > 8)
        mask &= (blue-green < 36) & (red > 22) & (red < 112)
        assert mask.sum() > 10000
        diff = np.abs(view[mask]-target[mask])
        score[name] = dict(pixels=int(mask.sum()), mae_rgb_255=round(float(diff.mean()*255), 3))
        visual.append(sample(sign, 2*(r-l), 2*(b-t))[0])
    write_rgb('elizabeth.png', np.column_stack(visual))
    write_rgb('albedo.png', color[::-1, :, :3])
    if label == '011':
        material_path = output/'Elizabeth-denim.blend'
        bpy.data.libraries.write(str(material_path), {mat}, fake_user=True, compress=True)
        render_wire('elizabeth', g['v'], g['f'], -1, 700)
        maps = dict(maps)
        for node in mat.node_tree.nodes:
            if node.type == 'TEX_IMAGE' and node.label in ('Paintdrop roughness', 'Paintdrop ao'):
                maps[node.label.split()[-1]] = node
        for name in ('normal', 'roughness', 'ao'):
            if name in maps:
                write_rgb(name+'.png', live.pixels(maps[name].image)[::-1, :, :3])
    return dict(regions=[r['region'] for r in live.regions(obj)] if label=='011' else [],
                vertices=len(g['v']), triangles=len(g['f']), geometry_unchanged=True,
                images=[dict(size=list(im.size), colorspace=im.colorspace_settings.name,
                             packed=bool(im.packed_file)) for im in images],
                score=score, job=task,
                note='Visible unlit RGB vs the same two reference regions used for fitting. '
                     'A consistency metric, not a validation on unseen artwork.')


def report():
    """Render a portable offline comparison once all benchmark results exist."""
    paths = {(release, key): root/release/(key+'.json')
             for release in ['010', '011'] for key in CASES}
    if not all(p.is_file() for p in paths.values()):
        return
    results = {k: json.loads(p.read_text('utf8')) for k, p in paths.items()}
    rows = []
    def metric(label, case, func, digits=3):
        old, new = [func(results[v, case]) for v in ('010', '011')]
        row = f'<tr><th>{label}</th><td>{old:.{digits}f}</td><td>{new:.{digits}f}</td></tr>'
        rows.append(row)
    for face, name in [('front_art', 'Front'), ('rear_art', 'Back')]:
        metric(f'{name} mean absolute RGB error', 'elizabeth',
               lambda item: item['score'][face]['mae_rgb_255'])
    metric('Texture job, seconds', 'elizabeth', lambda item: item['job']['seconds'], 2)
    if all('apply_seconds' in results[v,'elizabeth']['job'] for v in ('010','011')):
        metric('Main thread apply, seconds','elizabeth',lambda item:item['job']['apply_seconds'],3)
    cloth = ''.join(rows)
    rows.clear()
    for case in ('pobi', 'leshra'):
        metric(case.title() + ' position RMS, mm', case, lambda item: item['after']['distance_rmse_mm'], 5)
        metric(case.title() + ' normal RMS, mm', case, lambda item: item['after']['normal_rmse_mm'], 5)
        metric(case.title() + ' polish, seconds', case, lambda item: item['seconds'], 2)
    geometry = ''.join(rows)
    rows.clear()
    for k in results['010', 'juno']['rigs']:
        metric(f'Rig with {int(k):,} records, % correct', 'juno',
               lambda item: item['rigs'][k]['accuracy']*100)
    def table(rows):
        return ('<table><thead><tr><th>Measurement</th><th>0.1</th><th>0.1.1</th>'
                '</tr></thead><tbody>'+rows+'</tbody></table>')
    def pair(name, alt, cls=''):
        return f"""<div class="pair {cls}">"""+''.join(
            f'<figure><figcaption>{tag}</figcaption><img src="{v}/{name}.png" alt="{alt}"></figure>'
            for v, tag in [('010','Paintdrop 0.1'), ('011','Paintdrop 0.1.1')])+'</div>'
    def mesh_info(name):
        item = results['011', name]
        detail = f"{item['vertices']:,} vertices · {item['triangles']:,} triangles"
        return f'<p>{detail} · <a href="011/{name}-wire.png">View triangulation</a></p>'
    def score(item):
        measures = item['score'].values()
        return sum(x['mae_rgb_255']*x['pixels'] for x in measures)/sum(x['pixels'] for x in measures)
    def change(case, fn):
        return 100*(1-fn(results['011',case])/fn(results['010',case]))
    def position(x):
        return x['after']['distance_rmse_mm']
    extra = results['011', 'elizabeth'].get('mask_note', '')
    import runpy
    crown = runpy.run_path(str(Path(__file__).with_name('crown_case.py')))['section'](root/'011')
    live_rows = ''
    timing = [root/v/'live.json' for v in ('010','011')]
    if all(p.is_file() for p in timing):
        a,b = [json.loads(p.read_text('utf8')) for p in timing]
        live_rows = f'''<h2>Repeated local editing</h2>
<p>Six passes on the same saved Elizabeth mesh per version. An independent vertex
edit on the opposite end of the mesh was preserved in {a['preserved']+b['preserved']} of 12 trials.
The median excludes the first job and uses a 20 ms status interval.</p>
{table(f"<tr><th>First brush, seconds</th><td>{a['seconds'][0]:.3f}</td><td>{b['seconds'][0]:.3f}</td></tr><tr><th>Repeat median, seconds</th><td>{a['repeat_median']:.3f}</td><td>{b['repeat_median']:.3f}</td></tr>")}
<p>The new worker stays available for 90 idle seconds. The result depends on mesh size,
brush coverage and startup time. These figures measure processing latency, not viewport frame rate.</p>'''
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Paintdrop · Character benchmarks</title><style>
body{{background:#11131b;color:#e5e9fb;font:16px/1.6 system-ui,sans-serif;margin:auto;
max-width:1050px;padding:4vw}}h1,h2,h3{{letter-spacing:-.03em;line-height:1.15}}
h1{{font-size:clamp(2rem,6vw,4rem);margin:0 0 20px}}
h2{{font-size:1.7rem;margin:2.8rem 0 .5rem}}p{{color:#c0c5da;max-width:85ch}}
strong,figcaption{{color:#88ded1}}.pair{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}
.stack{{grid-template-columns:1fr}}figure{{margin:0;background:#171a22;overflow:hidden;border-radius:12px}}
figcaption{{padding:10px 16px;font-size:.9rem}}img{{width:100%;display:block}}
.stats{{display:flex;gap:1rem;flex-wrap:wrap;margin:1.8rem 0 2.4rem}}
.stats div{{flex:1 1 12rem;background:#1c202c;border:1px solid #363b4c;border-radius:.8rem;padding:1rem}}
.stats b{{display:block;font-size:2rem;font-weight:600;color:#88ded1}}
.compare{{position:relative;max-width:700px;margin:1rem auto}}
.compare img+img{{position:absolute;inset:0;clip-path:inset(0 0 0 50%)}}
.compare i{{width:2px;height:100%;background:#88ded1;position:absolute;top:0;left:50%}}
input{{width:100%;display:block;accent-color:#88ded1;cursor:ew-resize}}
details{{padding:.75rem 1rem;margin:1.2rem 0;border:1px solid #363b4c;border-radius:12px}}
summary{{cursor:pointer;font-weight:600}}table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;margin:1.2rem 0}}
td,th{{padding:.6rem;text-align:right;border-bottom:1px solid #303444}}
th:first-child{{text-align:left}}tbody th{{font-weight:400}}thead{{color:#88ded1}}
a{{color:#8bcdfd}}@media(max-width:560px){{.pair{{grid-template-columns:1fr}}td,th{{font-size:.8rem}}}}
</style><main><strong>PAINTDROP &nbsp; / &nbsp; 0.1 → 0.1.1</strong>
<h1>Character benchmarks</h1>
<p>Two releases on the same saved meshes. All tests ran in background Blender.
Timings are single runs including worker startup when needed. They vary with system load. The newer release reuses the texture worker for both polish passes.</p>
<div class="stats">
<div><b>{change('elizabeth', score):.1f}%</b>Lower error on visible indigo pixels</div>
<div><b>{change('pobi', position):.1f}%</b>Lower position error on Pobi</div>
<div><b>{change('leshra', position):.1f}%</b>Lower position error on Leshra</div>
</div>
<h2>Elizabeth · reference transfer</h2>
<p>Front and rear unlit base color viewed on the same jeans mesh. Both runs start from the
packed 2K checkpoint and use the same swatch. The newer release also projects two
views from the costume sheet and generates roughness and ambient occlusion maps. {extra}</p>
{pair('elizabeth','Unlit front and back of Elizabeth’s jeans')}
<details><summary>Slide between versions</summary>
<div class="compare"><img src="010/elizabeth.png" alt="Version 0.1">
<img id="next" src="011/elizabeth.png" alt="Version 0.1.1"><i id="line"></i></div>
<label>0.1 on the left · 0.1.1 on the right
<input type="range" value="50" aria-label="Comparison divider" oninput="
document.getElementById('line').style.left=this.value+'%';
document.getElementById('next').style.clipPath='inset(0 0 0 '+this.value+'%)'"></label>
</details>
{mesh_info('elizabeth')}
{table(cloth)}
<p>The score compares visible indigo pixels against the same art used to fit the texture.
It ranges from 0 to 255. Lower error means a closer color match, but does not verify precise
seam placement or alignment on unseen views. Review belt, pocket and knee areas visually.</p>
<p><a href="010/albedo.png">0.1 texture</a> · <a href="011/albedo.png">0.1.1 texture</a> · <a href="011/normal.png">Normal</a>
· <a href="011/roughness.png">Roughness</a> · <a href="011/ao.png">Ambient occlusion</a></p>
<p><a href="011/Elizabeth-denim.blend">Append the 0.1.1 denim material in Blender</a></p>
{live_rows}
<h2>Pobi and Leshra · surface recovery</h2>
<p>Each row shows the original sculpt, a repeatable perturbation along vertex normals, then
one polish pass at 65% strength. The perturbation amplitude is capped at 12% of the local
shortest edge. Both errors measure deviation from the original. Position covers all directions.
Normal measures only displacement along each original vertex normal.</p>
{table(geometry)}
<h3>Pobi · head</h3>
{mesh_info('pobi')}
{pair('pobi','Pobi’s original, perturbed and polished head','stack')}
<h3>Leshra · automatic reconstruction</h3>
{mesh_info('leshra')}
<p>The same baseline reconstruction was used for both polish tests. The initial humanoid
tracing merged the antler branches into the head. Smoothing cannot recover that missing
structure. These scores only test recovery of the supplied surface.</p>
{pair('leshra','Leshra’s original, perturbed and polished test mesh')}
{crown}
<h2>Juno · limb classification</h2>
{table(''.join(rows))}
<p>The rig provides coarse limb ownership. These scores compare the reconstruction engine’s
finer region labels with the dominant bone on mapped limb records only. The smaller rig
supplied the prior and the two rigs share geometry. This is a regression check.</p>
<p>Per-case measurements are in the adjacent 010 and 011 directories.</p></main></html>"""
    (root/'report.html').write_text(html, encoding='utf8')


def main():
    global project, stage, label, output, root, live
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--label', choices=['010', '011'], required=True)
    parser.add_argument('--diagnostics', action='store_true',
                        help='Refresh image plates after checking against saved scores')
    parser.add_argument('--cases', nargs='+', choices=CASES, default=CASES)
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    if not bpy.app.background:
        raise RuntimeError('Isolated background Blender required')
    stage, project, label = args.stage.resolve(), args.project.resolve(), args.label
    if not (stage/'sculpt/engine/recognition.py').exists():
        raise FileNotFoundError('Extract the extension zip in a new folder')
    root = project/'art/paintdrop-011'
    output = root/label
    output.mkdir(parents=True, exist_ok=True)
    (root/'.gdignore').touch()
    sys.path.insert(0, str(stage.parent))
    os.environ.update(PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    with tempfile.TemporaryDirectory(prefix='pd-bench-') as home:
        os.environ['PAINTDROP_HOME'] = home
        live = importlib.import_module(stage.name+'.live')
        assert Path(live.__file__).resolve().parent == stage
        # Keep both releases under the same low CPU budget. Never affect
        # other processes, profiles or the artist's open Blender session.
        popen = subprocess.Popen
        def capped(args, *a, **kw):
            if isinstance(args, list) and '-t' in args and args[0] == bpy.app.binary_path:
                args = list(args)
                args[args.index('-t')+1] = '2'
            return popen(args, *a, **kw)
        subprocess.Popen = capped
        try:
            for name in args.cases:
                print('Starting', name, flush=True)
                if name == 'juno':
                    result = juno()
                elif name == 'elizabeth':
                    result = elizabeth()
                else:
                    result = geometry_case(name)
                if args.diagnostics:
                    previous = json.loads((output/(name+'.json')).read_text('utf8'))
                    for k in ('score', 'after', 'vertices', 'triangles', 'rigs'):
                        if previous.get(k) != result.get(k):
                            raise RuntimeError('Scores differ, run a fresh comparison')
                    continue
                (output/(name+'.json')).write_text(
                    json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf8')
                print('Measured', name, result, flush=True)
            if 'leshra' in args.cases and label=='011':
                import runpy
                build_leshra(fresh=True)
                runpy.run_path(str(Path(__file__).with_name('crown_case.py')))['compare'](globals())
            report()
        finally:
            subprocess.Popen = popen
            live.close()


if __name__ == '__main__':
    main()
