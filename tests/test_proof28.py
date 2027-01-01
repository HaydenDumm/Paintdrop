"""Background proof regression in Blender. No artist project or UI needed."""
import sys
import json
import os
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import boot26
import bpy
import numpy as np
import shapes26
from paintdrop import forms, proof28, sculpt28

models = shapes26.head('Review test', drop=.02)
obj = models['head']
eyes = models['eyes']
eyes[0].data.materials[1].diffuse_color = [.48, .14, .01, 1]
before = forms.coords(obj)
after = before.copy()
delta = np.exp(-((before[:, 2]-1.58)**2 + before[:, 0]**2)/.00016)
after[:, 1] -= .008*delta
out = Path(boot26.home.name)/'preview.png'
images = list(bpy.data.images)
selection = list(bpy.context.selected_objects)
active = bpy.context.active_object
design = dict(include=[e.name for e in eyes], size=160)
stamp = proof28.stamp(obj, design)
start = time.perf_counter()
info = proof28.render(obj, before, None, design, out)
elapsed = time.perf_counter()-start
assert info['cached_tiles'] == 0
assert info['height'] == 320 and info['width'] == 640
assert info['rows'] == ['before_clay', 'before_material']
data = out.read_bytes()
assert data.startswith(b'\x89PNG')
start = time.perf_counter()
assert proof28.render(obj, before, None, design, out)['cached_tiles'] == 4
warm = time.perf_counter()-start
assert out.read_bytes() == data
assert stamp == proof28.stamp(obj, design)
info = proof28.render(obj, before, after, design, out)
assert info['cached_tiles'] == 4
assert info['height'] == 800
assert info['drift']['front']['max_depth_local'] > .001
assert info['drift']['side']['added_px'] > 0
json.dumps(info, allow_nan=False)
assert info['frames']['front']['view'] == 'front'
assert info['frames']['side']['view'] == 'right'
assert 'three_quarter' not in info['frames']
if '--keep-proof' in sys.argv:
    Path(sys.argv[sys.argv.index('--keep-proof')+1]).write_bytes(out.read_bytes())
other = Path(boot26.home.name)/'crop.png'
design2 = dict(design, views=['side'], crop=[.2, .2, .81, .7],
               wire=True, section={'axis':'x','value':0},
               references={'side':dict(path=str(out), crop=[.25, 0, .5, .2])})
info = proof28.render(obj, before, after, design2, other)
assert info['height'] == 1600 and info['rows'][0] == 'reference'
assert stamp != proof28.stamp(obj, design2)
turned = dict(design2, forward='+Y', views=['front','side','rear','right'])
info = proof28.render(obj, before, None, turned, other)
assert info['frames']['front']['view'] == 'back'
assert info['frames']['side']['view'] == 'left'
assert info['frames']['rear']['view'] == 'front'
for view, coord in [('front', -before[:,0]), ('side', -before[:,1])]:
    pixels, _, _ = proof28._project(before, np.asarray(info['center']), info['span'],
                                      160, np.asarray(info['crop']), view, '+Y')
    u0, z0, u1, z1 = info['frames'][view]['frame']
    assert np.allclose(u0+(pixels[:,0]+.5)/160*(u1-u0), coord)
    assert np.allclose(z1-(pixels[:,1]+.5)/160*(z1-z0), before[:,2])
# The target position is guarded by the caller. The auxiliary stamp must
# remain stable on an unrelated stroke, even if quads retriangulate.
obj.data.vertices[0].co.x += .005
obj.data.update()
assert proof28.stamp(obj, design) == stamp
obj.data.vertices[0].co = before[0]
obj.data.update()
eyes[0].location.x += .001
bpy.context.view_layer.update()
assert stamp != proof28.stamp(obj, design)
assert proof28.render(obj, before, after, design, out)['cached_tiles'] == 0
assert np.array_equal(before, forms.coords(obj))
assert list(bpy.data.images) == images
assert list(bpy.context.selected_objects) == selection
assert bpy.context.active_object == active
mat = obj.material_slots[0].material
mat.use_nodes = True
nodes = mat.node_tree.nodes
tex = nodes.new('ShaderNodeTexImage')
tex.image = bpy.data.images.new('Proof texture', width=16, height=16)
shader = next(n for n in nodes if n.type == 'BSDF_PRINCIPLED')
mat.node_tree.links.new(tex.outputs['Color'], shader.inputs['Base Color'])
old = proof28.stamp(obj, design)
tex.image.pixels.foreach_set(np.ones(16*16*4, 'f'))
tex.image.update()
assert proof28.stamp(obj, design) != old

# A new painted swatch, a wire overlay and a replaced reference invalidate
# their respective cached images. Preserve the timestamp to mimic a file sync.
one = dict(size=128, views=['front'])
proof28.render(obj, before, None, one, out)
last = out.read_bytes()
tex.image.pixels.foreach_set(np.tile(np.array([1, .1, .05, 1], 'f'), 16*16))
tex.image.update()
assert proof28.render(obj, before, None, one, out)['cached_tiles'] == 0
assert last != out.read_bytes()
assert proof28.render(obj, before, None, dict(one, wire=True), out)['cached_tiles'] == 0
assert proof28.stamp(obj, one) != proof28.stamp(obj, dict(one, wire=True))
ref = Path(boot26.home.name)/'palette.png'
ref.write_bytes(proof28.png(np.full((24, 24, 3), [.8, .4, .4])))
timestamp = ref.stat().st_mtime_ns
with_ref = dict(one, references={'front':str(ref)})
old = proof28.stamp(obj, with_ref)
proof28.render(obj, before, None, with_ref, out)
last = out.read_bytes()
ref.write_bytes(proof28.png(np.full((24, 24, 3), [.4, .4, .8])))
os.utime(ref, ns=(timestamp, timestamp))
assert proof28.stamp(obj, with_ref) != old
proof28.render(obj, before, None, with_ref, out)
assert out.read_bytes() != last
loaded = bpy.data.images.load(str(ref), check_existing=False)
tex.image = loaded
try:
    clean = proof28.stamp(obj, one)
    loaded.pixels.foreach_set(np.ones(24*24*4, 'f'))
    loaded.update()
    assert proof28.stamp(obj, one) != clean
finally:
    tex.image = None
    bpy.data.images.remove(loaded)
attr = obj.data.color_attributes.new('Review color', 'FLOAT_COLOR', 'POINT')
color = nodes.new('ShaderNodeVertexColor')
color.layer_name = attr.name
mat.node_tree.links.new(color.outputs['Color'], shader.inputs['Base Color'])
old = proof28.stamp(obj, one)
attr.data[0].color = [.01, .08, .88, 1]
assert proof28.stamp(obj, one) != old

# An off-center box distinguishes which of its faces was picked. Confirm the
# hit, both projected coordinates, and the frame handed off to contour tools.
verts = np.array([[x, y, z] for z in (2., 4.) for x, y in
                  [(1., -2.), (3., -2.), (3., -.5), (1., -.5)]])
box = shapes26.solid('Pick', verts, [(0,3,2,1), (4,5,6,7), (0,1,5,4),
                                     (1,2,6,5), (2,3,7,6), (3,0,4,7)])
geo = dict(v=verts, f=forms.faces(box))
for forward in ('-Y', '+Y'):
    test = dict(forward=forward, views=['front', 'side'], size=128,
                crop=[.22, .18, .8, .75], material=False)
    info = proof28.render(box, verts, None, test, other)
    axes = {'-Y':[(2.1, -2., 3.2), (3., -1.1, 3.2)],
            '+Y':[(2.1, -.5, 3.2), (1., -1.1, 3.2)]}
    for view, point in zip(test['views'], axes[forward]):
        pix, _, _ = proof28._project(np.asarray([point]), np.array(info['center']),
                                    info['span'], 128, np.array(info['crop']), view, forward)
        uv = ((pix[0]+.5)/128).tolist()
        hit, = sculpt28.sample(geo, [[view, *uv]], info['frames'])
        assert np.allclose(hit, point), (view, forward, hit)
        steps = [dict(op='contour', tile=view, at=[uv], targets=[uv]),
                 dict(op='move', tile=view, at=[uv])]
        contour, move = sculpt28.resolve_steps(geo, steps, {'picture':info})
        assert np.allclose(contour['anchors'][0], point)
        assert np.allclose(move['center'], point)
        assert contour['view'] == info['frames'][view]['view']
        assert contour['frame'] == info['frames'][view]['frame']
for bad in [dict(focus=[1,2]),dict(focus=[0,0,1e9]),dict(size=0), dict(crop=[0,0,0,1]), dict(views=['fish']), dict(include=['missing'])]:
    try:
        proof28.render(obj, before, None, bad, out)
    except ValueError:
        pass
    else:
        raise AssertionError(bad)
proof28.clear()
print('PASS proof28. First %.3fs cached %.3fs'%(elapsed, warm))
