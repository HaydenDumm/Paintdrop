"""Build the Elizabeth comparison fixture from StudioRig.blend in background Blender.

blender -b --factory-startup --disable-autoexec StudioRig.blend --python-exit-code 1 \
  -P tests/demo23.py -- <extracted extension parent> <new output directory>
"""
import json
from pathlib import Path
import sys
import tempfile

import bpy
import numpy as np

assert bpy.app.background and Path(bpy.data.filepath).name == 'StudioRig.blend'
package, destination = sys.argv[-2:]
sys.path.insert(0, package)
from paintdrop import anatomy23, forms, live, patches23, worker

folder = Path(destination)
folder.mkdir(parents=True, exist_ok=True)
target = folder/'LiveStudio.blend'
if target.exists():
    raise FileExistsError(target)

body = 'PD | Production Body'
label = 'Live Studio 0.2.3'
objects = bpy.context.scene.objects
face = objects['PD | Production Face']
face_before = forms.coords(face)
rig_count = len(objects['elizabeth_rig'].data.bones)
results = {}
# Exercise the real sparse worker on the body and corresponding garments.
# The two anatomical regions use matching brush positions on both layers.
for region, garment in [('calf.L', 'Cloth_trousers'), ('shoulder.L', 'Cloth_jacket')]:
    names = [body, garment]
    layers = {}
    with tempfile.TemporaryDirectory(prefix='demo23-', ignore_cleanup_errors=True) as temp:
        root = Path(temp)
        targets = []
        originals = []
        for index, name in enumerate(names):
            obj = objects[name]
            geo = live.geometry(obj.data)
            geo['v'] = forms.coords(obj).astype('f')
            originals.append(geo['v'])
            center, radius = anatomy23.bounds(obj, region)
            cache = root/str(index)
            cache.mkdir()
            for k in ('v', 'f', 'mask'):
                np.save(cache/(k+'.npy'), geo[k])
            bounds = dict(center=center, radius=.84*radius, region=region, symmetry=True)
            brushes = [dict(bounds, op='polish', strength=.36)]
            if region == 'calf.L':
                brushes.insert(0, dict(bounds, op='scale', factor=[1.025,1.025,1.], strength=.75))
            targets.append(dict(cache=str(cache), brushes=brushes))
        print('Checking', region)
        report = patches23.process(root, dict(targets=targets), worker.smooth_mesh)
        for index, name in enumerate(names):
            obj = objects[name]
            with np.load(root/f'patch{index}.npz') as patch:
                ids, points = patch['ids'], patch['points']
            before = originals[index]
            delta = points - before[ids]
            peak = float(np.linalg.norm(delta, axis=1).max())
            assert 0 < len(ids) < len(before) and 0 < peak < .005
            # Relative layers leave the original rig and expression controls intact.
            key = obj.shape_key_add(name=label+' | '+region.split('.')[0], from_mix=False)
            key.relative_key = obj.data.shape_keys.reference_key
            position = forms.field(key.relative_key.data)
            position[ids] += delta
            key.data.foreach_set('co', position.ravel())
            key.value = 1.
            obj.data.update()
            after = forms.coords(obj)
            untouched = np.ones(len(before), dtype=bool)
            untouched[ids] = False
            assert np.max(np.abs(after[ids]-points)) < 1e-6
            assert np.array_equal(after[untouched].astype('f'), before[untouched])
            layers[name] = dict(report['patches'][index], peak_mm=round(peak*1000, 3))
    results[region] = layers
assert np.array_equal(forms.coords(face), face_before)
bpy.ops.object.select_all(action='DESELECT')
objects[body].select_set(True)
bpy.context.view_layer.objects.active = objects[body]
objects[body].active_shape_key_index = len(objects[body].data.shape_keys.key_blocks)-1
bpy.context.scene['Paintdrop comparison'] = label
bpy.context.scene['Paintdrop patch report'] = json.dumps(results)
bpy.context.view_layer.update()
assert 'FINISHED' in bpy.ops.wm.save_as_mainfile(filepath=str(target), copy=True, compress=True)
# Reopen only the new comparison file in this disposable process.
assert 'FINISHED' in bpy.ops.wm.open_mainfile(filepath=str(target), load_ui=False, use_scripts=False)
objects = bpy.context.scene.objects
assert len(objects['elizabeth_rig'].data.bones) == rig_count
assert np.array_equal(forms.coords(objects['PD | Production Face']), face_before)
assert not [im.name for im in bpy.data.images if im.source == 'FILE' and not im.packed_file]
for region, layers in results.items():
    for name in layers:
        key = objects[name].data.shape_keys.key_blocks[label+' | '+region.split('.')[0]]
        assert key.value == 1.
print('Verified', target, results)
