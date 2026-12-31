"""Interactive entry points, repeated registration and reference paint guardrails."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import boot26
import bpy
import json
import numpy as np
import shapes26
from paintdrop import core26, hair26, hair27, panel26, panel27, studio26

panel26.register()
hair26.register()
panel27.register()
H = shapes26.head('Example', drop=.02, dense=1.3)['head']
bpy.context.view_layer.objects.active = H
wm = bpy.context.window_manager
wm.pd26_hair_head = H.name
wm.pt26_head = H
for operation in ('lashes','brows'):
    assert bpy.ops.paintdrop.finish27(operation=operation)=={'FINISHED'}
assert bpy.data.objects.get('Brows | '+H.name)
assert bpy.data.objects.get('Lashes | '+H.name)
panel27.execute_step(op='hair_place', head=H.name,
    locks=[dict(at=[u,v]) for u in (-.7,-.25,.25,.7) for v in (.08,.4,.8)])
assert bpy.ops.paintdrop.finish27(operation='hair_check')=={'FINISHED'}
report = json.loads(wm.pd27_report)
assert report['head']==H.name and report['covered_percent']<100
fault = next(x for x in report['faults'] if x['kind']=='scalp')
assert bpy.ops.paintdrop.finish27(operation='select',locks=json.dumps(fault['locks']))=={'FINISHED'}
assert {hair26.row_of(o)['n'] for o in bpy.context.selected_objects}==set(fault['locks'])
assert bpy.ops.paintdrop.finish27(operation='hair_depth')=={'FINISHED'}
assert not wm.pd27_report
print('PASS lash, brow, check, fault selection and depth buttons')
unused = bpy.data.meshes.new('Tick only this')
assert bpy.ops.paintdrop.tidy27()=={'FINISHED'}
item = next(item for item in wm.pd27_items if unused.name in item.label)
assert not any(x.chosen for x in wm.pd27_items)
item.chosen = True
file = Path(boot26.home.name)/'Tidy.blend'
assert bpy.ops.paintdrop.tidy27(remove=True, filepath=str(file))=={'FINISHED'}
assert file.is_file() and not bpy.data.meshes.get('Tick only this')
print('PASS backup and removal buttons')
panel27.unregister()
panel27.register()
panel27.unregister()
hair26.unregister()
panel26.unregister()
print('PASS panel unload and reload')

# A brown lock, similarly coloured backdrop, gold pin and visible skin.
img = bpy.data.images.new('Test strip',256,256)
a = np.ones((256,256,4), np.float32)
a[:,:,:3] = [.48,.41,.39]
a[:,45:210,:3] = [.29,.135,.095]
a[90:120,70:150,:3] = [.99,.65,.09]
a[120:155,70:150,:3] = [.81,.58,.45]
a[90:150,220:,:3] = [.53,.46,.44]
img.pixels.foreach_set(a.ravel())
view = hair27.View(None, img.name)
mask = view.mask([],view.ground+[np.array([.81,.58,.45])])
assert mask[50,90] and not mask[155,90] and not mask[120,90] and not mask[120,232]
a[:,:,:3] = .92
img.pixels.foreach_set(a.ravel())
white = hair27.View(None, img.name)
white.ground = []
lock = hair26.live_hair(H).lock(hair26.names(H)[0])
line = np.array([[128.,5.],[128.,245.]])
strip, weight = hair27.strip(white,line,lock,[],[])
assert white.signature!=view.signature and weight>.9
assert strip[:200].mean()<.72 and strip[-8:].mean()>.88
print('PASS muted brown backdrop, jewellery and skin excluded, pale highlight retained at tip, paint cache follows source pixels')
