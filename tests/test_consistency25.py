"""Reading a sheet, placing it, the look and its removal inside a disposable Blender. Pass the unpacked package's parent after --."""
import json
import os
from pathlib import Path
import sys
import tempfile

import bpy
import numpy as np

assert bpy.app.background
home = tempfile.TemporaryDirectory()
os.environ['PAINTDROP_HOME'] = home.name
sys.path.insert(0, str(Path(sys.argv[-1]).resolve()))
sys.path.insert(0, str(Path(__file__).parent))
import paintdrop
from paintdrop import live, look25, match25, picture24, sheets25, wardrobe21, panel25
import shapes25

bpy.utils.register_class(wardrobe21.PAINTDROP_OT_wardrobe_change)
panel25.register()
work = Path(home.name)


def ask(action, confirmed=False, **design):
    return json.loads(live.call(dict(action=action, design=design, confirmed=confirmed)))


def fails(text, action, **design):
    try:
        ask(action, **design)
    except ValueError as e:
        assert text in str(e), (text, str(e))
        return
    raise AssertionError('%s should fail with %r'%(action, text))


# 1. The tones painted on the sheet come back, whichever way the model faces.
folder = work/'sheets'; folder.mkdir()
for turned in (False, True):
    objects, rig = shapes25.figure(turned)
    file = folder/'body.png'
    shapes25.sheet(file, objects, 180 if turned else 0)
    names = [o.name for o in objects]
    r = ask('read_sheet', parts=names, sheet=str(file), save=str(work/'look.json'))
    assert r['views'][0]['angle']==(180 if turned else 0) and min(v['overlap'] for v in r['views'])>.95, r['views']
    assert r['edge']['side']=='left' and shapes25.distance(r['edge']['outer'], shapes25.EDGE)<8, r['edge']
    for part, tones in shapes25.TONES.items():
        off = [shapes25.distance(a, b) for a, b in zip(tones, r['tones'][part][0].split())]
        assert max(off)<9 and np.mean(off)<5, (part, off, r['tones'][part], tones)
    saved = json.loads((work/'look.json').read_text('utf8'))
    assert set(saved['tones'])==set(shapes25.TONES) and set(saved['tones']['Vest'][0])=={'own', 'shade', 'main', 'light'} and saved['edge']['side']=='left', saved
print('PASS tones and edge light read from the sheet, front found by itself')

# 2. The look is a copy: afterwards everything is as before, also with materials shared or held.
before = [[s.material for s in o.material_slots] for o in objects]
objects[2].data.materials[0].use_fake_user = True
count, view = len(bpy.data.materials), bpy.context.scene.view_settings.view_transform
r = ask('sheet_look', parts=names, on=True)
assert r['state']=='on' and r['materials']==3 and all(o.material_slots[0].material.name.endswith('Sheet look') for o in objects), r
assert bpy.context.scene.view_settings.view_transform=='Standard'
assert ask('sheet_look', parts=names, on=True)['materials']==3 and len(bpy.data.materials)==count+3, 'a second time adds nothing'
fails('sheet look is still on', 'export_persona', parts=names)
assert ask('sheet_look', parts=names, on=False)['materials']==3
assert [[s.material for s in o.material_slots] for o in objects]==before and len(bpy.data.materials)==count
assert bpy.context.scene.view_settings.view_transform==view and look25.VIEW not in bpy.context.scene and not look25.is_on(objects)
assert [m.use_fake_user for m in (b[0] for b in before)]==[False, False, True]
print('PASS the look comes and goes, own materials untouched')

# 3. Sheets stand beside the model at its height, on its floor. Heads and other pictures are recognised.
full = shapes25.sheet(folder/'body.png', objects, 180)
sheets25.save(folder/'head.png', np.concatenate([full[60:360, 30+i*420:30+(i+1)*420] for i in range(3)], 1))
sheets25.save(folder/'mood.png', np.random.default_rng(3).random((300, 500, 3)).astype('f')*.2+np.linspace(0, .7, 500)[None, :, None].astype('f'))
r = ask('place_sheets', parts=names, sheets=str(folder), name='Figure', trace=True)
assert r['front']==180 and [s['kind'] for s in r['sheets']][0]=='body' and r['sheets'][-1]['kind']=='picture', r
low, high = picture24.corners(objects).min(0), picture24.corners(objects).max(0)
body = bpy.data.objects[r['sheets'][0]['object']]
assert abs(body.empty_display_size*760/1320-r['sheets'][0]['height'])<.02 or body.empty_display_size>r['sheets'][0]['height']
foot = body.matrix_world.translation.z+r['sheets'][0]['height']*(760-700)/760
assert abs(foot-low[2])<.02 and abs(r['sheets'][0]['height']*640/760-(high[2]-low[2]))<.03, (foot, low, r['sheets'][0])
assert body.matrix_world.translation.x>high[0], 'the model looks along +Y, so the sheet belongs at +X, left of it'
assert min(t['overlap'] for t in r['sheets'][0]['traced'])>.95
by_hand = body.copy(); bpy.context.scene.collection.objects.link(by_hand); bpy.data.objects.remove(body); del by_hand['kind']
by_hand.location = (9, 9, 9); bpy.context.view_layer.update()
r = ask('place_sheets', parts=names, sheets=str(folder), name='Figure', trace=True)
assert r['sheets'][0]['object']==by_hand.name and tuple(by_hand.location)==(9, 9, 9) and 'left where it is' in r['sheets'][0]['note'], r['sheets'][0]
body = by_hand
count = len(bpy.data.objects), len(bpy.data.images)
ask('place_sheets', parts=names, sheets=str(folder), name='Figure', trace=True)
assert (len(bpy.data.objects), len(bpy.data.images))==count, 'placing again moves the sheets, it adds none'
r = ask('read_sheet', parts=names, sheet=body.name)
assert r['state']=='read' and min(v['overlap'] for v in r['views'])>.95, 'a sheet in the scene can be named directly'
print('PASS sheets placed at the model\'s height, once')

# 4. Clear words instead of half results.
fails('does not know colour', 'read_sheet', colour=1)
fails('Name the sheet', 'read_sheet', parts=names)
fails('No picture or folder', 'place_sheets', parts=names, sheets='C:/nothing/here')
fails('Name a folder', 'guide', parts=names)
fails('holds no guide', 'check_picture', folder=str(work), picture=str(folder/'body.png'))
fails('.json', 'read_sheet', parts=names, sheet=str(folder/'body.png'), save=str(work/'look.txt'))
assert panel25.sheets_in_scene(objects)==[body]
panel25.unregister()
print('CONSISTENCY 0.2.5 OK')
