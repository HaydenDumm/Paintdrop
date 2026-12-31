"""Sheet look, comparison, guide pictures, picture check, panel and the socket in a small visible Blender. Arguments after --: picture folder, package parent."""
import base64
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback

import bpy
import numpy as np

out, stage = Path(sys.argv[-2]).resolve(), Path(sys.argv[-1]).resolve()
sys.path.insert(0, str(stage)); sys.path.insert(0, str(Path(__file__).parent))
import paintdrop
from paintdrop import bridge, live, look25, match25, picture24, quick, sheets25
import shapes25

log = []


def view():
    r, s = picture24.viewport()[1].spaces.active.region_3d, picture24.viewport()[1].spaces.active.shading
    return [tuple(map(tuple, r.view_matrix)), r.view_distance, r.view_perspective, s.type, s.color_type, s.light]


def ask(action, confirmed=False, **design):
    r = live.call(dict(action=action, design=design, confirmed=confirmed))
    if isinstance(r, str):
        return json.loads(r)
    assert r['type']=='image'
    ask.n = getattr(ask, 'n', 0)+1
    (out/('%d_%s.png'%(ask.n, action))).write_bytes(base64.b64decode(r['data']))
    return json.loads(r['note'].splitlines()[-1])


def test():
    bpy.context.preferences.addons.new().module = 'paintdrop'
    paintdrop.register()
    objects, rig = shapes25.figure()
    parts, sheet = [o.name for o in objects], out/'sheets'/'body.png'
    sheet.parent.mkdir(exist_ok=True)
    shapes25.sheet(sheet, objects)
    before, count = view(), len(bpy.data.materials)
    # The look brings the model to the tones of the sheet, one round of tuning brings it closer.
    plain = ask('compare_sheet', parts=parts, sheet=str(sheet))
    ask('sheet_look', parts=parts, sheet=str(sheet))
    first = ask('compare_sheet', parts=parts, sheet=str(sheet), tune=True, picture=False)
    then = ask('compare_sheet', parts=parts, sheet=str(sheet))
    # The badge is nearly flat, no light gives it the painted shadow side. The round parts have a soft shadow, the sheet a hard band.
    far = lambda r: [float(np.mean([m['off'][i] for m in r['materials'] if m['material'].split(' |')[0]!='Badge'])) for i in range(3)]
    off = [[round(v, 1) for v in far(r)] for r in (plain, first, then)]
    assert off[2][1]<10 and off[2][2]<5 and sum(off[2])<sum(off[1]) and sum(off[2])<sum(off[0])*.5, (off, then['materials'])
    assert then['edge']['shown'] and then['edge']['shown']['side']=='left', then['edge']
    assert look25.is_on(objects) and view()==before, 'the view changed'
    log.append('PASS look and comparison: off the sheet %s, with the look %s, tuned %s'%tuple(off))
    # A picture from a game is compared the same way. Here the sheet itself stands in for it.
    game = ask('compare_sheet', parts=parts, sheet=str(sheet), shown=str(sheet), picture=False)
    assert max(max(r['off']) for r in game['materials'])<1, game['materials']
    bpy.ops.ed.undo_push(message='test')
    ask('sheet_look', parts=parts, on=False)
    assert len(bpy.data.materials)==count
    bpy.ops.ed.undo()
    objects = [bpy.data.objects[n] for n in parts]
    assert look25.is_on(objects) and objects[0].material_slots[0].material.name.endswith('Sheet look'), 'one undo brings the look back'
    log.append('PASS a game picture compares too, one undo per change')
    # Guide pictures lie on each other, and the check finds what a new picture changed.
    folder = out/'guide'
    r = ask('guide', parts=parts, folder=str(folder), change='the vest becomes green', height=600)
    assert r['parts']==3 and all((folder/f).is_file() for f in r['files']) and view()==before
    words = (folder/'prompt.txt').read_text('utf8')
    assert 'Change only this: the vest becomes green.' in words and 'Vest #' in words
    model, ids = picture24.load(str(folder/'1 model.png')), np.load(folder/'parts.npy')
    guide = json.loads((folder/'guide.json').read_text('utf8'))['parts']
    paper = model[3, 3]
    lies = (np.abs(model-paper).max(2)>.04)==(ids>=0)
    assert lies.mean()>.985, ('model and parts do not lie on each other', lies.mean())
    same = ask('check_picture', folder=str(folder), picture=str(folder/'1 model.png'))
    assert same['ok'] and not same['wrong'], same
    new = model.copy()
    new[ids==guide['Vest']['id']] *= [.5, 1.6, .5]
    new[ids==guide['Badge']['id']] = new[ids==guide['Vest']['id']].mean(0)
    new = np.clip(new+np.random.default_rng(2).normal(0, .01, new.shape), 0, 1).astype('f')
    sheets25.save(out/'answer.png', new)
    r = ask('check_picture', folder=str(folder), picture=str(out/'answer.png'), may_change=['Vest'], restore=str(out/'mended.png'))
    assert [w['part'] for w in r['wrong']]==['Badge'] and not r['ok'], r
    mended = picture24.load(str(out/'mended.png'))
    away = ~sheets25.grown(ids==guide['Vest']['id'], 10)
    assert np.abs(mended-model)[away].max()<.003, 'outside the vest the picture has to be the old one'
    inside = match25.shrunk(ids==guide['Vest']['id'], 12)
    assert np.abs(mended-new)[inside].max()<.003, 'the vest has to be the new one'
    log.append('PASS guide pictures, a lost badge found, everything else put back')
    # Panel
    wm = bpy.context.window_manager
    bpy.ops.object.select_all(action='DESELECT')
    wm.pt25_folder, wm.pt25_trace = str(sheet.parent), True
    ask('sheet_look', parts=parts, on=False)
    for o in objects:
        o.select_set(True)
    for op, word in (('place', '1 sheets placed'), ('look', 'Sheet look on'), ('compare', 'Off the sheet'), ('look', 'Sheet look off')):
        assert bpy.ops.paintdrop.sheets(operation=op)=={'FINISHED'} and word in wm.pt25_report, (op, wm.pt25_report)
    log.append('PASS panel')


def client():
    lines = [dict(id=1, method='initialize', params=dict(clientInfo=dict(name='codex'))), dict(id=2, method='tools/list'),
             dict(id=3, method='tools/call', params=dict(name='paintdrop', arguments=dict(action='compare_sheet', design=dict(parts=['Body', 'Vest', 'Badge'], sheet=str(out/'sheets'/'body.png'))))),
             dict(id=4, method='tools/call', params=dict(name='paintdrop', arguments=dict(action='sheet_look', design=dict(parts=['Body', 'Vest', 'Badge'], on=True)))),
             dict(id=5, method='tools/call', params=dict(name='paintdrop', arguments=dict(action='guide', design=dict(wrong=1))))]
    server = Path(__file__).resolve().parents[1]/'bridge'/'paintdrop_mcp.py'
    python = Path(sys.prefix)/'bin'/'python.exe'
    p = subprocess.run([str(python if python.is_file() else sys.executable), str(server)], input='\n'.join(json.dumps(dict(l, jsonrpc='2.0')) for l in lines).encode(),
                       capture_output=True, timeout=60, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    answers.update({m['id']: m for m in map(json.loads, p.stdout.decode('utf8').splitlines())})
    answers['done'] = p.stderr.decode('utf8', 'replace')


def transport():
    r = {k: v.get('result') for k, v in answers.items() if k!='done'}
    assert r[1]['serverInfo']['version']==quick.VERSION, r[1]
    tool = next(t for t in r[2]['tools'] if t['name']=='paintdrop')
    assert {'place_sheets', 'read_sheet', 'sheet_look', 'compare_sheet', 'guide', 'check_picture'}<=set(tool['inputSchema']['properties']['action']['enum'])
    assert [c['type'] for c in r[3]['content']]==['image', 'text'], r[3]['content'][-1]
    assert json.loads(r[4]['content'][0]['text'])['state']=='on', r[4]
    assert r[5]['isError'] and 'does not know wrong' in r[5]['content'][0]['text'], r[5]
    log.append('PASS pictures, reports and errors through the MCP server')
    log.append('CONSISTENCY WINDOW OK')


answers, start = {}, time.monotonic()


def go():
    global start
    try:
        if not answers:
            test()
            bridge.start()
            answers['wait'] = {}
            start = time.monotonic()
            threading.Thread(target=client, daemon=True).start()
            return .2
        if 'done' not in answers and time.monotonic()-start<60:
            return .2
        assert 'done' in answers, 'no answer from the MCP server'
        answers.pop('wait')
        transport()
    except BaseException:
        log.append(traceback.format_exc())
    (out/'result.txt').write_text('\n'.join(log), 'utf8')
    bpy.ops.wm.quit_blender()


bpy.app.timers.register(go, first_interval=1.5)
