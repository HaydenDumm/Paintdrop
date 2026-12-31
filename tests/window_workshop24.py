"""Pictures, sheet comparison, undo and the socket in a small visible Blender. Arguments after --: picture folder, package parent."""
import base64
import json
import os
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
from paintdrop import bridge, live, tools, picture24, quick
import shapes24

log = []


def view():
    r = picture24.viewport()[1].spaces.active.region_3d
    s = picture24.viewport()[1].spaces.active.shading
    return [tuple(map(tuple, r.view_matrix)), r.view_distance, r.view_perspective, s.type, s.color_type, s.light]


def ask(action, confirmed=False, **design):
    r = live.call(dict(action=action, design=design, confirmed=confirmed))
    return r if isinstance(r, dict) else json.loads(r)


def keep(name, r):
    assert r['type']=='image'
    (out/(name+'.png')).write_bytes(base64.b64decode(r['data']))
    return json.loads(r['note'].splitlines()[-1])


def test():
    # An add-on entry in the test's own preferences, which are never saved.
    bpy.context.preferences.addons.new().module = 'paintdrop'
    paintdrop.register()
    body, vest, rig = shapes24.figure()
    vest.data.materials[0].diffuse_color = (.7, .1, .15, 1)
    before, images = view(), len(bpy.data.images)
    hidden = {o.name: o.hide_get() for o in bpy.data.objects}
    note = keep('views', ask('picture', angles=['front', 'three', 'left', 'back']))
    assert note['angles']==[0, 40, 90, 180] or len(note['angles'])==4, note
    keep('part', ask('picture', parts=['Vest'], angles=[0], pose={'spine': ['X', 20]}))
    keep('close', ask('picture', center=[0, -.1, 1.25], size=.3, angles=[20], elevation=15))
    assert view()==before and len(bpy.data.images)==images, 'the view changed'
    assert hidden=={o.name: o.hide_get() for o in bpy.data.objects} and all(b.matrix_basis.is_identity for b in rig.pose.bones)
    log.append('PASS pictures from any side, view, images, hidden parts and poses untouched')
    # A sheet made from the model itself matches. After a change of 20 % the numbers say where.
    r = ask('picture', angles=[0, 90, 180], shading='mask', elevation=0, save=str(out/'sheet.png'), file_only=True)
    assert r['state']=='saved'
    same = keep('compare_same', ask('compare', sheet=str(out/'sheet.png')))
    assert len(same['views'])==3 and min(v['overlap'] for v in same['views'])>.95, same
    v = shapes24.np.array([p.co for p in vest.data.vertices])
    vest.data.vertices.foreach_set('co', (v*[1.35, 1.35, 1]).ravel()); vest.data.update()
    other = keep('compare_changed', ask('compare', sheet=str(out/'sheet.png')))
    wide = other['views'][0]['widths'][0]
    assert wide['model']>wide['sheet']+40 and wide['z'][0]>.9 and wide['z'][1]<1.6, other
    log.append('PASS compare: same %s, changed %s'%([v['overlap'] for v in same['views']], [v['overlap'] for v in other['views']]))
    vest.data.vertices.foreach_set('co', v.ravel()); vest.data.update()
    v2 = v.copy(); near = np.linalg.norm(v-np.array([0, -.15, 1.25]), axis=1)<.07; v2[near] *= [.8, .8, 1]
    vest.data.vertices.foreach_set('co', v2.ravel()); vest.data.update()
    note = keep('check', ask('check', show=True))
    assert not note['ok'] and note['poking']
    vest.data.vertices.foreach_set('co', v.ravel()); vest.data.update()
    # A script that prints and shows.
    r = tools.run('run_python', dict(summary='Look', code="print('hello')\nshow('Vest', angles=[0, 90])"))
    assert r['type']=='image' and 'hello' in r['note'], r
    r = bridge._run('run_python', dict(summary='Look', code="print('hello')\nshow('Vest')"))
    assert r['type']=='image'
    log.append('PASS check and run_python return their picture in the same answer')
    # One undo step each, and a broken rebuild puts everything back.
    bpy.ops.ed.undo_push(message='test')
    count = len(bpy.data.objects)
    design = {'name': 'Guard', 'around': ['Body'], 'from': [0, 0, 1.0], 'to': [0, 0, 1.45], 'pieces': [dict(half=60, ridge_mm=10, lames=3, rim={})]}
    assert ask('armor', True, **design)['state']=='applied'
    keep('armor', ask('picture', angles=[0, 40, 90]))
    bpy.ops.ed.undo()
    assert len(bpy.data.objects)==count and 'Guard' not in bpy.data.objects, 'one undo has to remove the armor'
    work = out/'scripts'; work.mkdir(exist_ok=True)
    (work/'pd24c.py').write_text("import bpy\ndef build():\n    bpy.data.objects['Vest'].location.x = 3\ndef broken():\n    raise RuntimeError('x')\n", 'utf8')
    ask('recipe', True, character='Figure', folder=str(work), steps=[dict(name='a', run='pd24c.build()'), dict(name='b', run='pd24c.broken()')], parts=['Vest'])
    r = ask('rebuild', character='Figure')
    assert r['state']=='failed' and r['step']=='b' and not r['changed'], r
    assert bpy.data.objects['Vest'].location.x==0, 'the first step stayed'
    r = ask('rebuild', character='Figure', steps=['a'], picture=dict(angles=[0]), check=True)
    note = keep('rebuild', r)
    assert note['state']=='applied' and 'check' in note and bpy.data.objects['Vest'].location.x==3, note
    bpy.ops.ed.undo()
    assert bpy.data.objects['Vest'].location.x==0
    log.append('PASS one undo per change, a broken rebuild leaves nothing')


def client():
    """The real MCP server as a process of its own, asked the way Claude Code or Codex would."""
    lines = [dict(id=1, method='initialize', params=dict(clientInfo=dict(name='codex'))), dict(id=2, method='tools/list'),
             dict(id=3, method='tools/call', params=dict(name='paintdrop', arguments=dict(action='picture', design=dict(angles=['front', 'back'])))),
             dict(id=4, method='tools/call', params=dict(name='paintdrop', arguments=dict(action='check'))),
             dict(id=5, method='tools/call', params=dict(name='run_python', arguments=dict(summary='Look', code="print('über')\nshow('Vest', angles=[0])"))),
             dict(id=6, method='tools/call', params=dict(name='paintdrop', arguments=dict(action='check', design=dict(wrong=1))))]
    server = Path(__file__).resolve().parents[1]/'bridge'/'paintdrop_mcp.py'
    python = Path(sys.prefix)/'bin'/'python.exe'
    p = subprocess.run([str(python if python.is_file() else sys.executable), str(server)], input='\n'.join(json.dumps(dict(l, jsonrpc='2.0')) for l in lines).encode(),
                       capture_output=True, timeout=60, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    answers.update({m['id']: m for m in map(json.loads, p.stdout.decode('utf8').splitlines())})
    answers['done'] = p.stderr.decode('utf8', 'replace')


def transport():
    r = {k: v.get('result') for k, v in answers.items() if k!='done'}
    assert r[1]['serverInfo']['version']==quick.VERSION, r[1]
    tool = next((t for t in r[2]['tools'] if t['name']=='paintdrop'), None)
    assert tool, [t['name'] for t in r[2]['tools']]
    assert {'picture', 'compare', 'check', 'bring_back', 'recipe', 'rebuild', 'armor', 'slim'}<=set(tool['inputSchema']['properties']['action']['enum'])
    assert [c['type'] for c in r[3]['content']]==['image', 'text'] and base64.b64decode(r[3]['content'][0]['data'])[:4]==b'\x89PNG', r[3]['content'][-1]
    assert json.loads(r[4]['content'][0]['text'])['ok'] and not r[4]['isError'], r[4]
    assert r[5]['content'][0]['type']=='image' and 'über' in r[5]['content'][1]['text'], r[5]['content'][-1]
    assert r[6]['isError'] and 'does not know wrong' in r[6]['content'][0]['text'], r[6]
    log.append('PASS pictures, reports and errors through the MCP server')
    log.append('WORKSHOP WINDOW OK')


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
    try:
        paintdrop.unregister()
    except Exception:
        (out/'result.txt').write_text('\n'.join(log+['unregister: '+traceback.format_exc()]), 'utf8')
    bpy.ops.wm.quit_blender()


bpy.app.timers.register(go, first_interval=1., persistent=True)
