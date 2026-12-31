"""Check, bring back, rebuild, armor and slim inside a disposable Blender. Pass the unpacked package's parent after --."""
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
from paintdrop import live, tools, keep24, wardrobe21, panel24
import shapes24

bpy.utils.register_class(wardrobe21.PAINTDROP_OT_wardrobe_change)
panel24.register()


def ask(action, confirmed=False, **design):
    return json.loads(live.call(dict(action=action, design=design, confirmed=confirmed)))


def fails(text, action, confirmed=False, **design):
    try:
        ask(action, confirmed, **design)
    except ValueError as e:
        assert text in str(e), (text, str(e))
        return
    raise AssertionError('%s should fail with %r'%(action, text))


def points(o):
    a = np.empty(len(o.data.vertices)*3, 'f')
    o.data.vertices.foreach_get('co', a)
    return a.reshape(-1, 3)


body, vest, rig = shapes24.figure()
layer = bpy.context.view_layer

# ---- check ----
r = ask('check')
assert r['ok'] and r['parts']==2 and not r['poking'] and not r['turned'], r
good = points(vest).copy()
v = points(vest).copy()
near = np.linalg.norm(v-np.array([0, -.15, 1.25]), axis=1)<.07
v[near] *= [.8, .8, 1]
vest.data.vertices.foreach_set('co', v.ravel()); vest.data.update()
r = ask('check')
hit = [p for p in r['poking'] if p['part']=='Body' and p['through']=='Vest']
assert not r['ok'] and hit, r
assert abs(hit[0]['at'][2]-1.25)<.09 and hit[0]['at'][1]<0, hit
vest.data.vertices.foreach_set('co', good.ravel()); vest.data.update()
vest.data.flip_normals()
r = ask('check')
assert [t['part'] for t in r['turned']]==['Vest'], r
vest.data.flip_normals()
twin = bpy.data.objects.new('Twin', vest.data); bpy.context.scene.collection.objects.link(twin); twin.location.x = 1
r = ask('check')
assert r['shared_mesh'] and 'Twin' in str(r['shared_mesh']), r
bpy.data.objects.remove(twin)
assert ask('check', parts=['Vest'])['parts']==1
r = ask('check', poses=[{'spine': ['X', 25]}], detail=1)
assert 'custom' in r['posed'] and all(b.matrix_basis.is_identity for b in rig.pose.bones), r
fails('does not know', 'check', part=['Vest'])
print('PASS check finds the planted faults and nothing else, poses go back')

# ---- run_python ----
vest.hide_set(True)
out = tools.run('run_python', dict(summary='x', code="bpy.data.objects['Vest'].hide_set(False); bpy.data.objects['Body'].hide_set(True); bpy.data.objects['Rig'].pose.bones['spine'].location.x=1; 1/0"))
assert out.startswith('Error') and vest.hide_get() and not body.hide_get() and rig.pose.bones['spine'].location.x==0, out
out = tools.run('run_python', dict(summary='x', code="bpy.data.objects['Vest'].hide_set(False)"))
assert out.startswith('Ran') and not vest.hide_get()
out = tools.run('run_python', dict(summary='x', code="for i in range(3000): print('row', i)"))
rows = [l for l in out.splitlines() if l.startswith('row')]
assert len(out)<4400 and rows[0]=='row 0' and rows[-1]=='row 2999' and all(l.split()[1].isdigit() for l in rows) and 'Full output' in out
print('PASS run_python puts the scene back after an error and cuts long output between lines')

# ---- bring back ----
folder = Path(home.name)
file, saved = folder/'figure.blend', folder/'earlier.blend'
bpy.ops.wm.save_as_mainfile(filepath=str(saved), copy=True)
colour = vest.data.materials[0]
vest.data.vertices.foreach_set('co', (good*[1.3, 1.3, 1]).ravel()); vest.data.update()
vest.vertex_groups.remove(vest.vertex_groups['hips'])
body.data.vertices[0].co.x += .5
kept = points(body).copy()
count = len(bpy.data.libraries), len(bpy.data.objects), len(bpy.data.materials)
r = ask('bring_back', parts=['Vest'], file=str(saved))
assert r['state']=='confirmation' and r['parts'][0]['moved']>.03 and not np.allclose(points(vest), good), r
r = ask('bring_back', True, parts=['Vest'], file=str(saved))
assert r['state']=='applied' and np.allclose(points(vest), good, atol=1e-6), r
assert np.array_equal(points(body), kept), 'another part moved'
assert [g.name for g in vest.vertex_groups]==['hips', 'spine'] and vest.data.materials[0]==colour
z = next(i for i, p in enumerate(good) if abs(p[2]-1.0)<1e-4)
assert abs(sum(g.weight for g in vest.data.vertices[z].groups)-1)<1e-4
assert count==(len(bpy.data.libraries), len(bpy.data.objects), len(bpy.data.materials)), 'something of the other file stayed'
assert ask('bring_back', parts=['Vest'], file=str(saved))['parts'][0]['moved']<1e-5
fails('Name the parts', 'bring_back', parts=[])
print('PASS one part comes back with its weights, the rest and the materials stay')

# ---- recipe and rebuild ----
work = folder/'scripts'; work.mkdir()
(work/'pd24a.py').write_text("import bpy\nimport pd24b\ndef build():\n    bpy.data.objects['Vest'].scale.x = pd24b.SIZE\n    print('vest', pd24b.SIZE)\n", 'utf8')
(work/'pd24b.py').write_text('SIZE = 1.5\n', 'utf8')
steps = [dict(name='vest', run='pd24a.build()', then=['last']), dict(name='other', run="bpy.data.objects['Body'].scale.y = 2"), dict(name='last', run="bpy.data.objects['Rig'].scale.z = 1.25")]
fails('Name the folder', 'rebuild', character='Figure')
assert ask('recipe', character='Figure', folder=str(work), steps=steps, parts=['Vest'])['state']=='confirmation' and not (work/'paintdrop_recipe.json').exists()
assert ask('recipe', True, character='Figure', folder=str(work), steps=steps, parts=['Vest'])['state']=='saved'
assert [s['name'] for s in ask('recipe', character='Figure')['steps']]==['vest', 'other', 'last']
r = ask('rebuild', character='Figure', steps=['vest'], check=True, detail=True)
assert r['state']=='applied' and list(r['steps'])==['vest', 'last'] and 'vest 1.5' in r['printed'] and 'ok' in r['check'], r
assert vest.scale.x==1.5 and body.scale.y==1 and rig.scale.z==1.25
(work/'pd24b.py').write_text('SIZE = 1.75\n', 'utf8')
ask('rebuild', character='Figure', steps=['vest'])
assert vest.scale.x==1.75 and 'pd24a' not in sys.modules and str(work) not in sys.path, 'an old module was used'
(work/'pd24b.py').write_text('SIZE = = 2\n', 'utf8')
r = ask('rebuild', character='Figure')
assert r['state']=='failed' and not r['changed'] and 'pd24b.py line 1' in r['error'] and body.scale.y==1, r
(work/'pd24b.py').write_text('SIZE = 2\n', 'utf8')
(work/'pd24a.py').write_text("import bpy\ndef build():\n    bpy.data.objects['Body'].hide_set(True)\n    raise RuntimeError('broken')\n", 'utf8')
r = ask('rebuild', character='Figure')
assert r['state']=='failed' and r['step']=='vest' and 'pd24a.py line 4' in r['where'] and not body.hide_get(), r
fails('Unknown steps', 'rebuild', character='Figure', steps=['nothing'])
fails('unknown steps', 'recipe', character='Figure', steps=[dict(name='a', run='1', then=['b'])])
vest.scale.x = rig.scale.z = 1
layer.update()
print('PASS rebuild takes fresh files, runs what depends on a step and names the broken line')

# ---- armor ----
body.data.vertices[0].co.x -= .5
design = dict(name='Guard', around=['Body', 'Vest'], front=[0, -1, 0], pieces=[
    dict(kind='plate', bottom=[.1, .3], top=[.95, .8], half=70, gap_mm=6, ridge_mm=9, rim=dict(width_mm=6, height_mm=3)),
    dict(kind='band', bottom=0, top=.12, gap_mm=9)])
design.update({'from': [0, 0, 1.0], 'to': [0, 0, 1.45]})
r = ask('armor', **design)
assert r['state']=='confirmation' and 'Guard' not in bpy.data.objects
r = ask('armor', True, **design)
g = bpy.data.objects['Guard']
assert r['state']=='applied' and r['parts'][0]['bone']=='spine' and g.parent==rig and len(g.data.materials)==3, r
r = ask('check')
assert r['ok'], r                                       # nothing through the plate, every face looks outward
faces = np.array([p.material_index for p in g.data.polygons])
assert set(faces)=={0, 1, 2}
normals = np.array([p.normal for p in g.data.polygons]); centers = np.array([p.center for p in g.data.polygons])
radial = centers*[1, 1, 0]
turned = (normals*radial).sum(1)
assert (turned[faces==2]<0).all(), 'the lining has to look at the body'
fails('exists', 'armor', True, **design)
assert ask('armor', True, replace=True, **design)['state']=='applied' and len([o for o in bpy.data.objects if o.name.startswith('Guard')])==1
r = ask('armor', name='Second', around=['Body'], bone='spine')
assert r['parts'][0]['length_mm']==900, r
fails('No bone', 'armor', name='Second', around=['Body'], bone='nothing')
fails('top must lie above', 'armor', **{**design, 'pieces': [dict(bottom=.8, top=.2)]})
fails('does not run through', 'armor', **{**design, 'from': [3, 0, 1], 'to': [3, 0, 1.4]})
r = ask('armor', True, name='Half', around=['Body'], bone='spine', pieces=[dict(half=[80, 20], bottom=.3, top=.6)])
x = points(bpy.data.objects['Half'])[:, 0]
assert x.max()>-3*x.min()>0, (x.min(), x.max())
bpy.data.objects.remove(bpy.data.objects['Half'])
print('PASS armor clears body and vest, faces outward and follows one bone')

# ---- slim ----
rest = points(body).copy()
levels = [[.9, 1], [1.2, .9], [1.5, 1]]
r = ask('slim', body='Body', waist=levels)
assert r['state']=='confirmation' and 10<r['moves_mm']<30 and not body.modifiers.get('Under-armor fit'), r
r = ask('slim', True, body='Body', waist=levels, depth=1)
assert r['state']=='applied' and body.modifiers[0].name=='Under-armor fit' and np.array_equal(rest, points(body))
layer.update()
e = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
now = np.array([v.co for v in e.data.vertices])
moved = np.linalg.norm(now-rest, axis=1)
band = np.abs(rest[:, 2]-1.2)<.02
ratio = np.linalg.norm(now[band, :2], axis=1)/np.linalg.norm(rest[band, :2], axis=1)
assert np.abs(ratio-.9).max()<.02, (ratio.min(), ratio.max())
assert moved[(rest[:, 2]<.86)|(rest[:, 2]>1.54)].max()<2e-3, moved[(rest[:, 2]<.86)|(rest[:, 2]>1.54)].max()
assert ask('slim', True, body='Body', off=True)['slim'] is False
layer.update()
e = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
assert np.allclose(np.array([v.co for v in e.data.vertices]), rest, atol=1e-5) and not bpy.data.lattices
fails('start and end with factor 1', 'slim', body='Body', waist=[[1, .9], [1.2, 1]])
print('PASS slim moves only its zone and comes off without a trace')

# ---- panel ----
bpy.ops.object.select_all(action='DESELECT')
assert bpy.ops.paintdrop.workshop(operation='check')=={'FINISHED'} and bpy.context.window_manager.pt24_report.startswith('Clean')
panel24.unregister()
print('WORKSHOP 0.2.4 OK')
