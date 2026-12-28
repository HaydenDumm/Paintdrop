#!/usr/bin/env python3
"""Installs the packed Blender add-on into a settings folder of its own and works with it: new character, dots there and back, a new part, a build, a cancelled one.

    python tests/test_addon.py [folder to work in]        with any Python 3, also the one inside Blender; about a minute"""
import json, os, subprocess, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.dont_write_bytecode = True

def outside(where=None):
    """Pack, then start Blender with an empty settings folder. The person's own Blender is never touched."""
    import build_addon as b, dotsculpt as ds
    with tempfile.TemporaryDirectory(dir=where, ignore_cleanup_errors=True) as t:
        path = b.build(t); os.makedirs(os.path.join(t, 'user')); r = b.validate(path)
        return r or subprocess.run([ds.blender(), '-b', '--factory-startup', '--python-exit-code', '1', '--python', os.path.abspath(__file__), '--', path, t], env=dict(os.environ, BLENDER_USER_RESOURCES=os.path.join(t, 'user'), PYTHONDONTWRITEBYTECODE='1')).returncode

DOTS = '''{"height": 1.70, "head": [0, 175], "inventory": [],
 "pictures": {"front": "front.png", "side": "side.png"},
 "a key of somebody else": {"keep": [1.50, 2e1, null]},
 "parts": [
  {"name": "head", "group": "body", "kind": "rings", "color": "#e8b898", "rings": [[12,-20,20,-24,24],[70, -46.50, 46.5, null, 50], [130,-34,34,-40,30,2.4], [165,-10,10,-16,12]], "points": [[0,95,-58],[12.125,96,-54]], "points_mirror": true},
  {"name": "torso", "group": "body", "kind": "rings", "color": "#3060a0", "rings": [[150,-18,18,-15,17],[190,-80,80,null,null],[330,-62,62,-36,36],[500,-72,72,-42,46]], "note": "mine"},
  {"name": "arm", "group": "body", "kind": "tube", "mirror": true, "color": "#3060a0", "dots": [[78,205,20,0],[96,330,16,4,15],[104,470,11]], "twist": [0,5,10]},
  {"name": "leg", "group": "body", "kind": "tube", "mirror": true, "color": "#303040", "dots": [[36,480,36,2,38],[38,700,26,4,28],[38,960,16,6,18]]},
  {"name": "belly", "group": "body", "kind": "ball", "at": [0,400,-20], "size": [40,50,20], "lean": 10, "pitch": -5, "color": "#3060a0"},
  {"name": "hand", "group": "hands", "kind": "hand", "mirror": true, "wrist": [104,470,4], "tip": [108,560,0], "thumb": [100,522,-28], "width": 36, "color": "#e8b898"},
  {"name": "shoe", "group": "shoes", "kind": "tube", "view": "side", "mirror": true, "color": "#702020", "dots": [[30,975,18,38,16],[-60,985,12,40,16]]},
  {"name": "belt", "group": "belt", "kind": "layer", "on": ["torso"], "rows": [440,462], "thick": 5, "tilt": 0.1, "color": "#c09030"},
  {"name": "badge", "group": "badge", "kind": "plate", "on": "torso", "dots": [[20,250],[20,250],[44,250],[44,250],[32,282]], "thick": 3, "color": "#d0c020"}
 ]}
'''
def draw(folder):
    """Two plain pictures of a simple figure, two pixels for a unit."""
    import bpy, numpy as np
    def picture(name, shapes, w=840):
        y, x = np.mgrid[0:2080, 0:w] / 2.; x -= w / 4; y -= 20; a = np.ones((2080, w, 4), np.float32)
        for col, cx, cy, rx, ry, e in shapes: a[np.abs((x - cx) / rx) ** e + np.abs((y - cy) / ry) ** e < 1, :3] = col
        im = bpy.data.images.new(name, w, 2080, alpha=True); im.pixels.foreach_set(a[::-1].ravel()); im.filepath_raw = os.path.join(folder, name); im.file_format = 'PNG'; im.save(); bpy.data.images.remove(im)
    skin, blue, dark, red, gold = (.91, .72, .6), (.19, .38, .63), (.19, .19, .25), (.44, .13, .13), (.75, .56, .19); both = lambda col, cx, *r: [(col, s * cx, *r) for s in (1, -1)]
    face = both((.97, .96, .95), 17.4, 96, 8, 4.2, 2) + both((.1, .3, .35), 17.4, 96, 4, 4, 2) + both((.2, .5, .5), 17.4, 97, 3.2, 2.8, 2) + both((.35, .22, .15), 17.8, 83.5, 9.5, 1.3, 2) + [((.75, .35, .35), 0, 136, 8.7, 3, 2)]
    picture('a.png', both(skin, 106, 512, 13, 48, 2) + both(blue, 93, 335, 18, 140, 4) + both(dark, 38, 720, 28, 250, 5) + both(red, 40, 980, 18, 20, 3) + [(skin, 0, 160, 18, 40, 4), (blue, 0, 340, 74, 165, 5), (gold, 0, 451, 72, 11, 9), (skin, 0, 85, 46, 85, 2.3)] + face); picture('b.png', [(dark, 4, 720, 30, 250, 5), (red, -14, 980, 48, 20, 3), (skin, 0, 160, 16, 40, 4), (blue, 2, 340, 42, 165, 5), (gold, 2, 451, 46, 11, 9), (skin, 0, 85, 52, 85, 2.3)])

    picture('mask.png',[((1,0,0),0,390,38,42,2)])

def inside(zip_path, t):
    import bpy, importlib, numpy as np
    n = [0]
    def ok(what, fine, more=''):
        n[0] += 1; print(f'  ok   {what}' if fine else f'  FAIL {what} {more}', flush=True)
        if not fine: sys.exit(f'failed: {what} {more}')
    t0 = time.time(); bpy.ops.extensions.package_install_files(filepath=zip_path, repo='user_default', enable_on_install=True); name = 'bl_ext.user_default.dotsculpt'; ok('installed from the zip and switched on', name in bpy.context.preferences.addons)
    ui = importlib.import_module(name + '.ui'); scene = importlib.import_module(name + '.scene'); sh = importlib.import_module(name + '.shapes'); q = bpy.context.scene.dotsculpt; home = os.path.join(t, 'figure'); path = os.path.join(home, 'dots.json'); ops = bpy.ops.dotsculpt; ok('the engine came along', os.path.isfile(os.path.join(ui.job.ds.ENGINE, 'dots.py')))
    def wait(seconds=100):
        while ui.follow() is not None:
            time.sleep(.2)
            if time.time() - t0 > seconds: ui.JOB.cancel(); sys.exit('too slow')
        return q.notes
    # a character out of pictures
    draw(t); q.folder, q.height, q.front, q.side = home, 1.7, os.path.join(t, 'a.png'), os.path.join(t, 'b.png'); mine = os.path.join(home, 'front.png'); os.makedirs(home); open(mine, 'w').write('mine')
    try: ops.new(); stopped = ''
    except RuntimeError as e: stopped = str(e)
    ok('a picture that is in the folder already is not overwritten', 'another front.png' in stopped and os.path.getsize(mine) == 4 and not os.path.exists(path), stopped); os.remove(mine)
    ops.new(); first = wait(); ok('new character: pictures on the canvas', '2 pictures' in first, first); D = json.load(open(path)); ok('dots.json made', D['height'] == 1.7 and D['pictures'] == {'front': 'front.png', 'side': 'side.png'} and D['parts'] == [])
    e = next(o for o in bpy.data.objects if o.empty_display_type == 'IMAGE' and o.name.endswith('front')); w, h = e.data.size; a = np.empty(w * h * 4, np.float32); e.data.pixels.foreach_get(a); a = a.reshape(h, w, 4)[..., :3]; belt = np.abs(a - (.75, .56, .19)).max(2) < .06; j, i = np.nonzero(belt); s = e.empty_display_size / max(w, h); z = e.location.z + (j.mean() + .5 - h / 2) * s; x = e.location.x + (i.mean() + .5 - w / 2) * s
    ok('a pixel lies where its number says', abs(1000 - z / .0017 - 451) < 1.5 and abs(x / .0017) < 1.5, (1000 - z / .0017, x / .0017))
    original = open(path,'rb').read()
    hints = os.path.join(home,'recognition.json')
    with open(hints,'w') as f:
        json.dump(dict(masks={'front':'../mask.png'},palette={'ff0000':'crest'},
                       protect=['crest'],regions=[dict(name='sigil',front=[0,279,24,30])]),f)
    q.style_file = os.path.join(home,'look.md')
    with open(q.style_file,'w') as f:
        f.write('Broad directional strokes.')
    ops.run(what='brief')
    wait()
    brief = os.path.join(ui.runner().work,'assistant-template.json')
    with open(brief) as f:
        answer = json.load(f)
    ok('brief opens an external art guide',bool(answer['style_sha256']) and 'DotSculpt AI brief' in bpy.data.texts)
    answer['profile'] = {'painterly':{'width_mm':34,'strength':.65}}
    with open(os.path.join(home,'guide.json'),'w') as f:
        json.dump(answer,f)
    ops.run(what='guide')
    wait()
    ok('assistant works on a separate file',os.path.isfile(os.path.join(home,'assistant.json')) and
       open(path,'rb').read()==original)
    ops.run(what='reconstruct')
    note = wait()
    loaded = list(scene.coll('base', '', make=False).objects)
    ok('reconstruction exports regions before any dots exist',
       'regions' in note and loaded and 'part_id' in loaded[0].data.attributes and
       len(loaded[0].vertex_groups)>2 and open(path,'rb').read()==original, note)
    ok('registered mask and vision regions survive loading the blend',
       all(name in loaded[0].vertex_groups for name in ('crest','sigil')),note)
    data=np.load(os.path.join(ui.runner().work,'reconstruction.npz'))
    protected = data['names'][data['part_id']]=='crest'
    ok('locked mask points stay put during fairing',protected.any() and
       np.array_equal(data['X'][protected],data['before'][protected]))
    with open(os.path.join(ui.runner().work,'recognition.json')) as f:
        check = json.load(f)
    ok('style and manual annotations reach the reconstruction',
       check['direction']['source']=='assistant-live' and check['painterly']['settings']['width_mm']==34)
    os.remove(os.path.join(home,'assistant.json'))
    q.style_file = ''
    os.remove(hints)
    ops.run(what='trace')
    note = wait()
    generated = json.load(open(path))['parts']
    ok('trace fills a new project with editable parts', generated and len(scene.ours('shape')) == len(generated), note)
    # dots there and back
    with open(path, 'w', encoding='utf-8', newline='') as f: f.write(DOTS)
    os.makedirs(os.path.join(home, 'parts')); region = '{"replaces": ["shoes"], "relief": 0.5,\n "parts": [{"name": "boot", "group": "shoes", "kind": "tube", "view": "side", "mirror": true, "dots": [[30, 975, 18, 38, 16], [-60, 985, 12, 40, 16]]}]}\n'; open(os.path.join(home, 'parts', 'feet.json'), 'w', newline='').write(region); ops.open(); have = {o.dotsculpt.part: o for o in scene.ours('shape')}; ok('every part became an object, the region in place of its group', set(have) == {'head', 'torso', 'arm', 'leg', 'belly', 'hand', 'boot', 'belt', 'badge'}, set(have)); read = lambda f=path: open(f, encoding='utf-8', newline='').read()
    ops.save(); ok('saved without a change: not one letter differs', read() == DOTS and read(os.path.join(home, 'parts', 'feet.json')) == region); obj = lambda k, role='shape': next(o for o in scene.ours(role) if o.dotsculpt.part == k)
    def differs(what, *want):
        """Exactly these places of the file changed: (part, key, place in the list ..., new value)."""
        ops.save(); new, old = json.loads(read()), json.loads(differs.old)
        for k, *way, v in want:
            p = next(p for p in old['parts'] if p['name'] == k)
            for w_ in way[:-1]: p = p[w_]
            p[way[-1]] = v
        ok(what, new == old, [(a, b) for a, b in zip(new['parts'], old['parts']) if a != b]); differs.old = read()
    differs.old = DOTS; S = .0017; obj('head').data.vertices[2 * 4 + 2].co.x += 3 * S; differs('one dot of a ring moved: one number', ('head', 'rings', 2, 2, 37)); ok('the rest of the text kept its form', '[70, -46.50, 46.5, null, 50]' in read() and '[1.50, 2e1, null]' in read()); obj('torso').data.vertices[4 + 1].co.y -= 2 * S; ops.save(); new = json.loads(read())['parts'][1]['rings'][1]; ok('an open depth gets a number only where it was moved', new[3] is not None and new[4] is None, new); differs.old = read()
    b = obj('arm').data.splines[0].bezier_points[1]; b.co.x += 5 * S; b.radius *= 1.5; differs('tube: place and width', ('arm', 'dots', 1, [101, 330, 24, 4, 22.5])); obj('boot').location.x += 2 * S; ops.save(); ok('a region is written to its own file', json.loads(read(os.path.join(home, 'parts', 'feet.json')))['parts'][0]['dots'] == [[30, 975, 18, 40, 16], [-60, 985, 12, 42, 16]] and read() == differs.old); o = obj('belly'); o.location.z -= 10 * S; o.scale.x *= 1.1; differs('ball: place and size', ('belly', 'at', 1, 410), ('belly', 'size', 0, 44)); ob = obj('belt'); ob.location.z -= 4 * S; differs('band: rows', ('belt', 'rows', [444, 466])); obj('badge').data.splines[0].bezier_points[0].co.x -= 2 * S; differs('sharp corner stays a corner', ('badge', 'dots', 0, [18, 250]), ('badge', 'dots', 1, [18, 250])); obj('hand').data.vertices[1].co.z -= 5 * S; differs('hand: fingertip', ('hand', 'tip', 1, 565)); g = obj('head', 'points'); g.data.vertices[0].co.y -= S; differs('surface dot', ('head', 'points', 0, 2, -59))
    p = obj('leg').dotsculpt; p.blend, p.mirror, p.group = 9, False, 'legs'; differs('settings of a part', ('leg', 'blend', 9), ('leg', 'mirror', False), ('leg', 'group', 'legs'))
    # more and fewer dots
    o = obj('torso'); bpy.context.view_layer.objects.active = o; bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='DESELECT'); import bmesh; bm = bmesh.from_edit_mesh(o.data); bm.verts.ensure_lookup_table(); up = [f for f in bm.edges if {v.index // 4 for v in f.verts} == {2, 3}]; bmesh.ops.subdivide_edges(bm, edges=up, cuts=1, use_grid_fill=True); bmesh.update_edit_mesh(o.data); ops.save(); r = json.loads(read())['parts'][1]['rings']; ok('a loop cut makes a ring', len(r) == 5 and r[3] == [415, -67, 67, -39, 41] and bpy.context.object.mode == 'EDIT', r); bpy.ops.object.mode_set(mode='OBJECT'); differs.old = read()
    # new parts, copies, deleted ones
    bpy.context.scene.cursor.location = (30 * S, -40 * S, 700 * S); ops.add(kind='tube', name='strap', group='straps', color=(1, 0, 0), mirror=True); ops.save(); p = json.loads(read())['parts'][-1]; ok('new tube at the cursor', p['name'] == 'strap' and p['color'] == '#ff0000' and p['mirror'] is True and p['dots'][0] == [30, 240, 12, -40], p); bpy.data.objects['strap'].select_set(True); c = obj('strap').copy(); c.data = c.data.copy(); bpy.context.scene.collection.objects.link(c); c.location.x += 10 * S; bpy.data.objects.remove(obj('badge')); ops.save(); q_ = [p['name'] for p in json.loads(read())['parts']]; ok('a copy is a part of its own, a deleted one is gone', 'strap_2' in q_ and 'badge' not in q_ and len(q_) == 10, q_); ok('last state kept', 'badge' in read(path + '.bak') and 'strap_2' not in read(path + '.bak'))
    # an undo that goes behind the last save, and somebody else writing meanwhile
    bpy.ops.ed.undo_push(message='before'); obj('strap').location.x += 5 * S; bpy.context.view_layer.update(); ops.add(kind='ball', name='pearl', group='pearls'); ops.save(); bpy.ops.ed.undo_push(message='after'); late = json.loads(read()); bpy.ops.ed.undo(); q = bpy.context.scene.dotsculpt; ops.save(); D = json.loads(read()); at = lambda D, k: next((p for p in D['parts'] if p['name'] == k), None); ok('after an undo the scene is written, not the later state', at(late, 'pearl') and not at(D, 'pearl') and at(D, 'strap')['dots'][0][0] == 30 and at(late, 'strap')['dots'][0][0] == 35, [p['name'] for p in D['parts']]); at(D, 'leg')['blend'] = 11; D['parts'].append(dict(name='guest', group='body', kind='ball', at=[0, 300, 0], size=[9, 9, 9])); json.dump(D, open(path, 'w')); obj('strap').location.x += S; ops.save(); D = json.loads(read()); ok('what others wrote meanwhile is kept', at(D, 'leg')['blend'] == 11 and at(D, 'guest') and at(D, 'strap')['dots'][0][0] == 31)
    # face and body
    ops.open(); ops.mark(what='face'); ops.mark(what='lines'); ops.mark(what='body'); D = json.loads(read()); f = D['face']; ok('marks and outlines for the face', f['on'] == 'head' and len(f['eyes']) == 2 and len(f['brows']) == 2 and len(f['lips']['line']) == 11 and D['body']['knee'] == [40, 715, 0], f); way = lambda *w: next(o for o in scene.ours('mark') if json.loads(o.dotsculpt.way) == list(w)); old = read(); ops.save(); ok('they too are saved without a trace when nothing moved', read() == old); ops.add(kind='ball', name='knee', group='body'); ops.save(); ops.open(); have = {o.name for o in scene.ours()}; ok('a joint and a part of the same name both keep it', {'knee', 'body: knee', 'face: eye'} <= have and not any('.0' in k for k in have), have); bpy.data.objects.remove(obj('knee')); ops.save(); old = read(); way('face', 'eyes', 1, 'top').data.splines[0].bezier_points[2].co.y += S; way('body', 'knee').location.z += 5 * S; way('face', 'eyes', 1, 'iris').location.x += S; ops.save(); D = json.loads(old); E = D['face']['eyes'][1]; E['top'][2][1] = round(E['top'][2][1] - 1, 2); E['iris'][0] = round(E['iris'][0] + 1, 2); D['body']['knee'][1] = 710; ok('a moved mark changes its number', json.loads(read()) == D); ops.mark(what='twin'); D = json.loads(read())['face']['eyes']; ok('the other eye is its mirror image', D[0]['iris'][0] == -D[1]['iris'][0] and [-v[0] for v in D[0]['top']] == [v[0] for v in D[1]['top']])
    # the engine
    with open(path, 'w', encoding='utf-8', newline='') as f: f.write(DOTS)
    ops.open(); ops.run(what='quick'); j = ui.JOB
    while not j.proc: time.sleep(.05)
    time.sleep(1.5); ops.cancel(); note = wait(); ok('cancelled: its process has ended', note == 'Cancelled' and j.proc.poll() is not None, note); ops.run(what='quick'); note = wait(); c = scene.coll('base', '', make=False); ok('quick build through the add-on: ' + note.replace('\n', ', '), c and c.name == 'Base' and sum(len(o.data.polygons) for o in c.objects) > 5000, note); z = [(o.matrix_world @ scene.Vector(v)).z for o in c.objects for v in o.bound_box]; ok('the model stands where the dots are', abs(max(z) - 1.7) < .06 and abs(min(z)) < .04, (min(z), max(z))); scene.base(home); ok('the next one takes its place', len([k for k in bpy.data.collections if k.name.startswith('Base')]) == 1 and len(bpy.data.materials) < 12); have = {o.name for o in scene.coll('base', '', make=False).objects}; ok('finished pieces and parts share no names', 'base: belt' in have and 'belt' in bpy.data.objects and not any('.0' in k for k in have), have); ops.run(what='check'); note = wait(); ok('check: ' + note.split('\n')[0], 'to look at' in note and 'DotSculpt check' in bpy.data.texts, note)
    work = ui.job.ds.Runner(home).work
    import hashlib
    def files():
        return [hashlib.sha256(open(p, 'rb').read()).digest() for p in (
            path, os.path.join(home, 'base.blend'), os.path.join(home, 'base.glb'),
            os.path.join(work, 'base.npz'), os.path.join(work, 'shape.pkl'))]
    before = files()
    bpy.context.scene.dotsculpt.molding = 'strong'
    ops.run(what='clay')
    note = wait()
    ok('clay preview leaves the build and dots unchanged', before == files(), note)
    ok('clay objects replace the displayed base', all(o.name.startswith('clay: ') for o in scene.coll('base', '', make=False).objects) and 'Preview only' in note, note)
    report = json.load(open(os.path.join(work, 'mold.json')))
    ok('molding mode reached the engine', report['mode'] == 'strong', report['mode'])
    bpy.ops.preferences.addon_disable(module=name); ok('switched off again', not hasattr(bpy.types.Scene, 'dotsculpt')); print(f'all {n[0]} checks passed in {time.time() - t0:.0f} s')

if __name__ == '__main__':
    if '--' in sys.argv: inside(*sys.argv[sys.argv.index('--') + 1:])
    else: sys.exit(outside(*sys.argv[1:2]))
