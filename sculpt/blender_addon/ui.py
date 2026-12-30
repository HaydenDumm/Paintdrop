"""The sidebar tab: settings, buttons, and what happens when they are pressed."""
import bpy, contextlib, filecmp, json, os, re, shutil, textwrap, numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, PointerProperty, StringProperty
from . import job, marks, scene, shapes
REL = {'PATH_SUPPORTS_BLEND_RELATIVE'}
JOB = None # the engine's run, one at a time
WATCH = None # Paintdrop's after.watch: hears when a run's result lands in the scene
KINDS = [('tube', 'Tube', 'Arms, legs, hair locks, straps: dots along the middle', 'CURVE_DATA'), ('plate', 'Plate', 'Buckles, pockets, brooches, openings: a closed outline', 'MESH_PLANE'), ('ball', 'Ball', 'Round volumes: shoulder, calf, knee, gem', 'MESH_UVSPHERE'), ('rings', 'Rings', 'Head, trunk, skirt, hair mass: outlines row by row', 'MESH_CYLINDER'), ('layer', 'Band', 'Belt, cuff, stocking: lies all the way round another part', 'MOD_THICKNESS'), ('hand', 'Hand', 'Five fingers from wrist, fingertip and thumb', 'VIEW_PAN')]
RUNS = dict(game=('Rig Last Reconstruction', [('game',)]), brief=('AI brief', [('brief',)]), guide=('Apply guide', [('guide',)]), widths=('Check sheet', [('dots','widths')]), sizes=('Sizes', [('dots','sizes')]), clips=('Clips', [('clips',)]), style=('Check paint', [('style',)]), adopt=('Use proposed dots', [('dots','adopt')]), publish=('Build from regions', [('dots','reconstruct','publish')]), reconstruct=('Reconstruct', [('dots','reconstruct')]), trace=('Trace body', [('dots', 'trace', 'apply')]), clay=('Clay preview', [('dots', 'clay')]), canvas=('Pictures', [('dots', 'canvas')]), quick=('Quick build', [('dots', 'build', 'quick')]), full=('Full build', [('dots', 'build')]), check=('Check', [('dots', 'check')]), look=('Look', []), clean=('Clean', [('dots', 'clean')]), bake=('Prep + Bake', [('prep',), ('bake',)]), paint=('Paint', [('paint',)]), rig=('Rig', [('rig',), ('measure',)]), all=('All', [('dots', 'clean'), ('all',)]))
NEEDS = dict(check=('base.npz', 'Build first'), look=('base.npz', 'Build first'), clean=('base.npz', 'Build first'), all=('base.npz', 'Build first'), bake=('high.npz', 'Clean comes first'), paint=('normal.npy', 'Prep + Bake comes first'), rig=('paint.png', 'Paint comes first'))
SHEETS = [('style.png','Paint check'), ('sheet.png','Sheet'), ('clips.png','Contacts'), ('recognition.png','Regions'), ('reconstruction.png','Sculpt'), ('projection.png','Projection'), ('clay.png', 'Clay'), ('compare.png', 'Compare'), ('compare_turn.png', 'Turned'), ('compare_head.png', 'Head'), ('labels.png', 'Parts'), ('look.png', 'Look'), ('canvas_all.png', 'Grid'), ('joints_body.png', 'Joints'), ('face_all.png', 'Face')]

# ---------------------------------------------------------------- settings
def regroup(s, context):
    if scene.QUIET or not s.role: return
    o = s.id_data; g = scene.group(s.group.strip() or 'body')
    for c in list(o.users_collection):
        if str(c.get(scene.MARK, '')).startswith('group:') and c != g: c.objects.unlink(o)
    if o.name not in g.objects: g.objects.link(o)
def redress(s, context): None if scene.QUIET or not s.role else scene.dress(s.id_data)
def groups(s, context, text): return sorted({o.dotsculpt.group for o in scene.ours('shape')})
def names(s, context, text): return sorted({o.dotsculpt.part for o in scene.ours('shape')} | set(groups(s, context, text)))
def number(name, text, lo, hi, **k): return FloatProperty(name=name, description=text, min=lo, max=hi, options=set(), **k)
class DotPart(bpy.types.PropertyGroup):
    """What an object stands for. source is the part exactly as the file has it."""
    role: StringProperty(options={'HIDDEN'}); way: StringProperty(options={'HIDDEN'}); file: StringProperty(options={'HIDDEN'}); index: IntProperty(options={'HIDDEN'}); source: StringProperty(options={'HIDDEN'}); part: StringProperty(options={'HIDDEN'}); kind: StringProperty(options={'HIDDEN'})
    group: StringProperty(name='Group', description='Parts of one group melt together. What could be taken off by itself needs its own group', search=groups, search_options={'SUGGESTION'}, update=regroup, options=set())
    on: StringProperty(name='On', description='Names of the parts or groups this one lies on, with commas between. It then needs no depth of its own', search=names, search_options={'SUGGESTION'}, options=set())
    mirror: BoolProperty(name='Mirror', description='The same again on the other side', update=redress, options=set()); cut: BoolProperty(name='Cut', description='Takes material away from the parts of its group that come before it', options=set())
    color: FloatVectorProperty(name='Colour', description='Main colour in the picture. It guides the snapping and fills what no picture shows', subtype='COLOR_GAMMA', size=3, min=0, max=1, update=redress, options=set())
    made: EnumProperty(name='Made of', description='Decides shine and cleaning in the clean-up', items=[(k, k.capitalize() if k != 'auto' else 'From its name', '') for k in scene.MADE], options=set())
    face: EnumProperty(name='Side', description='Which side of the figure it lies on', items=[('front', 'Front', ''), ('back', 'Back', ''), ('all', 'All round', '')], options=set())
    relief: number('Relief', 'Dark lines of the picture become grooves: strands, folds, seams. 0.5 to 2 is usual', 0, 5); blend: number('Blend', 'How softly it melts into its group, 0 is hard', 0, 60)
    thick: number('Thickness', 'How far it stands out, in units', 0, 60); puff: number('Puff', '0 flat, 1 like a pillow', 0, 1); gap: number('Gap', 'Room left below it', 0, 40); drop: number('Drop', 'Fuller below', 0, .5); hollow: number('Hollow', 'Wall of an open shell such as a skirt, 0 is solid', 0, 40); tilt: number('Tilt', 'The front hangs lower', -3, 3)
    flat: number('Flat', 'Depth as a share of the width, for dots without a depth of their own', .05, 5); width: number('Palm', 'Width of the palm', 1, 200); curl: number('Curl', '0 open, 1 closed', 0, 1); turn: number('Turn', 'Rolls the hand, degrees', -360, 360, precision=0); square: number('Square', '2 is an ellipse, 3 boxy, where a ring does not say it itself', 1, 10)
    cap: FloatVectorProperty(name='Dome', description='Height of the round closing at the top and at the bottom', size=2, min=0, max=400, options=set())
class DotScene(bpy.types.PropertyGroup):
    folder: StringProperty(name='Folder', description='Everything that belongs to the character lives here', subtype='DIR_PATH', options=REL); height: FloatProperty(name='Height', description='Metres from the top of the figure to the soles', default=1.7, min=.05, max=100, precision=3, unit='LENGTH', options=set())
    front: StringProperty(name='Front', description='Plain or transparent background, upright, 2000 to 3000 pixels tall is best', subtype='FILE_PATH', options=REL); side: StringProperty(name='Side', description='The same pose from the side, looking to the left', subtype='FILE_PATH', options=REL); back: StringProperty(name='Back', subtype='FILE_PATH', options=REL)
    flip: BoolProperty(name='Side view looks right', description='Turn it round when it is taken in', options=set()); use_body: BoolProperty(name='Body set', description='The same views in plain fitted clothes: the true shape under loose garments', options=set())
    body_front: StringProperty(name='Front', subtype='FILE_PATH', options=REL); body_side: StringProperty(name='Side', subtype='FILE_PATH', options=REL); body_back: StringProperty(name='Back', subtype='FILE_PATH', options=REL)
    loaded: StringProperty(options={'HIDDEN'}); home: StringProperty(options={'HIDDEN'}); loaded_height: FloatProperty(default=1.7, options={'HIDDEN'}); notes: StringProperty(options={'HIDDEN'}); title: StringProperty(options={'HIDDEN'})
    style_file: StringProperty(name='Style skill', subtype='FILE_PATH', description='Optional SKILL.md, style guide or JSON profile for this project')
    subject: EnumProperty(name='Subject', items=[
        ('auto','From file or automatic','Read recognition.json or infer from views'),
        ('humanoid','Humanoid','Standing biped with arms apart'),
        ('quadruped','Quadruped','Standing animal in profile, facing left'),
        ('parts','Named parts','Keep custom volumes and annotations')],default='auto',options=set())
    molding: EnumProperty(name='Body molding', items=[
        ('file', 'From file', 'Use dots.json, default Auto'),
        ('auto', 'Auto', 'Fair uneven limb and torso controls while preserving marked anchors'),
        ('strong', 'Strong', 'For rough traces, allow greater corrections'),
        ('off', 'Off', 'Skip automatic body molding and head protection')],
        default='file', options=set())
    look_size: FloatProperty(name='Look: units across', description='Size of the region Look shows, 1000 is the whole height', default=200, min=10, max=1200, precision=0, options=set()); afresh: BoolProperty(name='Settings afresh', description='Write character.py and paint.py anew from the dots. The old ones are kept as .bak', options=set())

# ---------------------------------------------------------------- helpers
def note(title, lines): s = bpy.context.scene.dotsculpt; s.title = title; s.notes = '\n'.join(lines)
def write_text(name, lines):
    t = bpy.data.texts.get(name) or bpy.data.texts.new(name); t.clear(); t.write('\n'.join(lines) + '\n'); t.cursor_set(0)
def redraw():
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas: a.tag_redraw() if a.type == 'VIEW_3D' else None
def runner(): return job.ds.Runner(scene.folder())
def in_object_mode(work):
    """Do something that rebuilds objects, then go back to what the person was editing."""
    o = bpy.context.view_layer.objects.active; name, mode = (o.name, o.mode) if o else ('', 'OBJECT')
    if mode != 'OBJECT': bpy.ops.object.mode_set(mode='OBJECT')
    try: return work()
    finally:
        o = bpy.data.objects.get(name)
        if mode == 'EDIT' and o and bpy.context.view_layer.objects.active == o and o.dotsculpt.role: bpy.ops.object.mode_set(mode='EDIT')
def prepare_view(context):
    """Lines in the parts' colours, models with their picture."""
    v = context.space_data
    if v and v.type == 'VIEW_3D': v.shading.type = 'SOLID'; v.shading.color_type = 'TEXTURE'; v.shading.wireframe_color_type = 'OBJECT'; v.clip_start = min(v.clip_start, .01)
def shape_of(o):
    """The part's main object, also when its loose dots are selected."""
    if not o or o.dotsculpt.role not in ('shape', 'points'): return None
    return o if o.dotsculpt.role == 'shape' else next((k for k in scene.ours('shape') if (k.dotsculpt.file, k.dotsculpt.index) == (o.dotsculpt.file, o.dotsculpt.index)), None)
class Button(bpy.types.Operator):
    """Shows a Fault as a message instead of a traceback."""
    bl_options = {'REGISTER', 'UNDO'}
    def execute(s, context):
        try: return s.act(context) or {'FINISHED'}
        except (scene.Fault, OSError) as e: s.report({'ERROR'}, str(e)); return {'CANCELLED'}
def face_figure(context):
    """Look at the whole figure from the front."""
    a = context.area; r = next((k for k in a.regions if k.type == 'WINDOW'), None) if a and a.type == 'VIEW_3D' else None
    if r and not bpy.app.background:
        with context.temp_override(area=a, region=r): bpy.ops.view3d.view_axis(type='FRONT'); a.spaces.active.region_3d.view_location = (0, 0, scene.size() * 500); a.spaces.active.region_3d.view_distance = scene.size() * 1700
def opened(context):
    if not scene.is_open(): raise scene.Fault('Open the character first')

# ---------------------------------------------------------------- the engine's runs
def start(what, stages=None):
    global JOB
    if JOB: raise scene.Fault(f'{JOB.what} is still running')
    home = scene.folder(); work = job.ds.Runner(home).work
    if what in NEEDS and not os.path.exists(os.path.join(work, NEEDS[what][0])): raise scene.Fault(NEEDS[what][1])
    style = bpy.context.scene.dotsculpt.style_file
    tasks = stages or RUNS[what][1]
    if style and what in ('brief','guide','paint','reconstruct','publish','adopt','all'):
        tasks = [(*t, '--style-skill', bpy.path.abspath(style)) for t in tasks]
    JOB = job.Job(what, home, tasks, bpy.app.binary_path); note(RUNS[what][0], [])
    if not bpy.app.background and not bpy.app.timers.is_registered(follow): bpy.app.timers.register(follow, first_interval=.3, persistent=True)
def follow():
    """The timer: looks after the run, and brings its result in when it is done."""
    global JOB
    if JOB is None: return None
    if not JOB.tick(): redraw(); return .5
    j, JOB = JOB, None
    try:
        with WATCH() if WATCH else contextlib.nullcontext(): finish(j)
    except (scene.Fault, OSError) as e: note(RUNS[j.what][0], [str(e)])
    if not bpy.app.background:
        with bpy.context.temp_override(window=bpy.context.window_manager.windows[0]): bpy.ops.ed.undo_push(message='DotSculpt ' + RUNS[j.what][0])
    redraw(); return None
def finish(j):
    title = RUNS[j.what][0]; write_text({'check': 'DotSculpt check'}.get(j.what, 'DotSculpt log'), j.lines + ([j.error] if j.error else [])); time_ = f'{j.seconds:.0f} s'
    if scene.folder() != j.folder: return note(title, [f'Finished for {j.folder}, which is no longer open'])
    if j.error: return note(title, [j.error] if j.error == 'Cancelled' else ['Failed: ' + j.error, 'The whole story: text "DotSculpt log"'])
    if j.what == 'canvas': n = scene.pictures(j.work); note(title, [f'{n} pictures in place, {time_}'] + [l.strip() for l in j.lines if 'not even' in l])
    elif j.what=='game':
        note(title,[time_,*[line for line in j.lines if line.startswith(('Rig study','Game copy'))]])
    elif j.what in ('trace','adopt'):
        if scene.ours():
            return note(title, ['The scene changed. Open the project to load the new dots.'])
        n = in_object_mode(scene.load)
        note(title, [f'{n} editable parts, {time_}. Check them with Clay preview.'] +
             [line.strip() for line in j.lines if 'Trace:' in line and 'trace.json' not in line])
    elif j.what in ('reconstruct','publish'):
        n = scene.bring(os.path.join(j.work,'reconstruction.blend'), 'base', 'Base', lambda k: True, 'reconstruction: ')
        scene.show('game', False)
        scene.show('base', True)
        with open(os.path.join(j.work,'recognition.json'), encoding='utf-8') as f:
            report = json.load(f)
        note(title, [f"{n:,} triangles, {len(report['parts'])} regions, {time_}", 'Built base and saved region groups in work.' if j.what=='publish' else 'Saved in work. Inspect Regions and Sculpt.'] + report['notes'])
    elif j.what == 'clay':
        n = scene.bring(os.path.join(j.work, 'clay.blend'), 'base', 'Base', lambda k: True, 'clay: ')
        scene.show('game', False)
        scene.show('base', True)
        note(title, [f'{n:,} triangles, {time_}', 'Preview only. Build before Clean.'] +
             [line.strip() for line in j.lines if 'body molding:' in line])
    elif j.what in ('quick', 'full'): n = scene.base(j.folder); note(title, [f'{n:,} triangles, {time_}'] + [f'{m[1].capitalize()}: {m[2]}% of the outline shared' for l in j.lines if (m := re.match(r'\s*(front|side|back): ([\d.]+)% of the outline', l))])
    elif j.what in ('brief','guide'):
        if j.what=='brief':
            with open(os.path.join(j.work,'assistant.md'),encoding='utf-8') as f:
                write_text('DotSculpt AI brief',f.read().splitlines())
            note(title,[time_,'Read work/assistant.md and the response template.'])
        else:
            note(title,[time_,'Saved assistant.json. Reconstruct to review.'])
    elif j.what in ('widths','sizes','clips','style'):
        note(title, [time_, *j.lines[-4:]])
        if j.what in ('widths','clips'):
            show_picture(os.path.join(j.work, 'sheet.png' if j.what=='widths' else 'clips.png'), True)
    elif j.what == 'check': bad = [re.sub(r'\s+', ' ', l.strip()) for l in j.lines if re.match(r'\s+(WEAK|MISSING)', l)]; good = sum(bool(re.match(r'\s+good', l)) for l in j.lines); note(title, [f'{good} good, {len(bad)} to look at'] + [l.split(': ')[0] for l in bad] + ['Details: text "DotSculpt check"'])
    elif j.what == 'look': note(title, [f'Done, {time_}']); show_picture(os.path.join(j.work, 'look.png'), only_if_open=True)
    elif j.what == 'clean': note(title, [f'Settings and paint script written, joints measured, {time_}'])
    else: n = scene.game(j.folder, j.work, j.out); note(title, [f'{n:,} triangles, {time_}'] + [l.strip() for l in j.lines if re.match(r'\s*bones \d', l)])
def show_picture(path, only_if_open=False):
    """In an image editor that is open already, or in a window of its own."""
    wm = bpy.context.window_manager; hit = next(((w, a) for w in wm.windows for a in w.screen.areas if a.type == 'IMAGE_EDITOR'), None)
    if not hit:
        if only_if_open: return
        bpy.ops.wm.window_new(); w = wm.windows[-1]; a = w.screen.areas[0]; a.type = 'IMAGE_EDITOR'; hit = w, a
    im = bpy.data.images.load(path, check_existing=True); im.reload(); w, a = hit; a.spaces.active.image = im
    with bpy.context.temp_override(window=w, area=a, region=next(r for r in a.regions if r.type == 'WINDOW')): bpy.ops.image.view_all('INVOKE_DEFAULT', fit_view=True)

# ---------------------------------------------------------------- buttons: character
class New(Button):
    """Start a character: the folder is made, the pictures are copied into it and laid on one grid"""
    bl_idname = 'dotsculpt.new'; bl_label = 'New'
    def act(s, context):
        q = context.scene.dotsculpt; home = scene.folder(); full = lambda f: os.path.abspath(bpy.path.abspath(f)) if f else ''
        if not home: raise scene.Fault('Choose a folder for the character')
        if os.path.exists(os.path.join(home, 'dots.json')): raise scene.Fault('There is a character in this folder already: use Open')
        sets = {'pictures': {v: full(getattr(q, v)) for v in ('front', 'side', 'back')}, 'body_pictures': {v: full(getattr(q, 'body_' + v)) for v in ('front', 'side', 'back')} if q.use_body else {}}
        if not sets['pictures']['front']: raise scene.Fault('A front picture is needed')
        name = lambda k, v, f: ('body_' if k != 'pictures' else '') + v + os.path.splitext(f)[1].lower()
        for k, v, f in ((k, v, f) for k, pics in sets.items() for v, f in pics.items() if f):
            if not os.path.isfile(f): raise scene.Fault(f'No such picture: {f}')
            to = os.path.join(home, name(k, v, f))
            if os.path.exists(to) and not filecmp.cmp(f, to, shallow=False): raise scene.Fault(f'The folder has another {name(k, v, f)} already')
        os.makedirs(home, exist_ok=True); D = dict(height=round(q.height, 4), head=[0, 175])
        for k, pics in sets.items():
            for v, f in pics.items():
                if not f: continue
                to = name(k, v, f); D.setdefault(k, {})[v] = dict(file=to, flip=True) if v == 'side' and q.flip else to
                if not os.path.exists(os.path.join(home, to)): shutil.copyfile(f, os.path.join(home, to))
        with open(os.path.join(home, 'dots.json'), 'w', encoding='utf-8') as f: f.write('{' + ',\n '.join(f'{json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}' for k, v in D.items()) + ',\n "parts": [\n ]}\n')
        scene.clear('base'); scene.clear('game'); scene.load(); prepare_view(context); face_figure(context); start('canvas')
class Open(Button):
    """Bring a character's pictures, dots and last model into the scene. Changes that were not saved are lost"""
    bl_idname = 'dotsculpt.open'; bl_label = 'Open'
    def act(s, context):
        home = scene.folder(); work = runner().work
        if not home: raise scene.Fault('Choose the folder of the character')
        first = not context.scene.dotsculpt.loaded; n = in_object_mode(scene.load); scene.clear('base'); scene.clear('game'); b = scene.base(home); prepare_view(context); face_figure(context) if first else None; note('Opened', [f'{n} parts' + (f', last model {b:,} triangles' if b else '')]); s.report({'INFO'}, f'{n} parts')
        if scene.stale(home, work): scene.clear('pictures'); scene.clear('body pictures'); start('canvas')
        else: scene.pictures(work)
class Show(Button):
    """Show or hide it"""
    bl_idname = 'dotsculpt.show'; bl_label = 'Show'; key: StringProperty(options={'HIDDEN'})
    def act(s, context): scene.show(s.key, not scene.show(s.key))

# ---------------------------------------------------------------- buttons: dots
class Save(Button):
    """Write the changes into the character's files. Whatever was not touched stays letter for letter; the last state is kept as .bak"""
    bl_idname = 'dotsculpt.save'; bl_label = 'Save dots'
    def act(s, context): opened(context); t, _ = in_object_mode(scene.save); note('Saved', [k[:1].upper() + k[1:] for k in t.split(', ')]); s.report({'INFO'}, t)
def at_cursor(context): x, d, y = scene.units(context.scene.cursor.location[:], scene.size())[0]; return float(x), float(d), float(y)
def from_side(context):
    """Is the view a side view?"""
    r = getattr(context.space_data, 'region_3d', None); return bool(r) and abs((r.view_rotation @ scene.Vector((0, 0, 1))).x) > .9
class Add(Button):
    """Add a part at the 3D cursor"""
    bl_idname = 'dotsculpt.add'; bl_label = 'New part'
    kind: EnumProperty(items=[k[:3] for k in KINDS], options={'HIDDEN'}); name: StringProperty(name='Name'); group: StringProperty(name='Group', search=groups, search_options={'SUGGESTION'}); color: FloatVectorProperty(name='Colour', description='Taken from the picture under the cursor', subtype='COLOR_GAMMA', size=3, min=0, max=1, default=(.7, .7, .7)); mirror: BoolProperty(name='Mirror', description='The same again on the other side'); view: EnumProperty(name='Drawn in', items=[('front', 'Front view', ''), ('side', 'Side view', '')])
    @classmethod
    def description(cls, context, p): return next(k[2] for k in KINDS if k[0] == p.kind)
    def invoke(s, context, event):
        if not scene.is_open(): s.report({'ERROR'}, 'Open a character first'); return {'CANCELLED'}
        near = shape_of(context.object); s.group = near.dotsculpt.group if near else s.group or 'body'; have = {o.dotsculpt.part for o in scene.ours('shape')}; s.name = s.kind if s.kind not in have else scene.free_name(s.kind, have); s.mirror = s.kind == 'hand'; s.view = 'side' if from_side(context) else 'front'; c = scene.pick(runner().work, s.view, [at_cursor(context)]); s.color = c or (.7, .7, .7); return context.window_manager.invoke_props_dialog(s, width=300, title='New ' + next(k[1] for k in KINDS if k[0] == s.kind).lower())
    def draw(s, context):
        q = s.layout; q.use_property_split = True; q.use_property_decorate = False; [q.prop(s, k) for k in ('name', 'group', 'color', 'mirror') + (('view',) if s.kind in ('tube', 'plate') else ())]
    def act(s, context):
        opened(context); have = {o.dotsculpt.part for o in scene.ours('shape')}; name = s.name.strip() or s.kind; near = shape_of(context.object)
        if name in have: raise scene.Fault(f'There is a part called {name} already')
        x, d, y = at_cursor(context); x = abs(x) if s.mirror else x; t = shapes.tidy; side = s.view == 'side'; a, b = (d, x) if side else (x, d); p = dict(name=name, group=s.group.strip() or 'body', kind=s.kind, color='#%02x%02x%02x' % tuple(round(v * 255) for v in s.color)); p.update(mirror=True) if s.mirror else None; p.update(view='side') if side and s.kind in ('tube', 'plate') else None
        if s.kind == 'tube': p['dots'] = [[t(a), t(y + k), 12, t(b)] for k in (-60, -20, 20, 60)]
        elif s.kind == 'plate': p.update(dots=[[t(a + i), t(y + j)] for i, j in ((-20, -14), (20, -14), (20, 14), (-20, 14))], d=t(b), thick=3)
        elif s.kind == 'ball': p.update(at=[t(x), t(y), t(d)], size=[25, 30, 25])
        elif s.kind == 'rings': p['rings'] = [[t(y + k), t(x - w), t(x + w), t(d - w * .8), t(d + w * .8)] for k, w in ((-60, 24), (-20, 30), (20, 30), (60, 24))]
        elif s.kind == 'hand': p.update(wrist=[t(x), t(y), t(d)], tip=[t(x), t(y + 95), t(d)], thumb=[t(x), t(y + 55), t(d - 32)], width=38)
        else:
            on = near.dotsculpt.part if near else next((o.dotsculpt.part for o in scene.ours('shape') if o.dotsculpt.kind == 'rings'), None)
            if not on: raise scene.Fault('Select the part the band lies on')
            p.update(on=[on], rows=[t(y - 12), t(y + 12)], thick=4)
        parts = [json.loads(o.dotsculpt.source) for o in scene.ours('shape')]; bpy.ops.object.mode_set(mode='OBJECT') if context.object and context.object.mode != 'OBJECT' else None; o = scene.draw('', min([k.dotsculpt.index for k in scene.ours()] + [0]) - 1, p, 'shape', parts + [p], scene.size()); [k.select_set(False) for k in context.selected_objects]; o.select_set(True); context.view_layer.objects.active = o
class AddPoint(Button):
    """Add a dot with a depth at the 3D cursor: the surface of the part is pulled through it"""
    bl_idname = 'dotsculpt.add_point'; bl_label = 'Surface dot at cursor'
    @classmethod
    def poll(cls, context): o = shape_of(context.object); return bool(o) and o.dotsculpt.kind in ('rings', 'plate')
    def act(s, context):
        o = shape_of(context.object); q = o.dotsculpt; S = scene.size(); bpy.ops.object.mode_set(mode='OBJECT'); g = next((k for k in scene.ours('points') if (k.dotsculpt.file, k.dotsculpt.index) == (q.file, q.index)), None); at = context.scene.cursor.location
        if g is None: x, d, y = at_cursor(context); g = scene.draw(q.file, q.index, {**json.loads(q.source), 'points': [[x, y, d]]}, 'points', [], S); g.data.attributes['dot_b'].data[0].value = -1 # new, whatever the file says
        else: n = len(g.data.vertices); g.data.vertices.add(1); g.data.vertices[n].co = g.matrix_world.inverted() @ at; g.data.attributes['dot_b'].data[n].value = -1; g.data.update()
        [k.select_set(False) for k in context.selected_objects]; g.select_set(True); context.view_layer.objects.active = g
class Pick(Button):
    """Take the colour from the picture, where the part lies"""
    bl_idname = 'dotsculpt.pick'; bl_label = 'Colour from the picture'
    @classmethod
    def poll(cls, context): return bool(shape_of(context.object))
    def act(s, context):
        o = shape_of(context.object); p, _ = scene.read(o, scene.size()); view, at = scene.spots(p); c = scene.pick(runner().work, view, at)
        if not c: raise scene.Fault('No picture shows this place')
        o.dotsculpt.color = c

class Mark(Button):
    """Marks for face and body, written into the character's file at once and then moved onto the picture"""
    bl_idname = 'dotsculpt.mark'; bl_label = 'Marks'; what: EnumProperty(items=[(k, k, '') for k in ('face', 'lines', 'twin', 'body')], options={'HIDDEN'}); soft: BoolProperty(name='Soft chest and seat', description='Marks for the parts that move by themselves later')
    TIPS = dict(face='Eye, nose, mouth and chin at their usual places on the head. Move them onto the picture, then add the outlines', lines='Outlines of eyes, brows and lips round the marks, to be pulled onto the picture. They are carved into the face, drawn in the paint, and needed for the rig', twin='The eye and brow on the right of the picture, turned over for the other side', body='Joints from shoulder to toe, the waist, chest and seat. Check measures the limbs between them')
    @classmethod
    def description(cls, context, p): return cls.TIPS.get(p.what, '')
    def act(s, context):
        opened(context)
        def face(f, parts):
            have = {p['name']: p for p in parts if p['kind'] == 'rings'}; head = have.get(f.get('on', 'head')) or next((p for n, p in have.items() if 'head' in n.lower()), None)
            if not head: raise scene.Fault('Make a rings part called "head" first')
            return {**marks.face_at(head), **f}
        def lines(f, parts):
            if not all(k in f for k in ('eye', 'mouth')): raise scene.Fault('Add the face marks first')
            return {**f, **{k: v for k, v in marks.outlines(f).items() if not f.get(k)}}
        def twin(f, parts):
            if not (f.get('eyes') or f.get('brows')): raise scene.Fault('There are no outlines yet')
            marks.twin(f); return f
        in_object_mode(lambda: scene.amend('body' if s.what == 'body' else 'face', dict(face=face, lines=lines, twin=twin, body=lambda b, parts: {**marks.body_at(s.soft), **b})[s.what]))

# ---------------------------------------------------------------- buttons: engine
class Run(Button):
    """Save the dots and run the engine in the background"""
    bl_idname = 'dotsculpt.run'; bl_label = 'Run'; bl_options = {'REGISTER'}; what: EnumProperty(items=[(k, v[0], '') for k, v in RUNS.items()], options={'HIDDEN'})
    TIPS = dict(game='Build a rigged GLB from the last saved upright reconstruction in work. For live edits use Auto Rig on your selection.', brief='Write work/assistant.md for a vision assistant. Save project edits first', guide='Validate guide.json and install as assistant.json. Use the CLI to replace an existing guide', adopt='Load the last proposed volumes into an empty dots file', publish='Reconstruct and build the normal textured base for Clean. This replaces the previous build', reconstruct='Use existing dots or trace a new surface. Identify regions and clean their forms. Exports to work without replacing the base', trace='Fill an empty project with editable volumes from the front and optional side view. Best for upright characters with arms apart', clay='Preview the assembled geometry without baking colours or replacing your saved base', quick='Saves the dots and builds a coarse model, about half a minute', full='Saves the dots and builds the model with all details, a minute or two', check='Is every feature of face and body there, separate and round? After a full build', look='Pictures and model of one region side by side from several angles: around the selected part, or the 3D cursor', clean='Carry the finished base over, best after a full build: writes the settings, measures the joints', bake='Reduce the triangles, unwrap, and bake the textures', paint='Clean the texture part by part and draw the face', rig='Skeleton, weights, expressions, export to the folder "out"', all='Everything from the base to the rigged model, about four minutes. Best after a full build')
    @classmethod
    def description(cls, context, p): return cls.TIPS.get(p.what, RUNS[p.what][0])
    @classmethod
    def poll(cls, context): return JOB is None
    def act(s, context):
        opened(context); home = scene.folder(); stages = None
        if s.what in ('brief','guide','reconstruct','publish') and (scene.ours() or json.loads(context.scene.dotsculpt.loaded)):
            in_object_mode(scene.save)
        if s.what in ('trace','adopt') and (scene.ours() or json.loads(context.scene.dotsculpt.loaded)):
            raise scene.Fault('Trace only fills an empty project. Existing dots have been left alone.')
        if s.what in ('clay', 'quick', 'full', 'check', 'look', 'clean', 'all'): in_object_mode(scene.save)
        if s.what in ('clay', 'quick', 'full') and not json.loads(context.scene.dotsculpt.loaded): raise scene.Fault('There are no parts yet: add some dots first')
        if s.what == 'look':
            o = context.object if context.object and context.object.dotsculpt.role else None; x, d, y = scene.units([(o.matrix_world @ scene.Vector(v))[:] for v in o.bound_box], scene.size()).mean(0) if o else at_cursor(context); stages = [('dots', 'look', f'{x:.0f},{y:.0f},{context.scene.dotsculpt.look_size:.0f},{d:.0f}', '0,45,90,180')]
        if s.what in ('clean', 'all') and scene.unbuilt(home, runner().work): raise scene.Fault('The dots have changed since the last build: build first')
        if s.what in ('clean', 'all') and context.scene.dotsculpt.afresh:
            for f in ('character.py', 'paint.py'): os.path.exists(os.path.join(home, f)) and os.replace(os.path.join(home, f), os.path.join(home, f + '.bak'))
        if s.what in ('rig', 'all') and scene.no_face(home): raise scene.Fault('The rig needs the outlines of eyes, brows and lips: add them under Face and body, build, then Clean with "Settings afresh"')
        choice = context.scene.dotsculpt.molding
        if choice != 'file' and s.what in ('reconstruct','publish','clay', 'quick', 'full', 'check'):
            stages = [(*stage, 'mold=' + choice) for stage in RUNS[s.what][1]]
        subject = context.scene.dotsculpt.subject
        if s.what in ('reconstruct','publish') and subject != 'auto':
            stages = [(*stage, 'mode='+subject) for stage in (stages or RUNS[s.what][1])]
        start(s.what, stages)
class Cancel(Button):
    """End the engine's process. What was there before stays"""
    bl_idname = 'dotsculpt.cancel'; bl_label = 'Cancel'; bl_options = {'REGISTER'}
    def act(s, context): JOB.cancel() if JOB else None
class Picture(Button):
    """Open this picture in an image editor"""
    bl_idname = 'dotsculpt.picture'; bl_label = 'Picture'; bl_options = {'REGISTER'}; file: StringProperty(options={'HIDDEN'})
    def act(s, context): show_picture(os.path.join(runner().work, s.file))

# ---------------------------------------------------------------- panels
def say(layout, context, text, icon='NONE'):
    """Text that does not end at the edge of the sidebar."""
    n = max(int(context.region.width / (7.2 * context.preferences.system.ui_scale)) - (5 if icon != 'NONE' else 2), 12); c = layout.column(align=True); c.scale_y = .8
    for i, l in enumerate(textwrap.wrap(text, n) or ['']): c.label(text=l, icon=icon if i == 0 else 'BLANK1' if icon != 'NONE' else 'NONE')
class Tab: bl_space_type = 'VIEW_3D'; bl_region_type = 'UI'; bl_category = 'Paintdrop'
class CharacterPanel(Tab, bpy.types.Panel):
    bl_idname = 'DOTSCULPT_PT_character'; bl_label = 'Character'
    def draw(s, context):
        q = context.scene.dotsculpt; c = s.layout.column(); c.use_property_split = True; c.use_property_decorate = False; c.prop(q, 'folder'); there = os.path.exists(os.path.join(scene.folder(), 'dots.json')) if q.folder else False; c.prop(q, 'height')
        if not there:
            for k in ('front', 'side', 'back'): c.prop(q, k)
            c.prop(q, 'flip'); c.prop(q, 'use_body')
            if q.use_body: b = c.box().column(); [b.prop(q, 'body_' + k) for k in ('front', 'side', 'back')]
        r = s.layout.row(align=True); r.enabled = JOB is None; a = r.row(align=True); a.enabled = not there; a.operator('dotsculpt.new', icon='FILE_NEW'); a = r.row(align=True); a.enabled = there; a.operator('dotsculpt.open', icon='FILE_FOLDER', text='Reload' if scene.is_open() else 'Open'); progress(s.layout, context, ('canvas',)); notes(s.layout, context, {'Pictures', 'Opened'})
        if not scene.is_open(): return
        c = s.layout.column(align=True); r = c.row(align=True)
        for t, k in (('Front', 'FRONT'), ('Side', 'RIGHT'), ('Back', 'BACK')): r.operator('view3d.view_axis', text=t).type = k
        r = c.row(align=True); n = 0
        for key, t in (('pictures', 'Pictures'), ('body pictures', 'Body set'), ('dots', 'Dots'), ('base', 'Base'), ('game', 'Game model')):
            on = scene.show(key)
            if on is None: continue
            if n == 3: r = c.row(align=True)
            r.operator('dotsculpt.show', text=t, depress=on, icon='HIDE_OFF' if on else 'HIDE_ON').key = key; n += 1
class Ready(Tab):
    @classmethod
    def poll(cls, context): return scene.is_open()
class DotsPanel(Ready, bpy.types.Panel):
    bl_idname = 'DOTSCULPT_PT_dots'; bl_label = 'Dots'
    def draw(s, context):
        if not json.loads(context.scene.dotsculpt.loaded) and not scene.ours():
            s.layout.operator('dotsculpt.run', text='Trace body', icon='OUTLINER_OB_ARMATURE').what = 'trace'
        progress(s.layout, context, ('trace',))
        notes(s.layout, context, {'Trace body'})
        c = s.layout.column(align=True); c.label(text='New at the 3D cursor'); g = c.grid_flow(row_major=True, columns=3, even_columns=True, align=True)
        for k, t, _, i in KINDS: g.operator('dotsculpt.add', text=t, icon=i).kind = k
        c = s.layout.column(); c.scale_y = 1.2; c.operator('dotsculpt.save', icon='FILE_TICK'); notes(s.layout, context, {'Saved'})
class MarksPanel(Ready, bpy.types.Panel):
    bl_idname = 'DOTSCULPT_PT_marks'; bl_label = 'Face and body'; bl_options = {'DEFAULT_CLOSED'}
    def draw(s, context):
        c = s.layout.column(align=True); r = c.row(align=True); r.operator('dotsculpt.mark', text='1 Marks', icon='HIDE_OFF').what = 'face'; r.operator('dotsculpt.mark', text='2 Outlines', icon='CURVE_BEZCIRCLE').what = 'lines'; c.operator('dotsculpt.mark', text='Mirror the right eye', icon='MOD_MIRROR').what = 'twin'; c = s.layout.column(align=True); c.operator('dotsculpt.mark', text='Body marks', icon='ARMATURE_DATA').what = 'body'
class PartPanel(Ready, bpy.types.Panel):
    bl_idname = 'DOTSCULPT_PT_part'; bl_label = 'Selected part'
    def draw(s, context):
        o = shape_of(context.object); l = s.layout
        if not o: l.label(text='Select one of the dots objects', icon='INFO'); return
        q = o.dotsculpt; l.label(text=f'{q.part}  ({next((k[1] for k in KINDS if k[0] == q.kind), q.kind).lower()})', icon=next((k[3] for k in KINDS if k[0] == q.kind), 'DOT')); c = l.column(); c.use_property_split = True; c.use_property_decorate = False; c.prop(q, 'group'); r = c.row(align=True); r.prop(q, 'color'); r.operator('dotsculpt.pick', text='', icon='EYEDROPPER'); c.prop(q, 'made'); r = c.row(heading='Part'); r.prop(q, 'mirror', toggle=True); r.prop(q, 'cut', toggle=True)
        if q.kind in ('tube', 'plate', 'layer'): c.prop(q, 'on'); c.prop(q, 'face') if q.kind == 'layer' or q.on else None
        c = l.column(align=True); c.use_property_split = True; c.use_property_decorate = False; [c.prop(q, k) for k in ('blend', 'relief') + scene.SHOWN.get(q.kind, ())]
        if context.object == o and o.mode == 'EDIT' and q.kind in ('tube','limb') and o.data.splines:
            b = [k for k in o.data.splines[0].bezier_points if k.select_control_point]
            if len(b) == 1: c = l.box().column(align=True); c.use_property_split = True; c.use_property_decorate = False; c.label(text='Selected dot'); c.prop(b[0], 'radius', text='Half width'); c.prop(b[0], 'weight_softbody', text='Depth : width'); c.prop(b[0], 'tilt', text='Twist')
        if q.kind in ('rings', 'plate'): l.operator('dotsculpt.add_point', icon='CURSOR')
def progress(l, context, mine):
    if JOB and JOB.what in mine:
        b = l.box(); b.label(text=f'{RUNS[JOB.what][0]}, {JOB.seconds:.0f} s', icon='SORTTIME'); q = JOB.last(); say(b, context, (JOB.name + ': ' if JOB.name else '') + q[:120]) if q else None; b.operator('dotsculpt.cancel', icon='CANCEL', text='Cancel')
def notes(l, context, mine):
    q = context.scene.dotsculpt
    if not JOB and q.title in mine and q.notes:
        b = l.box(); b.label(text=q.title, icon='ERROR' if q.notes.startswith('Failed') else 'CHECKMARK'); [say(b, context, t) for t in q.notes.split('\n')]
class BuildPanel(Ready, bpy.types.Panel):
    bl_idname = 'DOTSCULPT_PT_build'; bl_label = 'Build'
    def draw(s, context):
        l = s.layout
        l.prop(context.scene.dotsculpt, 'molding')
        l.prop(context.scene.dotsculpt, 'subject')
        l.prop(context.scene.dotsculpt, 'style_file')
        r = l.row(align=True)
        for key in ('brief','guide'):
            r.operator('dotsculpt.run', text=RUNS[key][0]).what=key
        c = l.column(align=True)
        c.operator('dotsculpt.run', text='Reconstruct', icon='MOD_REMESH').what = 'reconstruct'
        c.operator('dotsculpt.run', text='Rig Last Reconstruction', icon='ARMATURE_DATA').what = 'game'
        if os.path.isfile(os.path.join(runner().work,'proposal.json')) and not scene.ours():
            c.operator('dotsculpt.run', text='Use proposed dots', icon='IMPORT').what = 'adopt'
        for first,second in [('widths','sizes'),('clips','style')]:
            r=c.row(align=True)
            for key in (first,second):
                r.operator('dotsculpt.run',text=RUNS[key][0]).what=key
        c.operator('dotsculpt.run', text='Build from regions', icon='MESH_DATA').what = 'publish'
        l.operator('dotsculpt.run', text='Clay preview', icon='SHADING_SOLID').what = 'clay'
        c = l.column(align=True); r = c.row(align=True); r.scale_y = 1.3; r.operator('dotsculpt.run', text='Quick', icon='PLAY').what = 'quick'; r.operator('dotsculpt.run', text='Full', icon='MESH_MONKEY').what = 'full'; r = c.row(align=True); r.operator('dotsculpt.run', text='Check', icon='CHECKMARK').what = 'check'; r.operator('dotsculpt.run', text='Look', icon='VIEWZOOM').what = 'look'; l.prop(context.scene.dotsculpt, 'look_size'); mine = ('game','brief','guide','widths','sizes','style','clips','reconstruct','adopt','publish','clay', 'quick', 'full', 'check', 'look'); progress(l, context, mine); notes(l, context, {RUNS[k][0] for k in mine}); work = runner().work; have = [(f, t) for f, t in SHEETS if os.path.exists(os.path.join(work, f))]
        if have: c = l.column(align=True); c.label(text='Compare pictures'); g = c.grid_flow(row_major=True, columns=3, even_columns=True, align=True); [setattr(g.operator('dotsculpt.picture', text=t), 'file', f) for f, t in have]
class CleanPanel(Ready, bpy.types.Panel):
    bl_idname = 'DOTSCULPT_PT_clean'; bl_label = 'Clean-up'
    def draw(s, context):
        l = s.layout; c = l.column(align=True); r = c.row(align=True); r.operator('dotsculpt.run', text='1 Clean').what = 'clean'; r.operator('dotsculpt.run', text='2 Prep + Bake').what = 'bake'; r = c.row(align=True); r.operator('dotsculpt.run', text='3 Paint').what = 'paint'; r.operator('dotsculpt.run', text='4 Rig').what = 'rig'; r = c.row(align=True); r.scale_y = 1.3; r.operator('dotsculpt.run', text='All in one go', icon='ARMATURE_DATA').what = 'all'; l.prop(context.scene.dotsculpt, 'afresh'); mine = ('clean', 'bake', 'paint', 'rig', 'all'); progress(l, context, mine); notes(l, context, {RUNS[k][0] for k in mine})

CLASSES = [DotPart, DotScene, New, Open, Show, Save, Add, AddPoint, Pick, Mark, Run, Cancel, Picture, CharacterPanel, DotsPanel, BuildPanel, PartPanel, MarksPanel, CleanPanel]
def register():
    for c in CLASSES: bpy.utils.register_class(c)
    bpy.types.Object.dotsculpt = PointerProperty(type=DotPart); bpy.types.Scene.dotsculpt = PointerProperty(type=DotScene)
def unregister():
    global JOB
    if JOB: JOB.cancel(); JOB = None
    if bpy.app.timers.is_registered(follow): bpy.app.timers.unregister(follow)
    del bpy.types.Object.dotsculpt, bpy.types.Scene.dotsculpt
    for c in reversed(CLASSES): bpy.utils.unregister_class(c)
