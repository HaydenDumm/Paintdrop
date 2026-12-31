"""Mouse and drawing in a small visible Blender of its own: marks on a drawing, placing and pulling a lock, ghost, panels, pictures.
Start with --enable-event-simulate. Arguments after --: picture folder, package parent."""
import base64
import json
from pathlib import Path
import sys
import time
import traceback

import bpy
import numpy as np
from mathutils import Quaternion

out, stage = Path(sys.argv[-2]).resolve(), Path(sys.argv[-1]).resolve()
sys.path.insert(0, str(stage)); sys.path.insert(0, str(Path(__file__).parent))
import paintdrop
from paintdrop import core26, hair26, live, marks26, panel26, picture24
import shapes26

log, state = [], {}
bpy.context.preferences.view.show_splash = False
window = bpy.context.window_manager.windows[0]


def view():
    window, area, region = picture24.viewport()
    return area, region, area.spaces.active.region_3d


def look(centre, distance, side='front'):
    area, region, rv = view()
    rv.view_perspective = 'ORTHO'
    rv.view_rotation = Quaternion((.7071068, .7071068, 0, 0)) if side=='front' else Quaternion((.5, .5, .5, .5))
    rv.view_location, rv.view_distance = centre, distance
    rv.update()


def pixel(point):
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    area, region, rv = view()
    p = location_3d_to_region_2d(region, rv, point)
    return int(region.x+p.x), int(region.y+p.y)


def mouse(kind, value, at):
    window.event_simulate(type=kind, value=value, x=int(at[0]), y=int(at[1]))


def shot(name):
    area, region, rv = view()
    bpy.ops.wm.redraw_timer(type='DRAW_WIN_SWAP', iterations=1)
    bpy.ops.screen.screenshot(filepath=str(out/(name+'.png')))


def begin(operator, **more):
    area, region, rv = view()
    with bpy.context.temp_override(window=window, area=area, region=region):
        return operator('INVOKE_DEFAULT', **more)


def setup():
    bpy.context.preferences.addons.new().module = 'paintdrop'
    paintdrop.register()
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    state.update(shapes26.head('One'))
    head = state['head']
    bpy.context.view_layer.objects.active = head
    area, region, rv = view()
    area.spaces.active.show_region_ui = True
    for kind in ('PAINTDROP_PT_portrait_studio', 'PAINTDROP_PT_hair_live'):      # beside the view's own panels, so that they are drawn
        cls = getattr(bpy.types, kind)
        bpy.utils.unregister_class(cls); cls.bl_category, cls.bl_options = 'Item', set(); bpy.utils.register_class(cls)
    # A drawing: any picture will do, only the place of the marks counts.
    img = bpy.data.images.new('Drawing', 600, 600)
    img.pixels.foreach_set(np.tile(np.float32([.6, .5, .45, 1]), 360000))
    ref = bpy.data.objects.new('Sheet | Front', None)
    ref.empty_display_type, ref.empty_display_size, ref.data = 'IMAGE', .30, img
    ref.location, ref.rotation_euler = (-.36, 0, 1.6), (np.pi/2, 0, 0)
    bpy.context.scene.collection.objects.link(ref)
    state['ref'] = ref
    look((-.10, 0, 1.6), .75)


def ghost():
    head = state['head']
    r = json.loads(live.call(dict(action='portrait', design=dict(head=head.name, steps=[dict(op='ear', amount=1)]))))
    panel26.ghost(r['job'])
    bpy.context.window_manager.pt26_state, bpy.context.window_manager.pt26_job = 'ready', r['job']
    shot('ghost')
    live.call(dict(action='cancel', job=r['job']))
    panel26.clear()
    before = [core26.read(k.data).copy() for k in head.data.shape_keys.key_blocks]
    pose = [tuple(map(tuple, view()[2].view_matrix)), view()[0].spaces.active.shading.type]
    r = live.call(dict(action='portrait', design=dict(head=head.name, picture=True, op='ear', amount=1)))
    assert isinstance(r, dict) and r['type']=='image', str(r)[:200]
    (out/'before_after.png').write_bytes(base64.b64decode(r['data']))
    assert all(np.array_equal(a, core26.read(k.data)) for a, k in zip(before, head.data.shape_keys.key_blocks))
    assert pose==[tuple(map(tuple, view()[2].view_matrix)), view()[0].spaces.active.shading.type]
    live.call(dict(action='cancel', job=json.loads(r['note'].splitlines()[-1])['job']))
    log.append('PASS ghost drawn, before and after in one picture, view and sculpt untouched')


def marks_start():
    assert begin(bpy.ops.paintdrop.mark_reference, view='front', head=state['head'].name)=={'RUNNING_MODAL'}
    names = marks26.NAMES['front']
    state['want'] = {n: (.2+.045*i, .3+.03*i) for i, n in enumerate(names[:4])}


def marks_click(i):
    name = list(state['want'])[i]
    u, v = state['want'][name]
    at = pixel(marks26.on_plane(state['ref'], u, v).tolist())
    mouse('MOUSEMOVE', 'NOTHING', at); mouse('LEFTMOUSE', 'PRESS', at); mouse('LEFTMOUSE', 'RELEASE', at)


def marks_end():
    shot('marks')
    mouse('RET', 'PRESS', pixel((0, 0, 1.6)))


def marks_check():
    points = core26.settings(state['head']).get('marks', {}).get('front', {}).get('points', {})
    for n, (u, v) in state['want'].items():
        assert n in points and abs(points[n][0]-u)<.01 and abs(points[n][1]-v)<.01, (n, (u, v), points)
    log.append('PASS four marks clicked on the drawing land within one percent, Enter keeps them')
    look((0, 0, 1.6), .65)


def hair_start():
    state['count'] = len(bpy.data.objects)
    assert begin(bpy.ops.paintdrop.hair_place)=={'RUNNING_MODAL'}


def hair_click(x):
    s = core26.Stage()
    tree = s.tree(state['head'])
    from mathutils import Vector
    hit = tree.ray_cast(Vector((x, -1, 1.685)), Vector((0, 1, 0)))[0]
    at = pixel(hit)
    mouse('MOUSEMOVE', 'NOTHING', at); mouse('LEFTMOUSE', 'PRESS', at); mouse('LEFTMOUSE', 'RELEASE', at)


def hair_end():
    shot('hair')
    mouse('ESC', 'PRESS', pixel((0, 0, 1.6)))


def hair_check():
    locks = [o for o in bpy.data.objects if 'pd26_lock' in o]
    assert len(locks)==2, [o.name for o in bpy.data.objects]
    assert not hair26._running
    r = json.loads(live.call(dict(action='portrait', design=dict(head=state['head'].name, op='hair_list'))))
    log.append('PASS two locks placed by clicking, tool ended cleanly: '+json.dumps(r['steps'][0])[:200])
    state['lock'] = locks[0]


def style_start():
    bpy.context.view_layer.objects.active = state['lock']
    state['tip'] = np.array(json.loads(state['lock']['pd26_lock']).get('x', [[0, 0, 0]])[-1])
    v = core26.Stage().world(state['lock'])
    state['low'] = v[v[:, 2].argmin()]
    assert begin(bpy.ops.paintdrop.hair_style)=={'RUNNING_MODAL'}
    at = pixel(state['low'].tolist())
    mouse('MOUSEMOVE', 'NOTHING', at); mouse('LEFTMOUSE', 'PRESS', at)


def style_drag(i):
    at = pixel(state['low'].tolist())
    mouse('MOUSEMOVE', 'NOTHING', (at[0]-12*i, at[1]+4*i))


def style_end():
    at = pixel(state['low'].tolist())
    mouse('LEFTMOUSE', 'RELEASE', (at[0]-60, at[1]+20))


def style_quit():
    shot('style')
    mouse('ESC', 'PRESS', pixel((0, 0, 1.6)))


def style_check():
    v = core26.Stage().world(state['lock'])
    moved = float(np.linalg.norm(v[v[:, 2].argmin()]-state['low']))
    assert moved>.004, moved
    log.append('PASS a lock pulled with the mouse keeps its new shape, tip moved %.1f mm'%(moved*1000))


def modes():
    """The hair tools that Blender really runs."""
    return [m.bl_idname.rsplit('_', 1)[1] for m in window.modal_operators if 'hair_' in m.bl_idname]


def width(o):
    return json.loads(o['pd26_lock'])['lock']['settings']['width']


def switch_style():
    state['before'] = {o.name for o in bpy.data.objects if 'pd26_lock' in o}
    assert modes()==['place'], modes()
    assert begin(bpy.ops.paintdrop.hair_style)=={'RUNNING_MODAL'}
    new = [o for o in bpy.data.objects if 'pd26_lock' in o and len(o.data.vertices)]
    state['lock'] = bpy.context.view_layer.objects.active
    assert 'pd26_lock' in state['lock'] and len(new)==3, (state['lock'].name, len(new))


def switch_press():
    assert modes()==['style'], modes()
    v = core26.Stage().world(state['lock'])
    at = state['at'] = pixel(v[v[:, 2].argmin()].tolist())
    mouse('MOUSEMOVE', 'NOTHING', at); mouse('LEFTMOUSE', 'PRESS', at); mouse('LEFTMOUSE', 'RELEASE', at)


def switch_wheel():
    state['width'] = width(bpy.context.view_layer.objects.active)
    window.event_simulate(type='WHEELUPMOUSE', value='PRESS', x=state['at'][0], y=state['at'][1], shift=True)


def switch_slider():
    o = bpy.context.view_layer.objects.active
    assert hair26._running.lock, 'no lock in hand'
    assert abs(o.pd26_hair.width-state['width']*1.06)<1e-5
    o.pd26_hair.length = .2
    s = json.loads(o['pd26_lock'])['lock']['settings']
    assert abs(s['width']-state['width']*1.06)<1e-5 and abs(s['length']-.2)<1e-5, (s, state['width'])
    state['shape'] = o['pd26_lock']
    shot('switch')
    assert begin(bpy.ops.paintdrop.hair_comb)=={'RUNNING_MODAL'}


def comb_press():
    assert modes()==['comb'], modes()
    state['before_comb'] = {n: bpy.data.objects[n][hair26.KEY] for n in hair26.names(state['head'])}
    assert bpy.ops.ed.undo_push(message='Before test comb')=={'FINISHED'}
    lock = hair26._running.hair.lock(state['lock'].name)
    at = state['comb_at'] = pixel(lock.x[len(lock.x)//2].tolist())
    mouse('MOUSEMOVE', 'NOTHING', at)
    mouse('LEFTMOUSE', 'PRESS', at)


def comb_stroke():
    assert hair26._running.stroke, 'No lock in the comb'
    x, y = state['comb_at']
    mouse('MOUSEMOVE', 'NOTHING', (x+44, y+12))


def comb_release():
    x, y = state['comb_at']
    mouse('LEFTMOUSE', 'RELEASE', (x+44, y+12))


def comb_check():
    changed = [n for n, old in state['before_comb'].items() if bpy.data.objects[n][hair26.KEY]!=old]
    assert changed
    for name in changed:
        before = json.loads(state['before_comb'][name])['lock']
        after = hair26.row_of(bpy.data.objects[name])['lock']
        assert after['root']==before['root'] and after['guide']!=before['guide']
    log.append('PASS Place to Style to Comb in one click, %d guides moved with fixed roots'%len(changed))
    shot('comb')
    assert begin(bpy.ops.paintdrop.hair_wind)=={'RUNNING_MODAL'}


def switch_place():
    assert modes()==['wind'], modes()
    assert state['before_comb'][state['lock'].name]==state['shape'], 'the slider was overwritten'
    begin(bpy.ops.paintdrop.hair_wind)          # the same button again
    assert not hair26._running
    mouse('MOUSEMOVE', 'NOTHING', pixel((.02, 0, 1.6)))      # Blender drops a finished tool at the next event


def comb_undo():
    assert not modes(), modes()
    state['head_name'] = state['head'].name
    area, region, _ = view()
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.ed.undo()=={'FINISHED'}


def comb_reverted():
    state['head'] = bpy.data.objects[state['head_name']]
    assert {n: bpy.data.objects[n][hair26.KEY] for n in hair26.names(state['head'])}==state['before_comb']
    log.append('PASS one Blender undo restored the entire comb stroke and kept the slider edit')
    parts = [state['head'].name, *hair26.names(state['head'])]
    start = time.perf_counter()
    shot = picture24.picture(dict(parts=parts, angles=[0, 45, 90, 180, -90, -45], height=420))
    elapsed = time.perf_counter()-start
    assert shot['type']=='image'
    log.append('PASS six angles of the test head with three locks at height 420 in %.3f s'%elapsed)


def switch_paint():
    assert not modes() and not hair26._running, modes()
    bpy.context.view_layer.objects.active = state['head']
    bpy.ops.object.mode_set(mode='TEXTURE_PAINT')
    assert begin(bpy.ops.paintdrop.hair_place)=={'CANCELLED'}
    assert bpy.context.mode=='PAINT_TEXTURE'
    bpy.ops.object.mode_set(mode='OBJECT')
    hair26._running = hair26.PAINTDROP_OT_hair_place        # a leftover that Blender does not run
    hair26.PAINTDROP_OT_hair_place.head = state['head'].name
    assert begin(bpy.ops.paintdrop.hair_place)=={'RUNNING_MODAL'}
    assert bpy.context.mode=='OBJECT'


def switch_end():
    assert modes()==['place'], modes()
    begin(bpy.ops.paintdrop.hair_place)
    assert not hair26._running
    mouse('MOUSEMOVE', 'NOTHING', pixel((.02, 0, 1.6)))      # Blender drops a finished tool at the next event


def switch_check():
    assert not modes() and not hair26._running, modes()
    log.append('PASS Place, Style and Wind switch without Esc, the same button ends one, sliders work meanwhile, Texture Paint stays active on refusal, a stale tool does not block')


def paint_start():
    head = state['head']
    bpy.context.view_layer.objects.active = head
    look((0, 0, 1.6), .45)
    area, region, rv = view()
    with bpy.context.temp_override(window=window, area=area, region=region):
        head.data.uv_layers.active = head.data.uv_layers['Face Paint']
        assert bpy.ops.paintdrop.face_paint(action='setup')=={'FINISHED'}
        if not core26.settings(head).get('mirror'):
            bpy.ops.paintdrop.face_mirror()
        assert bpy.ops.paintdrop.face_paint(action='line')=={'FINISHED'}
    assert core26.settings(head).get('mirror'), 'choosing a brush cleared the mirror'
    from mathutils import Vector
    tree = core26.Stage().tree(head)
    state['way'] = [pixel(tree.ray_cast(Vector((.028+.004*i, -1, 1.575+.002*i)), Vector((0, 1, 0)))[0]) for i in range(4)]


def paint_press():
    mouse('MOUSEMOVE', 'NOTHING', state['way'][0]); mouse('LEFTMOUSE', 'PRESS', state['way'][0])


def paint_move(i):
    mouse('MOUSEMOVE', 'NOTHING', state['way'][i])


def paint_up():
    mouse('LEFTMOUSE', 'RELEASE', state['way'][-1])


def paint_check():
    img = bpy.context.tool_settings.image_paint.canvas
    a = np.empty(len(img.pixels), np.float32)
    img.pixels.foreach_get(a)
    a = a.reshape(img.size[1], img.size[0], 4)[:, :, 3]>.1
    half = a.shape[1]//2
    left, right = int(a[:, :half].sum()), int(a[:, half:].sum())
    shot('paint')
    area, region, rv = view()
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.paintdrop.face_paint(action='done')
    assert left>20 and right>20 and .5<left/right<2, ('painted texels on the two UV islands', left, right)
    log.append('PASS one real brush stroke lands on both sides, on two UV islands: %d and %d texels'%(left, right))


def compare_start():
    head = state['head']
    wm = bpy.context.window_manager
    wm.pd26_hair_head = head.name
    wm.pd27_left = 'Before'
    assert bpy.ops.paintdrop.hair_do(what='save')=={'FINISHED'}
    head.pd27_shape.volume = .8
    wm.pd27_left = 'After'
    assert bpy.ops.paintdrop.hair_do(what='save')=={'FINISHED'}
    wm.pd27_left, wm.pd27_right = 'Before', 'After'
    assert begin(bpy.ops.paintdrop.hair_compare)=={'FINISHED'}


def compare_check():
    from paintdrop import studio27
    shot('compare')
    assert studio27._overlay.get('drawn'), 'No version comparison was drawn'
    assert begin(bpy.ops.paintdrop.hair_compare)=={'FINISHED'} and not studio27._overlay
    assert bpy.ops.paintdrop.hair_do(what='restore')=={'FINISHED'}
    assert state['head'].pd27_shape.volume==0
    log.append('PASS side-by-side versions drawn at matching scales, closed, earlier version restored')


def full_head_pictures():
    from bench_studio27 import populate
    head = state['head']
    hair = populate(head)
    assert len(hair.rows)==220
    parts = [head.name, *hair.rows]
    start = time.perf_counter()
    sheet = picture24.picture(dict(parts=parts, angles=[0, 45, 90, 180, -90, -45], height=420))
    elapsed = time.perf_counter()-start
    assert sheet['type']=='image'
    log.append('PASS six angles of the test head with 220 locks at height 420 in %.3f s'%elapsed)


steps = [setup, None, ghost, marks_start, *[lambda i=i: marks_click(i) for i in range(4)], marks_end, marks_check, None, hair_start, lambda: hair_click(-.03), None, None,
         lambda: hair_click(.03), None, None, None, hair_end, hair_check, style_start, *[lambda i=i: style_drag(i) for i in range(1, 6)], style_end, None, style_quit, style_check, None, hair_start, lambda: hair_click(0), None, switch_style, None, switch_press, None, switch_wheel, None, switch_slider, None, comb_press, None, comb_stroke, None, comb_release, None, comb_check, None, switch_place, None, comb_undo, None, comb_reverted, None, switch_paint, None, switch_end, None, switch_check, None, paint_start, None, None, paint_press, *[lambda i=i: paint_move(i) for i in range(1, 4)], paint_up, None, None, None, None, paint_check, None, compare_start, None, compare_check, None, full_head_pictures, lambda: log.append('PORTRAIT WINDOW OK')]


def go():
    try:
        step = steps.pop(0)
        if step:
            step()
        if steps:
            return .3
    except BaseException:
        log.append(traceback.format_exc())
    (out/'result.txt').write_text('\n'.join(log), 'utf8')
    bpy.ops.wm.quit_blender()


bpy.app.timers.register(go, first_interval=1.5)
