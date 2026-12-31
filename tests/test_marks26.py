import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import boot26
import json

import bpy
import numpy as np
from mathutils import Euler, Matrix

import shapes26
from paintdrop import core26, marks26 as M

rng = np.random.default_rng(4)


def sheet(name, size, matrix, display=.4, offset=(-.5, -.5)):
    img = bpy.data.images.get(name) or bpy.data.images.new(name, *size)
    o = bpy.data.objects.new(name, None)
    o.empty_display_type = 'IMAGE'
    o.data, o.empty_display_size, o.empty_image_offset = img, display, offset
    bpy.context.scene.collection.objects.link(o)
    o.matrix_world = matrix
    bpy.context.view_layer.update()
    return o


# A click and the drawn mark meet in the same place, also on moved, turned, mirrored and negative sheets.
worst = 0
for i, scale in enumerate(((1, 1, 1), (2.5, .7, 1), (-1, 1, 1), (-1, -1, -1), (.3, -.3, .3))):
    m = Matrix.Translation(rng.normal(size=3))@Euler(rng.uniform(-3, 3, 3)).to_matrix().to_4x4()@Matrix.Diagonal((*scale, 1))
    o = sheet('sheet %d'%i, ((640, 256), (128, 512))[i%2], m, .3+i, tuple(rng.uniform(-1, .3, 2)))
    for u, v in rng.uniform(.01, .99, (20, 2)):
        p = M.on_plane(o, u, v)
        start = p+rng.normal(size=3)*3
        h = M.hit(o, start, p-start)
        assert h, 'missed the sheet'
        worst = max(worst, abs(h[0]-u), abs(h[1]-v))
    c, du, dv = M.plane(o)
    n = np.cross(du, dv)
    assert M.hit(o, c-.1*du+n, -n) is None and M.hit(o, c+.5*du+.5*dv+n, n) is None
    # The left edge and the top edge of the picture itself, as Blender hangs it.
    w, k = o.data.size[0], o.empty_display_size/max(o.data.size)
    left_top = o.matrix_world@__import__('mathutils').Vector((o.empty_image_offset[0]*w*k, (o.empty_image_offset[1]+1)*o.data.size[1]*k, 0))
    assert np.allclose(c, left_top, atol=1e-5)
assert worst<2e-5, worst
print('PASS click and mark agree on every sheet, error %.1e'%worst)

A = shapes26.head('A', rig_at=(1.5, 0, 0), drop=.018)
head = A['head']
stage = core26.Stage()
found = M.find(stage, head)
need = {'chin', 'nose_tip', 'nose_base', 'lip_centre', 'mouth_l', 'mouth_r', 'eye_in_l', 'eye_in_r', 'eye_out_l', 'eye_out_r', 'pupil_l', 'pupil_r', 'jaw_l', 'jaw_r'}
print('found', sorted(found))
assert need<=set(found), need-set(found)
for side, eye in (('_r', A['eyes'][0]), ('_l', A['eyes'][1])):       # -Y looks at us: Eye.L of the fixture is at -X, her right
    c = stage.world(eye).mean(0)
    p = found['pupil'+side][1]
    assert np.linalg.norm(p-c-[0, -.016, 0])<.002, (side, p, c)
    assert abs(found['eye_in'+side][1][0]-1.5)<abs(p[0]-1.5)<abs(found['eye_out'+side][1][0]-1.5)
print('PASS landmarks')
parts = M.regions(stage, head)
assert set(parts)==set(core26.REGIONS)
for n, w in parts.items():
    assert len(w)==len(head.data.vertices) and w.min()>=0 and w.max()<=1.0001, n
for n, k in (('nose', 'nose_tip'), ('mouth', 'lip_centre'), ('eye_l', 'eye_in_l'), ('eye_r', 'eye_out_r'), ('chin', 'chin')):
    assert parts[n][found[k][0]]>.5, (n, parts[n][found[k][0]])
print('PASS regions')

# A drawing with a known camera gives that camera back, although the head stays upright.
face = M.Face(stage, head)
sheets = {}
truth = dict(front=(4., -9., 5.), profile=(-3., -6., 4.))
for view in ('front', 'profile'):
    turn = Euler((np.pi/2, 0, 0 if view=='front' else np.pi/2)).to_matrix().to_4x4()
    sheets[view] = sheet('drawing '+view, (800, 800), Matrix.Translation((1.5, -.5, 1.58))@turn)
def draw(view, change=None, values=None):
    cam = M.Camera(face, np.array([800., 800.]), 'front' if view=='front' else 'left', (*(values or truth[view]), 2500, 400, 420, 0))
    out = {}
    for n in M.NAMES[view]:
        k = face.named(n)
        if k:
            p = face.world(face.marks[k[0]])+(change or {}).get(n, 0)
            out[n] = (cam.project(p[None])[0]/800).tolist()
    return out
s = core26.Stage()
g = M.op_marks(dict(head=head.name, view='front', reference=sheets['front'].name), s)
assert set(g['unsure'])==set(g['points']) and len(g['points'])>=14
assert not core26.settings(head).get('marks'), 'a preview must not write'
s = core26.Stage()
for view in truth:
    r = M.op_marks(dict(head=head.name, view=view, reference=sheets[view].name, points=draw(view)), s)
    assert len(json.dumps(r))<900
    c = r['camera']
    assert np.allclose([c['yaw'], c['pitch'], c['roll']], truth[view], atol=1.2), (view, c)
    assert abs(c['mm_per_px']-.4)<.01 and c['error_px']<1.5, c
r = M.op_marks(dict(head=head.name, view='front', camera={'pitch': 2, 'mm_per_px': .5}), s)
assert r['camera']['pitch']==2 and r['camera']['mm_per_px']==.5, r
print('PASS cameras, corrections of the artist win')

# The profile wants the nose 2 mm further out: the front picture must not notice.
s = core26.Stage()
M.op_marks(dict(head=head.name, view='front', reference=sheets['front'].name, points=draw('front')), s)
M.op_marks(dict(head=head.name, view='profile', reference=sheets['profile'].name, points=draw('profile', {'nose_tip': np.array([0, -.003, 0])})), s)
cam = M.cameras(s, head)['front']
before = s.world(head)
r = M.op_match(dict(head=head.name, amount=1., max_mm=4), s)
after = s.world(head)
px = np.linalg.norm(cam.project(after)-cam.project(before), axis=1).max()*1024/(face.height*cam.scale)
out = before[found['nose_tip'][0]][1]-after[found['nose_tip'][0]][1]
print(json.dumps(r), 'front %.4f px, nose out %.2f mm'%(px, out*1000))
assert px<.3 and .0008<out<.004 and len(json.dumps(r))<1000
for k in s.blocks(head):
    a, b = core26.Stage(), s
    assert np.abs((b.coords(head, k)-b.coords(head))-(a.coords(head, k)-a.coords(head))).max()<1e-6, k
for e in A['eyes']:
    d = s.world(e)-core26.Stage().world(e)
    assert np.ptp(d, axis=0).max()<1e-6, 'an eye was bent'
print('PASS match keeps the front, the expressions and round eyes')

# Without protection the front moves the mouth corner, a locked region stays.
s = core26.Stage()
M.op_marks(dict(head=head.name, view='front', reference=sheets['front'].name, points=draw('front', {'mouth_l': np.array([.003, 0, .002]), 'nose_tip': np.array([0, 0, .003])})), s)
free, held = core26.Stage(), core26.Stage()
free.marks26 = held.marks26 = s.marks26
base = free.world(head)
r = M.op_match(dict(head=head.name, views=['front'], protect=None, amount=1.), free)
M.op_match(dict(head=head.name, views=['front'], protect=None, amount=1., locks=['nose']), held)
corner, nose = found['mouth_l'][0], found['nose_tip'][0]
assert (free.world(head)-base)[corner][0]>.0008, (free.world(head)-base)[corner]
assert np.linalg.norm((held.world(head)-base)[nose])<.35*np.linalg.norm((free.world(head)-base)[nose])
assert r['drift_px']['front']['mouth_l'][1]<r['drift_px']['front']['mouth_l'][0]
print('PASS front match and locks')

job = core26.finish(s, 'Marks')
assert core26.dispatch(dict(action='apply', job=job['job'], confirmed=True))['state']=='applied'
assert set(core26.settings(head)['marks'])=={'front'}
sheets['front'].location.x += 3
sheets['front'].scale = (2, 2, 2)
bpy.context.view_layer.update()
again = M.cameras(core26.Stage(), head)['front']
assert np.allclose(again.v, M.cameras(s, head)['front'].v)
core26.dispatch(dict(action='rollback', job=job['job']))
assert 'marks' not in core26.settings(head)
for bad in (dict(view='top'), dict(reference='nothing'), dict(reference=sheets['front'].name, points={'elbow': [0, 0]}), dict(reference=sheets['front'].name, points={'chin': [2, 0]})):
    try:
        M.op_marks(dict(head=head.name, **bad), core26.Stage())
    except ValueError:
        continue
    raise AssertionError(bad)
M.register()
assert hasattr(bpy.types, 'PAINTDROP_OT_mark_reference')
M.unregister()
print('PASS kept with the head, taken back, clear errors, operator registers')

# The marking operator, driven with made-up mouse events over a made-up view.
from types import SimpleNamespace as N
Op = M.PAINTDROP_OT_mark_reference
region = N(type='WINDOW', x=100, y=50, width=800, height=600)
view = Matrix.Translation((4.5, -3, 1.58))@Euler((np.pi/2, 0, 0)).to_matrix().to_4x4()
window = Matrix(((2.4, 0, 0, 0), (0, 3.2, 0, 0), (0, 0, -1.001, -.2), (0, 0, -1, 0)))
r3d = N(view_matrix=view.inverted(), window_matrix=window, perspective_matrix=window@view.inverted(), is_perspective=True, view_perspective='PERSP')
class Fake:
    pass
for n in ('words', 'tell', 'entry', 'fit', 'under', 'mouse', 'inside', 'grabbed', 'place', 'step', 'modal', 'end', 'cancel'):
    setattr(Fake, n, Op.__dict__[n])
me = Fake()
me.report = lambda *a: None
me.head, me.view, me.sheet, me.points, me.model, me.order, me.drag = head.name, 'front', '', {}, {}, [], None
me.region, me.r3d, me.area, me.next = region, r3d, N(regions=[region], tag_redraw=lambda: None), M.FRONT[0]
me.face = M.Face(core26.Stage(), head)
ctx = N(view_layer=bpy.context.view_layer, workspace=N(status_text_set=lambda t: None))
def at(u, v, kind, value):
    c = M.to_screen(region, r3d, M.on_plane(sheets['front'], u, v))
    return me.modal(ctx, N(type=kind, value=value, mouse_x=c.x+100, mouse_y=c.y+50))
for u, v in ((.6, .4), (.7, .4), (.4, .4)):
    assert at(u, v, 'LEFTMOUSE', 'PRESS')=={'RUNNING_MODAL'}
    at(u, v, 'LEFTMOUSE', 'RELEASE')
assert me.sheet==sheets['front'].name and me.next==M.FRONT[3] and np.allclose(me.points[M.FRONT[1]], [.7, .4, 1], atol=2e-3), me.points
at(.7, .4, 'LEFTMOUSE', 'PRESS'); at(.72, .42, 'MOUSEMOVE', 'NOTHING'); at(.72, .42, 'LEFTMOUSE', 'RELEASE')
assert np.allclose(me.points[M.FRONT[1]][:2], [.72, .42], atol=2e-3) and len(me.points)==3
at(.5, .5, 'BACK_SPACE', 'PRESS')
assert np.allclose(me.points[M.FRONT[1]][:2], [.7, .4], atol=2e-3)
at(.5, .5, 'BACK_SPACE', 'PRESS')
assert len(me.points)==2 and at(.5, .5, 'WHEELUPMOUSE', 'PRESS')=={'PASS_THROUGH'}
assert at(.5, .5, 'RET', 'PRESS')=={'FINISHED'} and set(core26.settings(head)['marks']['front']['points'])==set(M.FRONT[:2])
print('PASS clicking, dragging, taking back and keeping marks')
