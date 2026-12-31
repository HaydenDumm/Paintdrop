"""Hair Studio. Edit a whole silhouette, a region or the loose locks, and keep named versions on the head."""
import base64
import json
import zlib

import bpy
import numpy as np
from bpy.props import FloatProperty, PointerProperty, StringProperty

from . import core26, hair26, strand26

SHAPE = dict(volume='Volume', round_bottom='Round the bottom', tuck_ears='Tuck behind ears', frame_face='Frame the face')
REGIONS = ('bangs', 'sides', 'back', 'crown', 'fillers')
VERSION = 'pd27_version_'
SHAPE_KEY = 'pd27_shape'


def property_of(hair, key):
    return getattr(hair, 'properties', {}).get(key, hair.scalp.head.get(key))


def write_property(hair, stage, key, value):
    """Keep pending snapshots on the same stage as the guides. Never keep Blender pointers across undo."""
    head = hair.scalp.head.name
    old = property_of(hair, key)
    if old==value:
        return
    hair.__dict__.setdefault('properties', {})[key] = value

    def write(expected, new, undo=False):
        o = bpy.data.objects[head]
        if o.get(key)!=expected:
            if undo:
                return
            raise ValueError('The hairstyle changed since the preview. Try again')
        if new is None:
            del o[key]
        else:
            o[key] = new
    stage.also(lambda: write(old, value), lambda: write(value, old, True))


def group_of(hair, name):
    row, s = hair.rows[name], hair.scalp
    if row.get('cover') or row.get('filler'):
        return 'fillers'
    if row.get('temple'):
        return 'sides'
    if row.get('region') in REGIONS:
        return row['region']
    root = hair26.turn(s.m, row['lock']['root'])
    x, y, z = np.array([s.right, s.face, s.up])@(root-s.centre)/s.radius
    if z>.65 and abs(x)<.46 and abs(y)<.42:
        return 'crown'
    if row['preset']=='bangs' or (y>.48 and abs(x)<.52):
        return 'bangs'
    if row['preset'] in ('back sheet', 'ponytail', 'braid') or y<-.4:
        return 'back'
    return 'sides'


def group(hair, region):
    if region not in REGIONS:
        raise ValueError('Regions: '+', '.join(REGIONS))
    return [n for n in hair.rows if group_of(hair, n)==region]


def hair_group(d, stage):
    """List a region or edit its unfrozen members. Selection on the model is local to the panel."""
    hair = hair26.studio(d, stage)
    names = group(hair, d.get('region'))
    free = [n for n in names if not hair.rows[n]['lock'].get('frozen')]
    report = dict(region=d['region'], count=len(names), frozen=len(names)-len(free), locks=[hair.rows[n]['n'] for n in names])
    if d.get('settings'):
        for name in free:
            lock = hair.lock(name)
            hair26.change(hair, name, lock, d['settings'])
            hair.keep(name, lock, dirty=True)
        report['changed'] = len(hair.commit(stage))
    return report


def hair_settle(d, stage):
    """A clean lock costs no simulation step and gets no new mesh."""
    hair = hair26.studio(d, stage)
    chosen = hair.pick(d.get('locks'))
    changed = [n for n in chosen if hair.rows[n].get('dirty') and not hair.rows[n]['lock'].get('frozen')]
    hair26.again(hair, changed, min(max(float(d.get('seconds', 1.5)), .1), 6.))
    hair.commit(stage)
    return dict(settled=len(changed), skipped=len(chosen)-len(changed), locks=[hair.rows[n]['n'] for n in changed])


def ears(s):
    """Top of each ear in head axes, relative to the cranium. A stylised head may have no distinct ears."""
    from .check27 import ear_points
    tips = {}
    points = ear_points(s)
    for side in (-1, 1):
        ear = points.get(side)
        if ear is None or not len(ear):
            tips[side] = np.array([side, -.05, -.12])
        else:
            x, y, z = np.array([s.right, s.face, s.up])@(ear-s.centre).T/s.radius
            tips[side] = np.array([side*np.max(side*x), np.median(y), np.max(z)])
    return tips


def hair_temple(d, stage):
    """A fan of tapered locks from just above the outer brow towards the ear."""
    hair = hair26.studio(d, stage)
    s, made = hair.scalp, []
    count = int(d.get('count', 4))
    sides = {'left': (-1,), 'right': (1,), 'both': (-1, 1)}.get(d.get('side', 'both'))
    if sides is None or not 1<=count<=16:
        raise ValueError('Choose left, right or both, and a count from 1 to 16 per side')
    tips = ears(s)
    roots = {n: hair.lock(n).root for n in hair.rows}
    t = np.linspace(0, 1, 16)[:, None]
    for side in sides:
        ex, ey, ez = tips[side]
        for i in range(count):
            f = (i+.5)/count
            wave = np.sin(i*2.4+side*.8)
            root, normal = s.at(side*(.46+.37*f), -.025-.08*f)
            a = (root-s.centre)/s.radius
            end = ex*s.right+(ey+.1-.33*f+.055*wave)*s.face+(ez+.14-.19*f+.035*wave)*s.up
            bow = (.09+.07*f)*side*s.right+.08*s.up
            curve = s.centre+s.radius*(a*(1-t)+end*t+4*t*(1-t)*bow)
            settings = hair26.options('side lock', dict(width=s.radius*(.085+.018*wave), thickness=s.radius*.035,
                tip=.55, taper=.72, bulb=.65, stiffness=.94, lift=.06, wave=0, points=len(t)))
            settings['length'] = float(np.linalg.norm(np.diff(curve, axis=0), axis=1).sum())
            curve = s.solid.push(curve, strand26.clearance(settings, len(t)))
            curve[0] = root
            settings['length'] = float(np.linalg.norm(np.diff(curve, axis=0), axis=1).sum())
            lock = strand26.Lock(root, normal, curve, settings=settings)
            name, number = hair.new_name()
            near = hair.rows[min(roots, key=lambda n: np.linalg.norm(roots[n]-root))] if roots else {}
            source = {} if d.get('material') else hair26.worn(near)
            hair.keep(name, lock, n=number, preset='side lock', keep_clear=[], temple=True, dirty=True,
                      material=d.get('material') or near.get('material'), **source)
            made.append(name)
    hair.commit(stage)
    return dict(added=len(made), locks=[hair.rows[n]['n'] for n in made],
                deepest_mm=round(max(hair26.deepest(hair, n) for n in made), 2))


def sculpt(s, lock, values, tips):
    """Displacements in posed head axes, eased to zero at the roots and projected out of the skin."""
    axes = np.array([s.right, s.face, s.up])
    side = 1 if (lock.root-s.centre)@s.right>=0 else -1
    t = np.linspace(0, 1, len(lock.x))
    ramp = strand26.smooth(t*2.7)
    def moved(points):
        q = (points-s.centre)@axes.T/s.radius
        x, y, z = q.T
        flank = strand26.smooth((np.abs(x)-.34)*2)
        delta = strand26.unit(np.c_[x, y, np.maximum(z, 0)])*.23*values.get('volume', 0)
        bottom = strand26.smooth((t-.48)/.52)*strand26.smooth((.15-z)*1.4)
        delta[:, 0] -= x*.28*bottom*values.get('round_bottom', 0)
        delta[:, 2] += np.abs(x)*.15*bottom*values.get('round_bottom', 0)
        frame = flank*strand26.smooth((y+.12)*2.3)*strand26.smooth((.5-z)*1.7)*values.get('frame_face', 0)
        delta[:, 0] -= x*.17*frame
        delta[:, 1] += .19*frame
        if tips:
            _, ey, ez = tips[side]
            tuck = flank*strand26.smooth((y-ey+.55)*2)*strand26.smooth((ez+.55-z)*2)*values['tuck_ears']
            delta[:, 1] -= np.clip(y-ey+.36, 0, .87)*tuck
            delta[:, 2] += .15*np.exp(-((z-ez)/.42)**2)*tuck
        if np.abs(delta).max()<1e-8:
            return points
        new = points+s.radius*(delta*ramp[:, None])@axes
        new[1:] = s.solid.push(new[1:], strand26.clearance(lock.settings, len(t))[1:])
        for i in lock.pins:
            new[i] = points[i]
        return new
    lock.guide, lock.x = moved(lock.guide), moved(lock.x)


def hair_shape(d, stage):
    hair = hair26.studio(d, stage)
    values = {} if d.get('reset') else json.loads(property_of(hair, SHAPE_KEY) or '{}')
    for k in SHAPE:
        if k in d:
            value = float(d[k])
            if not -1<=value<=1:
                raise ValueError(k+' must be between -1 and 1')
            if value:
                values[k] = value
            else:
                values.pop(k, None)
    tips = ears(hair.scalp) if values.get('tuck_ears') else None
    far = 0.
    for name, row in list(hair.rows.items()):
        if row['lock'].get('frozen'):
            continue
        base = row.get('shape_base')
        if not values and base is None:
            continue
        old = hair.lock(name)
        if base is None:
            base = dict(guide=row['lock']['guide'], x=row['lock']['x'], dirty=row.get('dirty'))
        lock = hair26.carried(strand26.Lock.from_dict(dict(row['lock'], guide=base['guide'], x=base['x'])), hair.scalp.m)
        if values:
            sculpt(hair.scalp, lock, values, tips)
        move = float(np.linalg.norm(lock.x-old.x, axis=1).max())
        far = max(far, move)
        if move<1e-8 and not row.get('shape_base') and np.allclose(lock.guide, old.guide):
            continue
        hair.keep(name, lock, shape_base=base, dirty=True)
        if not values:
            new = hair.rows[name]
            new.pop('shape_base')
            new['lock'].update(guide=base['guide'], x=base['x'])
            if base['dirty'] is None:
                new.pop('dirty', None)
            else:
                new['dirty'] = base['dirty']
    changed = hair.commit(stage)
    write_property(hair, stage, SHAPE_KEY, json.dumps(values) if values else None)
    return dict(changed=len(changed), max_mm=round(far*1000, 2), shape=values)


def version_key(name):
    if not isinstance(name, str) or not name.strip() or len(name.strip().encode())>48:
        raise ValueError('Give the version a name of up to 48 bytes')
    return VERSION+name.strip()


def version(hair, name):
    value = property_of(hair, version_key(name))
    if value is None:
        raise ValueError('No hair version named %r'%name)
    return json.loads(zlib.decompress(base64.b64decode(value)))


def hair_versions(d, stage):
    hair = hair26.studio(d, stage)
    keys = set(hair.scalp.head.keys())|set(getattr(hair, 'properties', {}))
    return dict(versions=sorted(k[len(VERSION):] for k in keys if k.startswith(VERSION)))


def hair_save(d, stage):
    hair = hair26.studio(d, stage)
    key = version_key(d.get('name'))
    if property_of(hair, key) and not d.get('overwrite'):
        raise ValueError('That name is taken. Choose another or set overwrite=true')
    snapshot = dict(rows=hair.rows, shape=property_of(hair, SHAPE_KEY))
    value = base64.b64encode(zlib.compress(json.dumps(snapshot, separators=(',', ':')).encode())).decode()
    write_property(hair, stage, key, value)
    return dict(saved=d['name'], locks=len(hair.rows))


def hair_restore(d, stage):
    hair = hair26.studio(d, stage)
    saved = version(hair, d.get('name'))
    reassigned = 0
    for name, row in saved['rows'].items():
        o = bpy.data.objects.get(name)
        if o and (hair26.KEY not in o or hair26.row_of(o)['head']!=hair.scalp.head.name):
            raise ValueError('An unrelated object uses the saved name '+name)
        # Versions own guides, not texture pixels. Repainting may have replaced the atlas.
        current = hair.rows.get(name, {})
        material = row.get('material')
        if not material:
            continue
        m = bpy.data.materials.get(material)
        if not m:
            row['material'] = current.get('material') if current.get('material') in bpy.data.materials.keys() else None
            row.pop('strip', None)
            row.update(hair26.worn(current) if row['material'] else {})
            reassigned += 1
        elif 'pd_strips' in m and 'strip' in row:
            size = json.loads(m['pd_strips'])['count']
            cell = current.get('strip', row['strip']) if current.get('material')==material else row['strip']
            cell = max(0, min(cell, size-1))
            reassigned += int(row['strip']!=cell)
            row['strip'] = cell
    for name in list(hair.rows):
        hair.drop(name)
    for name, row in saved['rows'].items():
        hair.was.setdefault(name, None)
        hair.rows[name] = dict(row, head=hair.scalp.head.name)
    changed = hair.commit(stage)
    write_property(hair, stage, SHAPE_KEY, saved['shape'])
    return dict(restored=d['name'], locks=len(hair.rows), changed=len(changed), paint_reassigned=reassigned)


def hair_compare(d, stage):
    hair = hair26.studio(d, stage)
    def metrics(key, rows):
        points = [hair26.turn(hair.scalp.m, row['lock']['x']) for row in rows.values()]
        span = np.ptp(np.concatenate(points)@hair.scalp.right)*1000 if points else 0
        return dict(name=d[key], locks=len(rows), guide_span_mm=round(float(span), 2))
    a, b = (version(hair, d.get(k))['rows'] for k in ('left', 'right'))
    return dict(left=metrics('left', a), right=metrics('right', b), changed=sum(a.get(n)!=b.get(n) for n in a.keys()|b.keys()))


OPS = dict(hair_group=hair_group, hair_shape=hair_shape, hair_settle=hair_settle, hair_temple=hair_temple,
           hair_save=hair_save, hair_restore=hair_restore, hair_compare=hair_compare, hair_versions=hair_versions)
READS = {'hair_versions', 'hair_compare'}


# ---------------------------------------------------------------- panel

_overlay = {}


@bpy.app.handlers.persistent
def close_compare(*args):
    if _overlay:
        bpy.types.SpaceView3D.draw_handler_remove(_overlay.pop('handle'), 'WINDOW')
        _overlay.clear()
        for area in bpy.context.screen.areas if bpy.context.screen else ():
            if area.type=='VIEW_3D':
                area.tag_redraw()


def compare_view(context, hair, left, right):
    """Two front views at one scale, in the viewport only. The artist's scene and camera stay put."""
    import blf
    import gpu
    from gpu_extras.batch import batch_for_shader
    close_compare()
    s = hair.scalp
    panels = []
    for key in (left, right):
        vertices, faces, start = [s.v], [s.t], len(s.v)
        for row in version(hair, key)['rows'].values():
            lock = hair26.carried(strand26.Lock.from_dict(row['lock']), s.m)
            b = strand26.build(lock, s.solid)
            vertices.append(b['verts'])
            faces.append(b['tris']+start)
            start += len(b['verts'])
        tri = (np.concatenate(vertices)[np.concatenate(faces)]-s.centre)@np.array([s.right, s.up, s.face]).T
        normal = strand26.unit(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]))
        light = .4+.6*np.abs(normal@hair26.unit([-.45, .6, .68]))
        color = np.tile([.3, .52, .74, 1.], (len(tri), 1))
        color[:len(s.t)] = [.84, .68, .54, 1.]
        color[:, :3] *= light[:, None]
        order = np.argsort(tri[:, :, 2].mean(1))
        panels.append((tri[order, :, :2].reshape(-1, 2), np.repeat(color[order], 3, 0)))
    points = np.concatenate([xy for xy, _ in panels])
    low, high = points.min(0), points.max(0)
    area = context.area
    shader = gpu.shader.from_builtin('SMOOTH_COLOR')
    batches = []

    def draw():
        if bpy.context.area!=area:
            return
        width, height = bpy.context.region.width, bpy.context.region.height
        size = min(width*.35, height*.75)
        scale = size*.88/max(np.max(high-low), .001)
        if not batches or _overlay.get('size')!=(width, height):
            batches.clear()
            _overlay['size'] = width, height
            for i, (xy, color) in enumerate(panels):
                centre = np.array([(.19+i*.36)*width, height*.5])
                background = centre+size*np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, -.5], [.5, .5], [-.5, .5]])
                coords = np.concatenate([background, centre+(xy-(low+high)/2)*scale])
                coords = np.c_[coords, np.zeros(len(coords))].astype(np.float32)
                colors = np.concatenate([np.tile([.08, .09, .1, 1.], (6, 1)), color])
                batches.append(batch_for_shader(shader, 'TRIS', dict(pos=coords, color=colors.astype(np.float32))))
        for i, batch in enumerate(batches):
            batch.draw(shader)
            blf.size(0, 16)
            blf.position(0, (.19+i*.36)*width-size*.5, height*.5+size*.5+8, 0)
            blf.color(0, 1, 1, 1, 1)
            blf.draw(0, (left, right)[i])
        _overlay['drawn'] = True
    _overlay['handle'] = bpy.types.SpaceView3D.draw_handler_add(draw, (), 'WINDOW', 'POST_PIXEL')
    area.tag_redraw()


class PAINTDROP_OT_hair_compare(bpy.types.Operator):
    bl_idname = 'paintdrop.hair_compare'
    bl_label = 'Compare versions'
    bl_description = 'Two front views at matching scale. Click again to close'

    def execute(self, context):
        if _overlay:
            close_compare()
        else:
            wm = context.window_manager
            try:
                hair = hair26.live_hair(hair26.find_head(context))
                compare_view(context, hair, wm.pd27_left, wm.pd27_right)
            except ValueError as exc:
                self.report({'ERROR'}, str(exc))
                return {'CANCELLED'}
        return {'FINISHED'}


class PAINTDROP_OT_hair_group(hair26.Buttons, bpy.types.Operator):
    bl_idname = 'paintdrop.hair_group'
    bl_label = 'Select region'
    bl_description = 'Select all locks in this region. Sliders edit every selected loose lock'
    region: StringProperty()

    def go(self, context):
        h = hair26.live_hair(hair26.find_head(context))
        visible = {o.name for o in context.visible_objects}
        selected = [n for n in group(h, self.region) if n in visible]
        if not selected:
            raise ValueError('No visible locks in '+self.region)
        selected.sort(key=lambda n: bool(h.rows[n]['lock'].get('frozen')))
        hair26.show(selected[0])
        for n in selected[1:]:
            bpy.data.objects[n].select_set(True)


def button_args(what, wm):
    if what=='reset':
        return hair_shape, dict(reset=True)
    if what in ('save', 'restore'):
        return OPS['hair_'+what], dict(name=wm.pd27_left)
    if what=='temple':
        return hair_temple, dict(material=wm.pd26_hair_material or None)
    return hair_settle, {}


def shape_property(key, label):
    def get(self):
        return json.loads(self.id_data.get(SHAPE_KEY, '{}')).get(key, 0.)

    def set_value(self, value):
        if bpy.context.mode!='OBJECT':
            return
        with hair26.while_running():
            stage = core26.Stage()
            hair_shape(dict(head=self.id_data.name, **{key: value}), stage)
            for do, _ in stage.steps:
                do()
    return FloatProperty(name=label, min=-1, max=1, precision=2, get=get, set=set_value)


class PAINTDROP_PG_hair_shape(bpy.types.PropertyGroup):
    __annotations__ = {k: shape_property(k, label) for k, label in SHAPE.items()}


def draw(layout, context, button):
    wm = context.window_manager
    try:
        head = hair26.find_head(context)
    except ValueError:
        return
    col = layout.column(align=True)
    col.enabled = context.mode=='OBJECT'
    row = col.row(align=True)
    button(row, 'temple', 'Temple hair')
    button(row, 'settle', 'Settle changed')
    flow = col.grid_flow(columns=3, align=True)
    for name in REGIONS:
        flow.operator('paintdrop.hair_group', text=name.title()).region = name
    box = col.box()
    row = box.row(align=True)
    row.label(text='Whole head')
    button(row, 'reset', 'Reset')
    for key in SHAPE:
        box.prop(head.pd27_shape, key, slider=True)
    box = col.box()
    box.label(text='Versions')
    box.prop(wm, 'pd27_left')
    row = box.row(align=True)
    button(row, 'save', 'Save')
    button(row, 'restore', 'Restore')
    box.prop(wm, 'pd27_right')
    box.operator('paintdrop.hair_compare', text='Close comparison' if _overlay else 'Compare side by side', depress=bool(_overlay))


def search(self, context, text):
    try:
        head = hair26.find_head(context)
    except ValueError:
        return []
    return sorted(k[len(VERSION):] for k in head.keys() if k.startswith(VERSION))


CLASSES = (PAINTDROP_PG_hair_shape, PAINTDROP_OT_hair_group, PAINTDROP_OT_hair_compare)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Object.pd27_shape = PointerProperty(type=PAINTDROP_PG_hair_shape)
    bpy.types.WindowManager.pd27_left = StringProperty(name='Version', search=search)
    bpy.types.WindowManager.pd27_right = StringProperty(name='Compare to', search=search)
    bpy.app.handlers.load_pre.append(close_compare)


def unregister():
    close_compare()
    if close_compare in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(close_compare)
    del bpy.types.WindowManager.pd27_right
    del bpy.types.WindowManager.pd27_left
    del bpy.types.Object.pd27_shape
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
