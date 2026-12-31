"""Portrait Studio panel: choose what to correct, look at the ghost over the model, accept or cancel."""
import bpy
import gpu
import numpy as np
from bpy.props import BoolProperty, FloatProperty, PointerProperty, StringProperty
from gpu_extras.batch import batch_for_shader

from . import core26, layers27, studio26

LOCKS = ('nose', 'eyes', 'mouth', 'cheeks', 'jaw', 'chin', 'forehead', 'ears', 'teeth', 'gaze', 'complexion')
_ghost = {}


def head(context):
    wm = context.window_manager
    if wm.pt26_head:
        return wm.pt26_head
    o = context.active_object
    return o if o and o.type=='MESH' else None


def text(result):
    out = []
    for name, m in (result.get('moves') or {}).items():
        out.append('%s: %d points, up to %.2f mm'%(name[:30], m['points'], m['max_mm']))
    for step in result.get('steps', ()):
        for k, v in step.items():
            if k in ('op', 'more'):
                continue
            if isinstance(v, dict):
                v = ', '.join('%s %s'%(a, b) for a, b in list(v.items())[:4] if not isinstance(b, (dict, list)))
            elif isinstance(v, list):
                v = ', '.join(str(x) for x in v[:4] if not isinstance(x, (dict, list)))
            if v not in ('', None):
                out.append(('%s %s: %s'%(step['op'], k.replace('_', ' '), v))[:64])
    for k in ('reason', 'note'):
        if result.get(k):
            out.append(str(result[k])[:120])
    return out[:14] or [str(result.get('state', 'Done')).title()]


def ghost(job):
    """Moved triangles over the model, warm where much moves. Nothing in the scene changes."""
    clear()
    if not job:
        return
    stage = core26.Stage()
    batches = []
    shader = gpu.shader.from_builtin('SMOOTH_COLOR')
    for name, ids, points in core26.shown(job):
        o = core26.mesh(name)
        now = stage.world(o)
        delta = np.zeros_like(now)
        delta[ids] = points-stage.coords(o)[ids]
        m = stage.matrices(o)
        new = now+np.einsum('nij,nj->ni', m[:, :3, :3], delta)
        far = np.linalg.norm(new-now, axis=1)
        tri = core26.triangles(o)
        tri = tri[(far[tri]>1e-5).any(1)]
        if not len(tri):
            continue
        n = np.cross(new[tri[:, 1]]-new[tri[:, 0]], new[tri[:, 2]]-new[tri[:, 0]])
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
        t = np.clip(far/max(far.max(), 1e-6), 0, 1)
        shade = .45+.55*np.abs(n@np.array([.36, -.64, .68]))
        colour = np.empty((len(tri), 3, 4), np.float32)
        colour[:, :, :3] = (np.array([.35, .62, .95])*(1-t[tri])[:, :, None]+np.array([1., .55, .2])*t[tri][:, :, None])*shade[:, None, None]
        colour[:, :, 3] = .35+.5*t[tri]
        place = (new[tri]+n[:, None]*2e-4).reshape(-1, 3).astype(np.float32)
        batches.append(batch_for_shader(shader, 'TRIS', dict(pos=place, color=colour.reshape(-1, 4))))

    def draw():
        gpu.state.blend_set('ALPHA')
        gpu.state.depth_test_set('LESS_EQUAL')
        for b in batches:
            b.draw(shader)
        gpu.state.depth_test_set('NONE')
        gpu.state.blend_set('NONE')
    _ghost['handle'] = bpy.types.SpaceView3D.draw_handler_add(draw, (), 'WINDOW', 'POST_VIEW')
    redraw()


def clear():
    if _ghost.get('handle'):
        bpy.types.SpaceView3D.draw_handler_remove(_ghost.pop('handle'), 'WINDOW')
        redraw()


def redraw():
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas:
            if a.type=='VIEW_3D':
                a.tag_redraw()


class PAINTDROP_OT_portrait_studio(bpy.types.Operator):
    bl_idname = 'paintdrop.portrait_studio'
    bl_label = 'Portrait Studio'
    bl_description = 'Shows a preview over the model first. Nothing changes until you accept it'
    operation: StringProperty()

    def execute(self, context):
        wm, op = context.window_manager, self.operation
        try:
            if op in ('apply', 'cancel', 'rollback'):
                result = studio26.dispatch(dict(action=op, job=wm.pt26_job, confirmed=True))
                state = result['state']
                if state in ('applied', 'cancelled', 'reverted', 'failed'):
                    clear()
                    wm.pt26_state = state
                elif state=='conflict':
                    ghost(wm.pt26_job)
                if state in ('cancelled', 'reverted', 'failed'):
                    wm.pt26_job = ''
                wm.pt26_report = '\n'.join(text(result))
                return {'FINISHED'}
            o = head(context)
            if not o:
                raise ValueError('Choose the head first')
            for line in core26.brush_warnings(o) if op!='sync' else ():
                self.report({'INFO'}, line)
            d = dict(head=o.name, amount=wm.pt26_amount, protect='front' if wm.pt26_front else None)
            if op=='sync':
                if not wm.pt26_target or wm.pt26_target==o:
                    raise ValueError('Choose the other persona as target')
                d = dict(source=o.name, target=wm.pt26_target.name)
            elif op in studio26.READS:
                d = dict(head=o.name)
            result = studio26.dispatch(dict(action='portrait', design=dict(d, op=op)))
            wm.pt26_state = result['state']
            wm.pt26_job = result.get('job', '')
            wm.pt26_report = '\n'.join(text(result))
            ghost(result['job']) if result['state']=='ready' else clear()
        except Exception as exc:
            if wm.pt26_job and wm.pt26_job not in core26._jobs:
                clear()
                wm.pt26_job = wm.pt26_state = ''
            self.report({'ERROR'}, str(exc)[:180])
            return {'CANCELLED'}
        return {'FINISHED'}


class PAINTDROP_OT_portrait_lock(bpy.types.Operator):
    bl_idname = 'paintdrop.portrait_lock'
    bl_label = 'Lock'
    bl_description = 'A locked part of this head is never changed by Match, Ear, Lids or Persona sync'
    bl_options = {'UNDO'}
    feature: StringProperty()

    def execute(self, context):
        o = context.window_manager.pt26_target if context.window_manager.pt26_target and self.feature.startswith('>') else head(context)
        if not o:
            self.report({'ERROR'}, 'Choose the head first')
            return {'CANCELLED'}
        name = self.feature.lstrip('>')
        locks = core26.settings(o).get('locks', [])
        core26.settings(o, dict(locks=[x for x in locks if x!=name] if name in locks else sorted([*locks, name])))
        return {'FINISHED'}


class PAINTDROP_PT_portrait_studio(bpy.types.Panel):
    bl_label = 'Portrait Studio'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Paintdrop'

    def draw(self, context):
        layout, wm = self.layout, context.window_manager

        def button(row, op, label, icon='NONE'):
            row.operator('paintdrop.portrait_studio', text=label, icon=icon).operation = op
        layout.prop(wm, 'pt26_head', text='Head')
        o = head(context)
        if not o:
            layout.label(text='Choose a head', icon='INFO')
            return
        layers27.draw(layout, o)
        for line in core26.brush_warnings(o):
            layout.label(text=line[:60], icon='ERROR')
        col = layout.column(align=True)
        col.prop(wm, 'pt26_amount', slider=True)
        col.prop(wm, 'pt26_front')
        col = layout.column(align=True)
        row = col.row(align=True)
        for view, label in (('front', 'Mark front'), ('profile', 'Mark profile')):
            mark = row.operator('paintdrop.mark_reference', text=label, icon='CURVE_PATH')
            mark.view, mark.head = view, o.name
        button(col, 'match', 'Match the drawing', 'IMAGE_REFERENCE')
        row = col.row(align=True)
        button(row, 'ear', 'Ears')
        button(row, 'jaw', 'Jaw line (test)')
        row = col.row(align=True)
        button(row, 'lids', 'Eyelids')
        button(row, 'eyes_check', 'Check eyes')
        locks = core26.settings(o).get('locks', [])
        flow = layout.grid_flow(columns=3, align=True)
        for name in LOCKS:
            flow.operator('paintdrop.portrait_lock', text=name.title(), icon='LOCKED' if name in locks else 'UNLOCKED', depress=name in locks).feature = name
        box = layout.box()
        box.label(text='Persona sync', icon='MOD_MIRROR')
        box.prop(wm, 'pt26_target', text='To')
        button(box, 'sync', 'Preview persona sync')
        if wm.pt26_state=='ready':
            row = layout.row(align=True)
            row.scale_y = 1.3
            button(row, 'apply', 'Accept', 'CHECKMARK')
            button(row, 'cancel', 'Cancel', 'X')
        elif wm.pt26_state=='applied' and wm.pt26_job:
            button(layout, 'rollback', 'Take this change back', 'LOOP_BACK')
        for line in wm.pt26_report.splitlines():
            layout.label(text=line)


CLASSES = (PAINTDROP_OT_portrait_studio, PAINTDROP_OT_portrait_lock, PAINTDROP_PT_portrait_studio)


def is_mesh(self, o):
    return o.type=='MESH'


@bpy.app.handlers.persistent
def _forget(*args):
    clear()
    core26.close()


def register():
    bpy.app.handlers.load_pre.append(_forget)
    wm = bpy.types.WindowManager
    skip = {'SKIP_SAVE'}
    wm.pt26_head = PointerProperty(name='Head', type=bpy.types.Object, poll=is_mesh, description='The head to work on. Empty: the active object')
    wm.pt26_target = PointerProperty(name='Target', type=bpy.types.Object, poll=is_mesh, description='The persona that receives the shared shape')
    wm.pt26_amount = FloatProperty(name='Size of the correction', default=.5, min=0, max=1, subtype='FACTOR', options=skip, description='Half is a slight change from your present sculpt')
    wm.pt26_front = BoolProperty(name='Protect front', default=True, options=skip, description='Seen from the front the face stays as it is. Only depth changes')
    wm.pt26_job = StringProperty(options=skip)
    wm.pt26_state = StringProperty(options=skip)
    wm.pt26_report = StringProperty(options=skip)
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    clear()
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
    for name in ('head', 'target', 'amount', 'front', 'job', 'state', 'report'):
        delattr(bpy.types.WindowManager, 'pt26_'+name)
