"""Artist controls for the same guarded Sculpt Review jobs used by the bridge."""
import json
from pathlib import Path
import tempfile
import textwrap

import bpy
from bpy.props import BoolProperty, EnumProperty, StringProperty
from . import live23, sculpt28


def _active(context):
    obj = context.active_object
    if not obj or obj.type != 'MESH':
        raise ValueError('Choose a mesh to review')
    return obj


def _resolve(context, job):
    return sculpt28.get_job(dict(job=job, object=_active(context).name))


def _proof(job):
    # Never open a path supplied by the client. Use our in-memory PNG only.
    with tempfile.NamedTemporaryFile(prefix='SculptReview-', suffix='.png',
                                     dir=bpy.app.tempdir, delete=False) as f:
        f.write(job['image'])
    return Path(f.name)


def _redraw(context):
    if context.area:
        context.area.tag_redraw()


class PAINTDROP_OT_review28(bpy.types.Operator):
    bl_idname = 'paintdrop.review28'
    bl_label = 'Review active mesh'
    bl_description = 'Inspect the active mesh in four views without changing the scene'

    target: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    view: EnumProperty(name='Surface', items=[
        ('PAINT', 'Clay and paint', 'Show approximate base colors alongside clay'),
        ('CLAY', 'Clay', 'Show only the surface'),
        ('WIRE', 'Clay and wire', 'Include native polygon edges')])
    forward: EnumProperty(name='Front', items=[('-Y', '-Y', ''), ('+Y', '+Y', '')])
    include: BoolProperty(name='Include other selected meshes', default=False)
    nonhuman: BoolProperty(name='Nonhuman anatomy', default=False)

    def invoke(self, context, event):
        self.target = _active(context).name
        return context.window_manager.invoke_props_dialog(self, width=320)

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return bool(obj and obj.type == 'MESH' and not live23.active(obj))

    def execute(self, context):
        try:
            obj = _active(context)
            if self.target and self.target != obj.name:
                raise ValueError('Selection changed. Start a fresh review.')
            design = dict(material=self.view == 'PAINT', wire=self.view == 'WIRE',
                          forward=self.forward, anatomy='nonhuman' if self.nonhuman else 'auto')
            if self.include:
                design['include'] = [o.name for o in context.selected_objects
                                     if o.type == 'MESH' and o != obj]
            result = sculpt28.dispatch(dict(action='sculpt_review', object=obj.name, design=design))
            token = json.loads(result['note'])['job']
        except (ValueError, RuntimeError, OSError, KeyError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, 'Review ready. Open the proof or share '+token+' with your assistant.')
        _redraw(context)
        return {'FINISHED'}


class PAINTDROP_OT_proof28(bpy.types.Operator):
    bl_idname = 'paintdrop.proof28'
    bl_label = 'Open proof'
    bl_description = 'Open the saved review snapshot in your image viewer'
    job: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def execute(self, context):
        try:
            path = _proof(_resolve(context, self.job))
            if not bpy.app.background:
                bpy.ops.wm.path_open(filepath=str(path))
            self.report({'INFO'}, 'Proof saved to '+str(path))
        except (ValueError, RuntimeError, OSError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class PAINTDROP_OT_cancel28(bpy.types.Operator):
    bl_idname = 'paintdrop.cancel28'
    bl_label = 'Dismiss review'
    bl_description = 'Remove this review or discard its uncommitted preview'
    job: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def execute(self, context):
        try:
            item = _resolve(context, self.job)
            if item['state'] == 'applied':
                raise ValueError('Applied changes still have a rollback available')
            sculpt28.dispatch(dict(action='cancel', job=self.job))
        except ValueError as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        _redraw(context)
        return {'FINISHED'}


class PAINTDROP_OT_change28(bpy.types.Operator):
    bl_idname = 'paintdrop.change28'
    bl_label = 'Confirm Sculpt Review change'
    bl_description = 'Recheck this preview and change only its reviewed vertices'
    bl_options = {'UNDO'}

    job: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    rollback: BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})
    verdict: StringProperty(name='What improved?', maxlen=240, options={'SKIP_SAVE'})
    confirmed: BoolProperty(name='I reviewed this change', options={'SKIP_SAVE'})

    def invoke(self, context, event):
        self.confirmed = False
        self.verdict = ''
        return context.window_manager.invoke_props_dialog(self, width=360)

    def draw(self, context):
        title = 'Roll back' if self.rollback else 'Apply'
        self.layout.label(text=title+' '+self.job+' on '+context.active_object.name)
        if not self.rollback:
            self.layout.prop(self, 'verdict')
        self.layout.prop(self, 'confirmed')

    def execute(self, context):
        try:
            item = _resolve(context, self.job)
            if not self.confirmed:
                raise ValueError('Confirm the change after checking its proof')
            if item['state'] != ('applied' if self.rollback else 'ready'):
                raise ValueError('Review status changed. Check the latest proof.')
            if not self.rollback and not self.verdict.strip():
                raise ValueError('Describe what improved before applying')
            result = sculpt28.dispatch(dict(action='rollback' if self.rollback else 'apply',
                                            job=self.job, confirmed=True, design=dict(verdict=self.verdict)))
            if result['state'] not in ('applied', 'reverted'):
                raise ValueError(result.get('next') or result.get('note') or result['state'])
        except (ValueError, RuntimeError, OSError, KeyError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        _redraw(context)
        return {'FINISHED'}


def _card(layout, item, busy):
    state, token, report = item['state'], item['job'], item['report']
    box = layout.box()
    box.label(text=state.replace('_', ' ').capitalize()+'   '+token)
    counts = report.get('changed')
    if counts:
        box.label(text=f"{counts:,} vertices, up to {report['movement_mm']:.3f} mm")
    audit = report['audit']
    messages = audit['blockers']+audit['warnings']+report['picture'].get('warnings', [])
    for i, message in enumerate(messages[:3]):
        for line in textwrap.wrap(str(message), 42):
            box.label(text=line, icon='ERROR' if i < len(audit['blockers']) else 'INFO')
    if len(messages) > 3:
        box.label(text=f'{len(messages)-3} more in the assistant report')
    row = box.row(align=True)
    row.operator('paintdrop.proof28', text='Proof', icon='IMAGE_DATA').job = token
    if state in ('ready', 'applied'):
        change = row.row(align=True)
        change.enabled = not busy
        back = state == 'applied'
        op = change.operator('paintdrop.change28', text='Roll back' if back else 'Apply')
        op.job, op.rollback = token, back
    if state != 'applied':
        row.operator('paintdrop.cancel28', text='Discard', icon='X').job = token


class PAINTDROP_PT_review28(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Paintdrop'
    bl_label = 'Sculpt Review'
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout, obj = self.layout, context.active_object
        if not obj or obj.type != 'MESH':
            layout.label(text='Choose a mesh to review')
            return
        busy = live23.active(obj)
        layout.label(text=obj.name, icon='MESH_DATA')
        if busy:
            layout.label(text='Finish editing this mesh to review', icon='INFO')
        layout.operator('paintdrop.review28', icon='VIEWZOOM')
        seen = set()
        for item in reversed(sculpt28.JOBS.values()):
            if item['object'] == obj.name and item['state'] not in seen:
                seen.add(item['state'])
                _card(layout, item, busy)


CLASSES = (PAINTDROP_OT_review28, PAINTDROP_OT_proof28, PAINTDROP_OT_cancel28,
           PAINTDROP_OT_change28, PAINTDROP_PT_review28)
