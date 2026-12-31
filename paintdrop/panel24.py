"""Workshop panel: check, bring a part back, rebuild. Work starts from buttons only, draw() reads stored text."""
import bpy
from bpy.props import StringProperty
from . import workshop24


def text(result):
    """A report in at most eight short lines."""
    state = result.get('state')
    if state in ('busy', 'failed'):
        return [state.title(), result.get('note') or ' '.join(str(result.get(k) or '') for k in ('step', 'error'))]
    if 'ok' in result:
        out = ['Clean' if result['ok'] else 'Look at these', '%s parts, %s triangles'%(result['parts'], format(result['triangles']['total'], ','))]
        out += ['%s through %s'%(r['part'], r['through']) for r in result['poking'][:3]]
        out += ['Inside out: %s'%r['part'] for r in result['turned'][:3]]
        return out
    if state=='confirmation' and 'file' in result:
        rows = result.get('parts') or []
        return ['Earlier shape found']+['%s: %s'%(r['part'], 'same points' if r['vertices'][0]==r['vertices'][1] and not r.get('moved') else '%s to %s points'%tuple(r['vertices'])) for r in rows[:5]]
    if 'steps' in result and isinstance(result['steps'], dict):
        return ['Rebuilt in %s s'%result['seconds']]+['%s %s s'%i for i in list(result['steps'].items())[:6]]
    return [str(state or 'Done').title()]


class PAINTDROP_OT_workshop(bpy.types.Operator):
    bl_idname = 'paintdrop.workshop'
    bl_label = 'Workshop'
    bl_description = 'Check: cloth poking through, inside-out faces, leftovers. Bring back: the selected parts as they were when the session began'
    operation: StringProperty()

    def execute(self, context):
        wm = context.window_manager
        op = self.operation
        chosen = [o.name for o in context.selected_objects if o.type=='MESH']
        try:
            if op=='check':
                result = workshop24.dispatch(dict(action='check', design=dict(parts=chosen) if len(chosen)>1 else {}))
            elif op=='bring_back':
                if not chosen:
                    raise ValueError('Select the parts first')
                result = workshop24.dispatch(dict(action='bring_back', design=dict(parts=chosen)))
            elif op=='confirm':
                result = workshop24.dispatch(dict(action='bring_back', confirmed=True, design=dict(parts=wm.pt24_parts.split('\n'))))
            else:
                result = workshop24.dispatch(dict(action='rebuild', design=dict(character=wm.pt24_character)))
        except Exception as exc:
            self.report({'ERROR'}, str(exc)[:180])
            return {'CANCELLED'}
        wm.pt24_parts = '\n'.join(chosen) if op=='bring_back' and result.get('state')=='confirmation' else ''
        wm.pt24_report = '\n'.join(line[:60] for line in text(result) if line)
        return {'FINISHED'}


class PAINTDROP_PT_workshop(bpy.types.Panel):
    bl_label = 'Workshop'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Paintdrop'
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout, wm = self.layout, context.window_manager

        def button(row, op, label, icon='NONE'):
            row.operator('paintdrop.workshop', text=label, icon=icon).operation = op
        row = layout.row(align=True)
        button(row, 'check', 'Check', 'CHECKMARK')
        button(row, 'bring_back', 'Bring part back', 'LOOP_BACK')
        row = layout.row(align=True)
        row.prop(wm, 'pt24_character', text='')
        button(row, 'rebuild', 'Rebuild', 'FILE_REFRESH')
        for line in wm.pt24_report.splitlines():
            layout.label(text=line)
        if wm.pt24_parts:
            button(layout, 'confirm', 'Bring back now', 'CHECKMARK')


FIELDS = dict(report='', parts='', character='A character with a saved rebuild list')


def register():
    for name, note in FIELDS.items():
        setattr(bpy.types.WindowManager, 'pt24_'+name, StringProperty(description=note, options={'SKIP_SAVE'}))
    bpy.utils.register_class(PAINTDROP_OT_workshop)
    bpy.utils.register_class(PAINTDROP_PT_workshop)


def unregister():
    bpy.utils.unregister_class(PAINTDROP_PT_workshop)
    bpy.utils.unregister_class(PAINTDROP_OT_workshop)
    for name in FIELDS:
        delattr(bpy.types.WindowManager, 'pt24_'+name)
