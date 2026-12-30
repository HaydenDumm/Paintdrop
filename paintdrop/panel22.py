"""Portrait panel. Work starts from buttons only, draw() reads stored text."""
import bpy
from bpy.props import StringProperty
from . import studio22

TASKS=dict(face_check={},hair_fit={'mode':'fringe'},mouth={},improve={})


def lines(state,result):
    if state!='ready':
        return [state.title()]
    rows=result.get('faults')
    if rows is None:
        return [f"{k}: {v}"[:44] for k,v in result.items() if isinstance(v,(int,float,str))][:4] or ['Ready']
    head=f"Score {result.get('score') or 0:.0f}" + ('' if rows else ' · no faults')
    return [head]+[f"{r['id'].replace('_',' ')} {r.get('value','')} {r.get('unit','')}".strip()[:44]
                   for r in rows[:4] if isinstance(r,dict)]


class PAINTDROP_OT_portrait_task(bpy.types.Operator):
    bl_idname='paintdrop.portrait_task'
    bl_label='Portrait'
    bl_description='Measure or repair the face and hair in the background'
    operation: StringProperty()

    def execute(self,context):
        wm=context.window_manager
        op=self.operation
        try:
            if op in TASKS:
                if wm.pt22_job and wm.pt22_state=='running':
                    raise ValueError('Refresh the running job first')
                head=wm.pt22_head or (context.active_object.name if context.active_object else '')
                design=dict(TASKS[op],head=head)
                if wm.pt22_hair:
                    design['hair']=wm.pt22_hair
                eyes=[e.strip() for e in wm.pt22_eyes.split(',') if e.strip()]
                if eyes:
                    design['eyes']=eyes
                result=studio22.dispatch(dict(action=op,design=design))
            else:
                result=studio22.dispatch(dict(action=op,job=wm.pt22_job,confirmed=True))
            state=result['state']
            if state=='busy':
                self.report({'WARNING'},result['note'])
                return {'CANCELLED'}
            wm.pt22_job=result.get('job','') if state in ('running','ready') else ''
            wm.pt22_state=state if state!='ready' or result.get('changes') else 'checked'
            text=lines(state,result.get('result') or {})
            if result.get('error') or result.get('note'):
                text.append((result.get('error') or result['note'])[:90])
            wm.pt22_report='\n'.join(text)
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'},str(exc)[:180])
            return {'CANCELLED'}


class PAINTDROP_PT_portrait(bpy.types.Panel):
    bl_label='Portrait'
    bl_space_type='VIEW_3D'
    bl_region_type='UI'
    bl_category='Paintdrop'
    bl_options={'DEFAULT_CLOSED'}

    def draw(self,context):
        layout=self.layout
        wm=context.window_manager

        def button(row,op,label,icon='NONE'):
            row.operator('paintdrop.portrait_task',text=label,icon=icon).operation=op
        obj=context.active_object
        if not wm.pt22_head:
            layout.label(text='Head: '+(obj.name if obj and obj.type=='MESH' else 'select a mesh'))
        col=layout.column(align=True)
        col.prop_search(wm,'pt22_head',context.scene,'objects',text='Head')
        col.prop_search(wm,'pt22_hair',context.scene,'objects',text='Hair')
        col.prop(wm,'pt22_eyes',text='Eyes')
        row=layout.row(align=True)
        button(row,'face_check','Check face')
        button(row,'hair_fit','Fit fringe')
        row=layout.row(align=True)
        button(row,'mouth','Mouth kit')
        button(row,'improve','Improve')
        for text in wm.pt22_report.splitlines():
            layout.label(text=text)
        if wm.pt22_job:
            row=layout.row(align=True)
            button(row,'status','Refresh','FILE_REFRESH')
            if wm.pt22_state=='running':
                button(row,'cancel','Cancel')
            if wm.pt22_state=='ready':
                button(row,'apply','Apply','CHECKMARK')


FIELDS=dict(job='',state='',report='',head='Empty: the active mesh',hair='Empty: found by name',
            eyes='Names with commas. Empty: found by name')


def register():
    for name,text in FIELDS.items():
        setattr(bpy.types.WindowManager,'pt22_'+name,StringProperty(description=text,options={'SKIP_SAVE'}))
    bpy.utils.register_class(PAINTDROP_OT_portrait_task)
    bpy.utils.register_class(PAINTDROP_PT_portrait)


def unregister():
    bpy.utils.unregister_class(PAINTDROP_PT_portrait)
    bpy.utils.unregister_class(PAINTDROP_OT_portrait_task)
    for name in FIELDS:
        delattr(bpy.types.WindowManager,'pt22_'+name)
