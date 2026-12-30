"""Minimal artist controls. Refresh is explicit, no geometry reads in draw()."""
from pathlib import Path
import bpy
from bpy.props import StringProperty, IntProperty
from . import wardrobe21


class PAINTDROP_OT_wardrobe_task(bpy.types.Operator):
    bl_idname='paintdrop.wardrobe_task'
    bl_label='Wardrobe'
    operation: StringProperty()

    def execute(self,context):
        wm=context.window_manager
        op=self.operation
        try:
            req=dict(action=op)
            if wm.pd21_report=='Running' and op in ('poke','review_sheet','export_persona'):
                raise ValueError('Refresh or cancel the running panel job first')
            if op in ('status','cancel','apply'):
                req.update(job=wm.pd21_job)
                if op=='apply':
                    req.update(confirmed=True,since=wm.pd21_revision)
            elif op=='poke':
                active=context.active_object
                others=[o for o in context.selected_objects if o!=active]
                if not active or len(others)!=1:
                    raise ValueError('Select one garment and make the body active')
                req.update(design=dict(body=active.name,garment=others[0].name))
            elif op=='persona_profile':
                req.update(confirmed=True,design=dict(profile=wm.pd21_profile,
                           collection=wm.pd21_outfit,budget=wm.pd21_budget))
                if not wm.pd21_profile or wm.pd21_outfit not in bpy.data.collections:
                    raise ValueError('Name a profile and select a collection')
                if context.scene.get('pd21_forward'):
                    req['design']['forward']=context.scene['pd21_forward']
            elif op=='load':
                req.update(action='persona_profile',design=dict(profile=wm.pd21_profile))
            elif op=='directory':
                bpy.ops.wm.path_open(filepath=str(Path(wm.pd21_output).parent))
                return {'FINISHED'}
            else:
                config=dict(collection=wm.pd21_outfit,budget=wm.pd21_budget)
                if wm.pd21_profile:
                    config['profile']=wm.pd21_profile
                if not wm.pd21_profile and context.scene.get('pd21_forward'):
                    config['forward']=context.scene['pd21_forward']
                req.update(design=config)
            result=wardrobe21.dispatch(req)
            if 'profile' in result:
                wm.pd21_outfit=result['profile']['collection']
                wm.pd21_budget=result['profile'].get('budget',120000)
                self.report({'INFO'},'Profile '+wm.pd21_profile)
                return {'FINISHED'}
            state=result['state']
            if state=='busy':
                self.report({'WARNING'},result['note'])
                return {'CANCELLED'}
            if state=='running' and op!='status':
                wm.pd21_job=result['job']
                wm.pd21_revision=''
                wm.pd21_output=''
                wm.pd21_kind=op
            details=result.get('result') or {}
            text=state.title()
            if state=='failed':
                text='Failed: '+str(details.get('error') or result.get('error',''))[:95]
                self.report({'WARNING'},text)
            if state=='ready':
                wm.pd21_output=details.get('picture') or details.get('file','')
                if 'recommendation' in details:
                    rec=details['recommendation']
                    text=f"{details['worst']['area_mm2']:.2f} mm² · {rec['action']} {rec['mm']:.2f} mm"
                    if rec['action']!='nothing' and 'vertices_file' in details:
                        wm.pd21_revision=result['since']
                if 'triangles' in details:
                    text=f"Verified · {details['triangles']:,} triangles"
            else:
                wm.pd21_revision=''
            wm.pd21_report=text
            if state in ('cancelled','applied','failed','stale'):
                wm.pd21_job=''
            return {'FINISHED'}
        except Exception as e:
            self.report({'ERROR'},str(e)[:180])
            return {'CANCELLED'}


class PAINTDROP_PT_wardrobe(bpy.types.Panel):
    bl_label='Wardrobe'
    bl_space_type='VIEW_3D'
    bl_region_type='UI'
    bl_category='Paintdrop'
    bl_options={'DEFAULT_CLOSED'}
    def draw(self,context):
        layout=self.layout
        wm=context.window_manager
        def button(row,op,label):
            row.operator('paintdrop.wardrobe_task',text=label).operation=op
        layout.label(text='Select garment, then body')
        row=layout.row(align=True)
        row.operator('paintdrop.skin_link',text='Link mask')
        button(row,'poke','Check fit')
        obj=context.active_object
        if obj:
            for link in obj.pd21_links:
                if link.garment:
                    layout.label(text=link.garment.name+' · '+link.policy)
        layout.separator()
        layout.prop_search(wm,'pd21_outfit',bpy.data,'collections',text='Outfit')
        layout.prop(wm,'pd21_budget',text='Triangles')
        layout.prop(wm,'pd21_profile',text='Profile')
        row=layout.row(align=True)
        button(row,'persona_profile','Save profile')
        button(row,'load','Load profile')
        row=layout.row(align=True)
        button(row,'review_sheet','Review sheet')
        button(row,'export_persona','Export GLB')
        if wm.pd21_report:
            layout.label(text=wm.pd21_report)
        if wm.pd21_job:
            row=layout.row(align=True)
            button(row,'status','Refresh '+wm.pd21_kind)
            if wm.pd21_report=='Running':
                button(row,'cancel','Cancel')
            if wm.pd21_revision:
                button(layout,'apply','Apply suggested correction')
        if wm.pd21_output:
            button(layout,'directory','Show output folder')


FIELDS=('job','report','outfit','output','profile','revision','kind')
def register():
    wm=bpy.types.WindowManager
    for name in FIELDS:
        setattr(wm,'pd21_'+name,StringProperty(options={'SKIP_SAVE'}))
    wm.pd21_budget=IntProperty(default=120000,min=1)
    bpy.utils.register_class(PAINTDROP_OT_wardrobe_task)
    bpy.utils.register_class(PAINTDROP_PT_wardrobe)


def unregister():
    bpy.utils.unregister_class(PAINTDROP_PT_wardrobe)
    bpy.utils.unregister_class(PAINTDROP_OT_wardrobe_task)
    for name in FIELDS+('budget',):
        delattr(bpy.types.WindowManager,'pd21_'+name)
