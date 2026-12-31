"""Sheets panel: put the reference sheets beside the model, show the model in the sheet's light, compare. Work starts from buttons only."""
import bpy
from bpy.props import BoolProperty, StringProperty
from . import consistency25, look25, picture24, sheets25


def sheets_in_scene(parts=()):
    """Body sheets in the scene, placed by `Place` or by hand. The one that shares a name with the parts comes first."""
    words = {w.strip().lower() for o in parts for name in (o.name, *(c.name for c in o.users_collection)) for w in name.split('|')}
    out = [o for o in bpy.context.scene.objects if o.type=='EMPTY' and o.data and o.empty_display_type=='IMAGE' and o.visible_get() and not o.name.startswith(('Trace |', 'Palette |')) and
           (o.get('kind')=='body' or 'kind' not in o and 'body' in (o.name+' '+o.data.name).lower())]
    return sorted(out, key=lambda o: -len(words&{w.strip().lower() for w in o.name.split('|')}))


def text(result):
    if result.get('type')=='image':
        import json
        result = json.loads(result['note'].splitlines()[-1])
    if 'sheets' in result:
        return ['%s sheets placed'%len(result['sheets'])]+['%s: %s'%(s['file'][:34], s['kind']) for s in result['sheets'][:6]]
    if 'mean' in result:
        return ['Off the sheet: shadow %s, main %s, light %s'%tuple(result['mean'] or '???')]+['%s %s'%(r['material'][:34], max(r['off'])) for r in result['materials'][:5]]
    if result.get('state') in ('on', 'off'):
        return ['Sheet look %s, %s materials'%(result['state'], result['materials'])]
    if 'files' in result:
        return ['Guide pictures written', result['folder'][-56:]]
    return [str(result.get('note') or result.get('state') or 'Done')]


class PAINTDROP_OT_sheets(bpy.types.Operator):
    bl_idname = 'paintdrop.sheets'
    bl_label = 'Sheets'
    bl_description = 'Place: reference sheets beside the model at its own height. Look: the model in the light and colours of the sheet, your materials stay as they are. Compare: how far each material is from the sheet. Guide: pictures and text for an image generator'
    operation: StringProperty()

    def execute(self, context):
        wm = context.window_manager
        chosen = [o.name for o in context.selected_objects if o.type=='MESH']
        d = dict(parts=chosen) if len(chosen)>1 else {}
        folder = bpy.path.abspath(wm.pt25_folder)
        try:
            objects = picture24.parts_of(d)
            if self.operation=='place':
                if not folder:
                    raise ValueError('Choose the folder with the sheets first')
                act, d = 'place_sheets', dict(d, sheets=folder, trace=wm.pt25_trace)
            elif self.operation=='look':
                act, d = 'sheet_look', dict(d, on=not look25.is_on(objects))
                if d['on'] and not any(look25.stored(s.material) for o in objects for s in o.material_slots):
                    d['sheet'] = self.sheet(objects)
            elif self.operation=='compare':
                act, d = 'compare_sheet', dict(d, sheet=self.sheet(objects), picture=False)
            else:
                if not bpy.data.filepath:
                    raise ValueError('Save the file first, the guide goes beside it')
                act, d = 'guide', dict(d, folder='//guide')
            result = consistency25.dispatch(dict(action=act, design=d))
        except Exception as exc:
            self.report({'ERROR'}, str(exc)[:180])
            return {'CANCELLED'}
        wm.pt25_report = '\n'.join(line[:60] for line in text(result) if line)
        return {'FINISHED'}

    @staticmethod
    def sheet(objects):
        found = sheets_in_scene(objects)
        if not found:
            raise ValueError('Place the sheets first. One of them needs whole figures side by side')
        chosen = [o for o in found if o.select_get()]
        return (chosen or found)[0].name


class PAINTDROP_PT_sheets(bpy.types.Panel):
    bl_label = 'Sheets'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Paintdrop'
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout, wm = self.layout, context.window_manager

        def button(row, op, label, icon='NONE'):
            row.operator('paintdrop.sheets', text=label, icon=icon).operation = op
        layout.prop(wm, 'pt25_folder', text='')
        layout.prop(wm, 'pt25_trace')
        row = layout.row(align=True)
        button(row, 'place', 'Place sheets', 'IMAGE_REFERENCE')
        button(row, 'look', 'Sheet look', 'SHADING_RENDERED')
        row = layout.row(align=True)
        button(row, 'compare', 'Compare', 'VIEWZOOM')
        button(row, 'guide', 'Guide pictures', 'OUTPUT')
        for line in wm.pt25_report.splitlines():
            layout.label(text=line)


def register():
    wm = bpy.types.WindowManager
    wm.pt25_folder = StringProperty(description='Folder with the reference sheets', subtype='DIR_PATH', options={'SKIP_SAVE'})
    wm.pt25_trace = BoolProperty(name='Also lay it over the model', description='Front, side and back of the sheet half transparent over the model, visible only when you look straight from that side', options={'SKIP_SAVE'})
    wm.pt25_report = StringProperty(options={'SKIP_SAVE'})
    bpy.utils.register_class(PAINTDROP_OT_sheets)
    bpy.utils.register_class(PAINTDROP_PT_sheets)


def unregister():
    bpy.utils.unregister_class(PAINTDROP_PT_sheets)
    bpy.utils.unregister_class(PAINTDROP_OT_sheets)
    del bpy.types.WindowManager.pt25_folder, bpy.types.WindowManager.pt25_trace, bpy.types.WindowManager.pt25_report
