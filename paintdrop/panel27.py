"""Hair checks, game export, expression pieces and selective cleanup."""
import json
import bpy
from bpy.props import BoolProperty, CollectionProperty, IntProperty, StringProperty
from . import hair26, hair27, panel26, scene27, studio26


def execute_step(**step):
    result = studio26.dispatch(dict(action='portrait', design=dict(steps=[step], detail=True), confirmed=True))
    if result.get('state') not in ('read','applied','checked'):
        raise ValueError(result.get('reason') or result.get('note') or result['state'])
    return result['steps'][0]


class PAINTDROP_OT_finish27(bpy.types.Operator):
    bl_idname = 'paintdrop.finish27'
    bl_label = 'Hair and expression tools'
    operation: StringProperty()
    locks: StringProperty()
    filepath: StringProperty(subtype='FILE_PATH')
    filter_glob: StringProperty(default='*.glb', options={'HIDDEN'})

    def invoke(self, context, event):
        if self.operation=='hair_game':
            context.window_manager.fileselect_add(self)
            return {'RUNNING_MODAL'}
        return self.execute(context)

    def execute(self, context):
        wm = context.window_manager
        op = self.operation
        try:
            if op!='hair_check' and context.mode!='OBJECT':
                raise ValueError('Finish the current edit in Object Mode first')
            if op in ('lashes','brows'):
                head = panel26.head(context)
                if not head:
                    raise ValueError('Choose a head')
                row = execute_step(op='lash_brow', part=op, head=head.name)
                self.report({'INFO'}, 'Added %s (%d vertices)'%(op, row['vertices']))
                return {'FINISHED'}
            head = hair26.find_head(context)
            if op=='select':
                data = json.loads(wm.pd27_report)
                if head.name!=data['head']:
                    raise ValueError('Check this head first')
                numbers = set(json.loads(self.locks))
                names = [n for n,r in hair26.rows_of(head).items() if r['n'] in numbers]
                available = [context.view_layer.objects.get(n) for n in names]
                available = [o for o in available if o and o.visible_get() and not o.hide_select]
                if not available:
                    raise ValueError('No visible matching locks. Run the check again')
                for o in list(context.selected_objects):
                    o.select_set(False)
                for o in available:
                    o.select_set(True)
                context.view_layer.objects.active = available[0]
            elif op=='hair_game':
                row = execute_step(op=op, head=head.name, file=bpy.path.abspath(self.filepath),
                                   budget=wm.pd26_hair_budget, bone_budget=wm.pd27_bones)
                self.report({'INFO'}, '%d triangles, %d strips'%(row['triangles'], row['strips']))
            else:
                refs = [getattr(wm, 'pd27_ref'+str(i)) for i in range(4)]
                args = dict(head=head.name, pictures=[n for n in refs if n])
                if op=='hair_depth':
                    args['locks'] = hair26.chosen_locks(context) or 'all'
                if op=='hair_depth':
                    with hair26.while_running():
                        row = execute_step(op=op, **args)
                else:
                    row = execute_step(op=op, **args)
                wm.pd27_report = json.dumps(dict(head=head.name, **row)) if op=='hair_check' else ''
                if op=='hair_depth':
                    self.report({'INFO'}, 'Updated depth. Check the profile before continuing')
        except (ValueError, RuntimeError, OSError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


def action(layout, op, title):
    button = layout.operator('paintdrop.finish27', text=title)
    button.operation = op
    return button


def portraits(self, context):
    row = self.layout.row(align=True)
    action(row,'lashes','Add lash strips')
    action(row,'brows','Add brows')


def hair(self, context):
    wm = context.window_manager
    box = self.layout.box()
    box.label(text='Check against drawings')
    box.prop(wm, 'pd27_refs', text='Choose image empties', toggle=True)
    if wm.pd27_refs:
        for i, label in enumerate(('Front','Side','Other side','Back')):
            box.prop_search(wm, 'pd27_ref'+str(i), bpy.data, 'objects', text=label)
    else:
        box.label(text='Empty fields use fitted marks')
    from . import panel29
    panel29.draw(box)
    row = box.row(align=True)
    action(row, 'hair_depth','Fit depth')
    action(row, 'hair_check','Check hair')
    if wm.pd27_report:
        result = json.loads(wm.pd27_report)
        box.label(text='Last check · '+result['head'])
        for side, score in result['overlap_percent'].items():
            if score is not None:
                box.label(text='%s outline   %.1f%%'%(side.title(),score))
        box.label(text='Coverage %s   Cut %s mm'%('—' if result['covered_percent'] is None else str(result['covered_percent'])+'%',result['deepest_mm']))
        box.label(text='Bottom width %s%%'%result['bottom_width_percent'])
        for side, gap in result['forehead_gap_mm'].items():
            target = result['drawing_gap_mm'].get(side)
            box.label(text='%s gap %s mm'%(side.title(), gap)+(' / %s mm drawn'%target if target is not None else ''))
            ear = result['ears'].get(side)
            if ear:
                box.label(text='Ear · %s · %s · %s mm cut'%('covered' if ear['over'] else 'open',
                                                        'tucked' if ear['behind'] else 'loose', ear['cut_mm']))
        for issue in result['faults']:
            if issue['locks']:
                label = issue['kind'].replace('_',' ').capitalize()+' (%d)'%len(issue['locks'])
                action(box, 'select', 'Select · '+label).locks = json.dumps(issue['locks'])
    self.layout.prop(wm,'pd27_bones')
    action(self.layout,'hair_game','Export game hair (.glb)')


class PAINTDROP_PG_item27(bpy.types.PropertyGroup):
    chosen: BoolProperty(default=False)
    label: StringProperty()


class PAINTDROP_UL_tidy27(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        layout.prop(item, 'chosen', text=item.label)


class PAINTDROP_OT_tidy27(bpy.types.Operator):
    bl_idname = 'paintdrop.tidy27'
    bl_label = 'Review scene cleanup'
    remove: BoolProperty(default=False)
    filepath: StringProperty(subtype='FILE_PATH')
    filter_glob: StringProperty(default='*.blend', options={'HIDDEN'})

    def invoke(self, context, event):
        if self.remove:
            self.filepath = 'Before cleanup.blend'
            context.window_manager.fileselect_add(self)
            return {'RUNNING_MODAL'}
        return self.execute(context)

    def execute(self, context):
        wm = context.window_manager
        try:
            if self.remove:
                chosen = [item.name for item in wm.pd27_items if item.chosen]
                if not chosen:
                    raise ValueError('Tick the items to remove first')
                execute_step(op='scene_tidy', remove=chosen, backup=bpy.path.abspath(self.filepath))
                wm.pd27_items.clear()
                self.report({'INFO'}, 'Recovery copy saved. Removed %d checked items'%len(chosen))
            else:
                rows = scene27.inventory()
                wm.pd27_items.clear()
                for key, row in rows.items():
                    item = wm.pd27_items.add()
                    item.name = key
                    item.label = ' · '.join([row['kind'], row['name'], row['description']])
                self.report({'INFO'}, '%d candidates. Nothing removed'%len(rows))
        except (RuntimeError, ValueError, OSError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class PAINTDROP_PT_tidy27(bpy.types.Panel):
    bl_label = 'Scene Tidy'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Paintdrop'
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        wm = context.window_manager
        self.layout.operator('paintdrop.tidy27', text='Scan scene')
        if wm.pd27_items:
            self.layout.template_list('PAINTDROP_UL_tidy27', '', wm, 'pd27_items', wm, 'pd27_index')
            count = sum(item.chosen for item in wm.pd27_items)
            row = self.layout.row()
            row.enabled = count>0
            row.operator('paintdrop.tidy27', text='Save copy and remove %d…'%count).remove = True


CLASSES = (PAINTDROP_OT_finish27, PAINTDROP_PG_item27, PAINTDROP_UL_tidy27, PAINTDROP_OT_tidy27, PAINTDROP_PT_tidy27)


def register():
    from . import panel29
    bpy.utils.register_class(panel29.PAINTDROP_OT_layer29)
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    wm = bpy.types.WindowManager
    wm.pd27_bones = IntProperty(name='Swing bone budget', default=64, min=0, max=1024, description='Extra bones for long hair. Zero weights all locks to the head')
    wm.pd27_report = StringProperty(options={'SKIP_SAVE'})
    wm.pd27_refs = BoolProperty(options={'SKIP_SAVE'})
    for i in range(4):
        setattr(wm, 'pd27_ref'+str(i), StringProperty(options={'SKIP_SAVE'}))
    wm.pd27_items = CollectionProperty(type=PAINTDROP_PG_item27, options={'SKIP_SAVE'})
    wm.pd27_index = IntProperty(options={'SKIP_SAVE'})
    panel26.PAINTDROP_PT_portrait_studio.append(portraits)
    hair26.PAINTDROP_PT_hair_live.append(hair)


def unregister():
    from . import panel29
    bpy.utils.unregister_class(panel29.PAINTDROP_OT_layer29)
    hair27._cache.clear()
    panel26.PAINTDROP_PT_portrait_studio.remove(portraits)
    hair26.PAINTDROP_PT_hair_live.remove(hair)
    for attr in ('report','bones','refs','items','index','ref0','ref1','ref2','ref3'):
        delattr(bpy.types.WindowManager, 'pd27_'+attr)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
