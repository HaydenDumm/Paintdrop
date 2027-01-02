"""Layered guide tools in Hair Studio Live."""
import bpy
from bpy.props import EnumProperty, FloatProperty, FloatVectorProperty, IntProperty
from . import hair26, panel27


def unit(label, default):
    return FloatProperty(name=label, default=default, min=0., max=1., subtype='FACTOR')


def pigment(label, default):
    return FloatVectorProperty(name=label, default=default, size=3, min=0., max=1., subtype='COLOR_GAMMA')


def hex_colour(rgb):
    return '#'+''.join('%02x'%round(255*v) for v in rgb)


class PAINTDROP_OT_layer29(bpy.types.Operator):
    bl_idname = 'paintdrop.layer29'
    bl_label = 'Layered hair'
    bl_description = 'Build a rooted crown, shape selected guides or paint a three-colour wash'
    bl_options = {'REGISTER', 'UNDO'}

    operation: EnumProperty(name='Mode', items=[
        ('hair_crown', 'New crown', 'Only on a head without Hair Studio guides'),
        ('hair_layers', 'Layer guides', 'Keep existing guides and add connected tips'),
        ('hair_paint', 'Paint palette', 'Shadow, body and light instead of an image')])
    count: IntProperty(name='Visible guides', default=15, min=10, max=32)
    fall: FloatProperty(name='Fall (head radii)', default=1., min=.2, max=3.)
    part: FloatProperty(name='Part', default=-.12, min=-.38, max=.38)
    volume: unit('Volume', .38)
    forks: IntProperty(name='Child tips', default=1, min=0, max=2)
    fit: unit('Fit drawing', .75)
    tuck: unit('Tuck behind ears', .8)
    flatten: unit('Flatten thick guides', .64)
    shadow: pigment('Root', (.15, .10, .24))
    body: pigment('Body', (.40, .27, .54))
    tip: pigment('Light', (.85, .68, .97))
    shine: unit('Shine', .62)
    iridescence: unit('Iridescence', .42)

    @classmethod
    def poll(cls, context):
        return context.mode=='OBJECT'

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=340)

    def draw(self, context):
        layout = self.layout
        if self.operation=='hair_crown':
            layout.label(text='New crown on an empty scalp')
            for k in ('count', 'part', 'fall', 'volume'):
                layout.prop(self, k)
        else:
            n = len(hair26.chosen_locks(context))
            layout.label(text=('%d selected guides'%n if n else 'All guides on this head'))
        if self.operation=='hair_paint':
            layout.label(text='Repaints the shared atlas for this head')
            for k in ('shadow', 'body', 'tip', 'shine', 'iridescence'):
                layout.prop(self, k)
        else:
            if self.operation=='hair_layers':
                layout.prop(self, 'flatten')
            for k in ('forks', 'tuck', 'fit'):
                layout.prop(self, k)
            layout.label(text='Fit uses aligned drawings when available')

    def execute(self, context):
        try:
            if context.mode!='OBJECT':
                raise ValueError('Finish the current edit in Object Mode first')
            head = hair26.find_head(context)
            chosen = hair26.chosen_locks(context)
            if any(hair26.head_of(bpy.data.objects[n])!=head for n in chosen):
                raise ValueError('Choose guides belonging to just one head')
            args = dict(head=head.name)
            if self.operation=='hair_crown':
                args.update(count=self.count, fall=self.fall, part=self.part, volume=self.volume)
            else:
                args['locks'] = chosen or 'all'
            if self.operation=='hair_paint':
                args.update(palette=[hex_colour(v) for v in (self.shadow, self.body, self.tip)],
                            shine=self.shine, iridescence=self.iridescence)
            else:
                refs = [getattr(context.window_manager, 'pd27_ref'+str(i)) for i in range(4)]
                args.update(pictures=[name for name in refs if name], fit=self.fit, tuck=self.tuck,
                            forks=self.forks)
                if self.operation=='hair_layers':
                    args.update(flatten=self.flatten)
            with hair26.while_running():
                out = panel27.execute_step(op=self.operation, **args)
            if self.operation=='hair_paint':
                self.report({'INFO'}, '%d guides painted'%out['painted'])
            else:
                self.report({'INFO'}, '%d triangles. Check the silhouette before exporting'%out['triangles'])
            context.window_manager.pd27_report = ''
            return {'FINISHED'}
        except (ValueError, RuntimeError, OSError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


def draw(box):
    row = box.row(align=True)
    row.operator('paintdrop.layer29', text='New crown').operation = 'hair_crown'
    row.operator('paintdrop.layer29', text='Layer guides').operation = 'hair_layers'
    box.operator('paintdrop.layer29', text='Paint palette').operation = 'hair_paint'
