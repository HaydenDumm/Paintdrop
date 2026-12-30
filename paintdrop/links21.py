"""Per-target persistent visibility links. No retained RNA references."""
import bpy
from bpy.props import PointerProperty, StringProperty, CollectionProperty, EnumProperty

MODES = [(s,s.title(),'') for s in ('export only','while worn','never')]


class PD21Link(bpy.types.PropertyGroup):
    garment: PointerProperty(type=bpy.types.Object)
    mask: StringProperty()
    policy: EnumProperty(items=MODES,default='export only')


def visible(obj):
    ctx=bpy.context
    if not obj or not obj.visible_get(view_layer=ctx.view_layer):
        return False
    # A modifier is global. Use the first isolated viewport in the active layer.
    for window in ctx.window_manager.windows:
        if window.view_layer != ctx.view_layer:
            continue
        for area in window.screen.areas:
            view=area.spaces.active
            if area.type=='VIEW_3D' and (view.local_view or view.use_local_collections):
                return obj.visible_get(view_layer=ctx.view_layer,viewport=view)
    return True


def sync(target,export=False,cache=None):
    cache={} if cache is None else cache
    states={}
    for pair in target.pd21_links:
        garment=pair.garment
        active=False
        if garment and pair.policy!='never' and (export or pair.policy=='while worn'):
            if garment not in cache:
                cache[garment]=export or visible(garment)
            active=cache[garment]
        states[pair.mask]=states.get(pair.mask,False) or active
    for key,on in states.items():
        m=target.modifiers.get(key)
        if m and m.type=='MASK':
            if m.show_viewport!=on:
                m.show_viewport=on
            if m.show_render!=on:
                m.show_render=on
            if m.show_in_editmode!=on:
                m.show_in_editmode=on
    return states


def link(garment,target,modifier,policy='export only'):
    if (not garment or not target or garment==target or not modifier or
        modifier.id_data!=target or modifier.type!='MASK' or target.library or
        policy not in dict((a,b) for a,b,_ in MODES)):
        raise ValueError('Name distinct garment and target, a local Mask modifier and a valid policy')
    if any(d.data_path.startswith(modifier.path_from_id()+'.show_')
           for d in getattr(target.animation_data,'drivers',())):
        raise ValueError('Remove existing visibility driver on this mask first')
    pair=next((p for p in target.pd21_links if p.garment==garment and p.mask==modifier.name),None)
    if pair is None:
        pair=target.pd21_links.add()
    pair.garment=garment
    pair.mask=modifier.name
    pair.policy=policy
    return sync(target)


def tick():
    cache={}
    if not bpy.app.is_job_running('RENDER'):
        for target in bpy.context.scene.objects if bpy.context.scene else ():
            try:
                if not target.library and target.pd21_links:
                    sync(target,cache=cache)
            except (RuntimeError,ReferenceError,AttributeError):
                continue
    return .2


class PAINTDROP_OT_skin_link(bpy.types.Operator):
    bl_idname='paintdrop.skin_link'
    bl_label='Link garment to skin mask'
    bl_options={'UNDO','REGISTER'}
    mask: StringProperty(name='Mask modifier')
    policy: EnumProperty(items=MODES,name='Visibility')
    def invoke(self,context,event):
        if not context.active_object:
            return {'CANCELLED'}
        return context.window_manager.invoke_props_dialog(self)
    def draw(self,context):
        self.layout.prop_search(self,'mask',context.active_object,'modifiers')
        self.layout.prop(self,'policy')
    def execute(self,context):
        target=context.active_object
        others=[o for o in context.selected_objects if o!=target]
        if not target or len(others)!=1 or context.mode!='OBJECT':
            self.report({'ERROR'},'Select one garment, then the body last')
            return {'CANCELLED'}
        try:
            link(others[0],target,target.modifiers.get(self.mask),self.policy)
        except ValueError as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


def register():
    bpy.utils.register_class(PD21Link)
    bpy.types.Object.pd21_links=CollectionProperty(type=PD21Link)
    bpy.utils.register_class(PAINTDROP_OT_skin_link)
    bpy.app.timers.register(tick,persistent=True)


def unregister():
    if bpy.app.timers.is_registered(tick):
        bpy.app.timers.unregister(tick)
    bpy.utils.unregister_class(PAINTDROP_OT_skin_link)
    del bpy.types.Object.pd21_links
    bpy.utils.unregister_class(PD21Link)
