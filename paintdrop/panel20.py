"""Compact controls for local changes and supervised background work."""
import bpy
from bpy.props import BoolProperty,EnumProperty,FloatProperty,IntProperty,StringProperty
from . import anatomy20,clothing,quick


def choices(*names):
    return [(v,v.title().replace('_',' '),'') for v in names]


class PAINTDROP_OT_character_studio(bpy.types.Operator):
    bl_idname='paintdrop.character_studio'
    bl_label='Character Studio'
    bl_options={'REGISTER','UNDO'}
    task:StringProperty(options={'HIDDEN'})
    prompt:StringProperty(name='Change',maxlen=180,description='One edit, for example left hand 5% wider')
    region:EnumProperty(name='Region',items=choices(*anatomy20.REGIONS))
    mode:EnumProperty(name='Adjust',items=choices(*anatomy20.MODES))
    percent:FloatProperty(name='Change (%)',min=-20,max=20,default=5)
    side:EnumProperty(name='Side',items=[('both','Both',''),('L','Left',''),('R','Right','')])
    style:EnumProperty(name='Anatomy',items=choices('natural','stylized'))
    pattern:EnumProperty(name='Cut',items=choices('tee','vest','long','shorts','trousers','selection'))
    fabric:EnumProperty(name='Fabric',items=choices('cotton','leather','silk','denim','armor'))
    finish:EnumProperty(name='Finish',items=choices('painterly','realistic','natural'))
    color:StringProperty(name='Hex override',maxlen=7)
    reference:StringProperty(name='Swatch image',subtype='FILE_PATH')
    support:StringProperty(name='Outer layer over')
    gap_mm:FloatProperty(name='Clearance (mm)',min=.5,max=30,default=2.)
    thickness_mm:FloatProperty(name='Gauge (mm)',min=.1,max=10,default=1.2)
    tightness:FloatProperty(name='Tightness',min=0,max=1,default=.5)
    stitch:BoolProperty(name='Hem stitches',default=False)
    physics:BoolProperty(name='Simulate')
    hair:EnumProperty(name='Groom',items=choices('hybrid','sculpted','realistic'))
    head_mesh:StringProperty(name='Head for hair guide')
    locks:IntProperty(name='Locks',min=8,max=72,default=24)
    length_mm:FloatProperty(name='Length (mm)',min=12,max=480,default=85)
    triangles:IntProperty(name='Hair budget',min=1200,max=55000,default=9000)
    iridescence:FloatProperty(name='Iridescence',min=0,max=1,default=.18)
    forward:EnumProperty(name='Facing',items=[('-Y','-Y',''),('+Y','+Y','')])
    ik:BoolProperty(name='IK handles',default=True)
    target:IntProperty(name='Triangle budget',min=500,max=150000,default=120000)
    fields={'edit':('prompt',),'proportion':('region','mode','percent','side'),
            'hand':('style','side','forward'),'foot':('style','side','forward'),
            'garment':('pattern','fabric','finish','reference','color','support','physics','stitch'),
            'outfit_fit':('gap_mm','thickness_mm','tightness'),
            'textile':('fabric','finish','reference','color'),
            'hair_studio':('hair','head_mesh','forward','locks','length_mm','triangles','iridescence','color','physics'),
            'stress':('ik','forward'),'bind':('target','ik','forward'),
            'production':('target','forward')}

    def draw(self,context):
        layout=self.layout
        if self.task=='edit':layout.label(text='Try "shoulders 5% wider" or "add a vest"')
        if self.task=='hair_studio':layout.label(text='On a head, leave the guide field blank.')
        if self.task in ('bind','stress','production'):layout.label(text='Runs on a copy of the selected meshes.')
        for field in self.fields[self.task]:
            if field in ('head_mesh','support'):layout.prop_search(self,field,bpy.data,'objects')
            else:layout.prop(self,field)

    def invoke(self,context,event):
        from . import motion
        ob=context.active_object
        if not ob or ob.type!='MESH':return {'CANCELLED'}
        rig=clothing._rig(ob)
        if rig:
            m=motion.mapped(rig,{})
            if 'thighL' in m and 'hips' in m:
                self.forward='+Y' if m['thighL'].head_local.x<m['hips'].head_local.x else '-Y'
        if self.task=='outfit_fit':
            self.gap_mm=ob.get('pd_gap_mm',2.)
            self.tightness=ob.get('_pd_tightness',.5)
            self.thickness_mm=ob.get('pd_thickness_mm',1.2)
        return context.window_manager.invoke_props_dialog(self,width=390)

    def execute(self,context):
        from . import live,copilot20,after
        try:
            obj=live.target(None)
            if context.mode!='OBJECT' or live.busy():raise ValueError('Finish your stroke in Object Mode')
            task=self.task
            spec={k:getattr(self,k) for k in self.fields[task] if getattr(self,k)!=''}
            if task=='edit':
                spec=copilot20.parse(self.prompt)
                if not spec:raise ValueError('Use one change such as "shoulders 5% wider"')
            elif task in ('stress','bind','production'):
                names=[p.name for p in context.selected_objects if p!=obj and p.type=='MESH']
                action='studio'
                if task=='bind':
                    action='rig_copy'
                    spec.update(skeleton='auto',export=True)
                if task=='production':
                    spec['production']=dict(target=spec.pop('target'),rings=2,export=True)
                else:spec['stress']=True
                result=live.dispatch(dict(action=action,object=obj.name,parts=names,design=spec))
                if not result.get('job'):raise ValueError(result.get('note','Worker unavailable'))
                quick._last_job=result['job']
                self.report({'INFO'},'Started review '+result['job'])
                return {'FINISHED'}
            elif task in ('hand','foot'):
                spec.update(task='extremity',kind=task)
            else:
                spec['task']=task
                if task=='hair_studio':spec['mode']=spec.pop('hair')
                if 'finish' in spec:spec['style']=spec.pop('finish')
                if 'color' in spec:spec.pop('reference',None)
                if 'reference' in spec:spec['reference']=bpy.path.abspath(spec['reference'])
            result=quick.run(obj,dict(design=spec,confirmed=True))
            if result.get('state')=='applied':after.changed()
            self.report({'INFO'},str(result)[:202])
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}


class PAINTDROP_PT_character_studio(bpy.types.Panel):
    bl_label='Character Studio  /  0.2.2'
    bl_space_type='VIEW_3D'
    bl_region_type='UI'
    bl_category='Paintdrop'

    def draw(self,context):
        box=self.layout
        if context.mode!='OBJECT' or not context.active_object or context.active_object.type!='MESH':
            box.label(text='Select a mesh in Object Mode')
            return
        for line in [(('edit','Short Edit'),('proportion','Proportions')),
                     (('hand','Hands'),('foot','Feet')),
                     (('garment','Garment'),('outfit_fit','Refit'),('textile','Material')),
                     (('hair_studio','Hair Studio'),),
                     (('bind','Auto Rig'),('stress','IK + Stress Test')),
                     (('production','Bake Game Copy'),)]:
            row=box.row(align=True)
            for task,label in line:
                row.operator('paintdrop.character_studio',text=label).task=task
        if quick._last_job:
            box.label(text='Review the worker result in Character Tools')


CLASSES=(PAINTDROP_OT_character_studio,PAINTDROP_PT_character_studio)
