"""One character, shared rig and face, independent wardrobe scenes."""
import json
import bpy
import numpy as np
from . import clothing, forms, swatches, tailor

PREF='pd_persona_defaults'
OPTIONS=('pattern','fabric','gap_mm','tightness','thickness_mm','ease_mm','waist','physics','folded')


def palette(spec):
    if not spec.get('swatch'):return None
    boards=[o for o in swatches.boards() if not spec.get('board') or o.name==spec['board']]
    if len(boards)!=1:raise ValueError('Choose one reference palette by name')
    rows=swatches.stored(boards[0])
    n=int(spec['swatch'])
    if not 1<=n<=len(rows):raise ValueError('Choose a numbered row on the palette')
    row=rows[n-1]
    return dict(board=boards[0].name,slot=n,hex=row['hex'],shadow=row['shadow'],light=row['light'])


def color(garment,chip):
    for slot,code in zip(garment.data.materials,[chip['hex'],chip['shadow']]):
        c=swatches.from_hex(code)
        rgb=np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)
        rgba=(*rgb,1.)
        slot.diffuse_color=rgba
        shader=slot.node_tree.nodes.get('Principled BSDF')
        shader.inputs['Base Color'].default_value=rgba
    garment['pd_palette']=json.dumps(chip)


def identity(body,spec):
    rig=clothing._rig(body)
    if 'identity' in spec:
        names=spec['identity']
    else:
        names=[o.name for o in bpy.context.scene.objects if o.type=='MESH' and
               o.name.lower().split('.')[0] in {'face','head','ear','ears','eyeball','teeth','tongue','body_hands','hands'} and
               rig and clothing._rig(o)==rig]
    if not isinstance(names,list) or len(names)>32:raise ValueError('List up to 32 shared identity meshes')
    parts=list(dict.fromkeys([body]+[clothing._mesh(n) for n in names]))
    if any(clothing._rig(p)!=rig for p in parts):raise ValueError('Identity parts must use the body rig')
    return parts


def defaults(body,spec):
    stored=json.loads(body.get(PREF,'{}'))
    opts=dict(pattern='vest',fabric='cotton',physics=False)
    if spec.get('reuse',True):opts.update(stored)
    opts.update({k:spec[k] for k in OPTIONS if k in spec})
    return opts


def create(body,spec,apply):
    name=str(spec.get('name','Persona')).strip()[:48]
    if not name or bpy.data.scenes.get(name):raise ValueError('Choose a new scene name for this persona')
    parts=identity(body,spec)
    rig=clothing._rig(body)
    opts=defaults(body,spec)
    config=dict(opts,name=name+' | Outfit')
    for k in ('bones','group','faces','panel'):
        if spec.get(k):config[k]=spec[k]
    chip=palette(spec)
    if chip and config.get('panel'):raise ValueError('Use the existing panel material or generate a new pattern for this swatch')
    preview=tailor.tailor(body,config,False)
    z=np.concatenate([forms.coords(p)@np.array(p.matrix_world)[2,:3]+p.matrix_world[2][3] for p in parts])
    z*=bpy.context.scene.unit_settings.scale_length
    data=dict(identity=[p.name for p in parts],rig=rig.name if rig else '',height_m=round(float(np.ptp(z)),5),
              keys=sum(len(p.data.shape_keys.key_blocks)-1 for p in parts if p.data.shape_keys),
              palette=chip,fit=opts,faces=preview['faces'])
    if not apply:return data
    src=bpy.context.scene
    dst=bpy.data.scenes.new(name)
    cloth=None
    try:
        dst.world=src.world
        dst.frame_start=src.frame_start
        dst.frame_end=src.frame_end
        dst.render.fps=src.render.fps
        dst.render.fps_base=src.render.fps_base
        dst.unit_settings.scale_length=src.unit_settings.scale_length
        for p in parts+([rig] if rig else []):
            dst.collection.objects.link(p)
        if chip:
            board=bpy.data.objects[chip['board']]
            dst.collection.objects.link(board)
            ref=bpy.data.objects.get(board.get("paintdrop_reference",""))
            if ref and ref.type=='EMPTY':dst.collection.objects.link(ref)
        # Follow links on shared pants or jackets without copying a rest mesh.
        for item in parts:
            binding=clothing.modifier(item)
            if binding and binding.target:
                support=binding.target.get(clothing.OWNER,binding.target)
                if support not in parts:raise ValueError('Include the support for '+item.name)
                if binding.target.name not in dst.objects:dst.collection.objects.link(binding.target)
        result=tailor.tailor(body,config,True)
        cloth=bpy.data.objects[result['object']]
        if chip:color(cloth,chip)
        dst.collection.objects.link(cloth)
        guide=clothing.modifier(cloth).target
        if guide.name not in dst.objects:dst.collection.objects.link(guide)
        src.collection.objects.unlink(cloth)
        data.update(scene=dst.name,garment=cloth.name)
        dst['pd_character']=body
        dst['pd_persona']=json.dumps(data,allow_nan=False)
        if spec.get('remember'):body[PREF]=json.dumps(opts,allow_nan=False)
        return data
    except Exception:
        bpy.data.scenes.remove(dst)
        if cloth:
            guide=clothing.modifier(cloth).target
            bpy.data.objects.remove(cloth,do_unlink=True)
            clothing._release(guide)
        raise


class PAINTDROP_OT_persona(bpy.types.Operator):
    bl_idname='paintdrop.persona'
    bl_label='New Persona from Body'
    bl_options={'REGISTER','UNDO'}
    name:bpy.props.StringProperty(name='Scene name',default='Persona')
    pattern:bpy.props.EnumProperty(name='Pattern',items=[(p,p.title(),'') for p in ('vest','tee','long')])
    fabric:bpy.props.EnumProperty(name='Fabric',items=[(p,p.title(),'') for p in ('cotton','leather','silk','denim')])
    tightness:bpy.props.FloatProperty(name='Fit',default=.35,min=0,max=1)
    gap_mm:bpy.props.FloatProperty(name='Gap (mm)',default=3,min=.5,max=30)
    physics:bpy.props.BoolProperty(name='Cloth physics and shared body collider')
    board:bpy.props.StringProperty(name='Palette name')
    swatch:bpy.props.IntProperty(name='Color number (0 skips)',min=0)
    remember:bpy.props.BoolProperty(name='Remember this fit for this body')

    def invoke(self,c,event):
        for k,value in defaults(c.active_object,{}).items():
            if hasattr(self,k):setattr(self,k,value)
        if len(swatches.boards())==1:self.board=swatches.boards()[0].name
        return c.window_manager.invoke_props_dialog(self,width=390)

    def draw(self,c):
        layout=self.layout
        layout.label(text='Body active. Selected meshes share edits across scenes.')
        layout.label(text='Select only the body to find standard face and hand names.')
        for k in ('name','pattern','fabric','tightness','gap_mm','physics'):layout.prop(self,k)
        layout.prop_search(self,'board',c.scene,'objects')
        layout.prop(self,'swatch')
        layout.prop(self,'remember')

    def execute(self,c):
        from . import quick,live
        try:
            if c.mode!='OBJECT' or live.busy():raise ValueError('Return to Object Mode first')
            body=c.active_object
            spec={k:getattr(self,k) for k in self.__annotations__}
            picked=[o.name for o in c.selected_objects if o!=body and o.type=='MESH']
            if picked:spec['identity']=picked
            result=quick.run(body,dict(design=dict(spec,task='persona'),confirmed=True))
            c.window.scene=bpy.data.scenes[result['scene']]
            c.view_layer.objects.active=bpy.data.objects[result['garment']]
            return {'FINISHED'}
        except Exception as e:
            self.report({'WARNING'},str(e))
            return {'CANCELLED'}
