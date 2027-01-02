"""One compact entry point for live character operations and the Blender sidebar."""
import hashlib
import json

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
from . import clothing as cf, forms, locks, motion, portrait, tailor

from . import stance, draw19, hair19, persona19

VERSION='0.2.9'
_last_job=''
def garment_controls(obj,spec,apply):
    from . import drape18
    return drape18.controls(obj,cf._mesh(spec['body']),spec,apply=apply)


def _tool(module,fn):
    def run(obj,spec,apply):
        from importlib import import_module
        return getattr(import_module('.'+module,__package__),fn)(obj,spec,apply)
    return run

TASKS={'proportion':_tool('anatomy20','proportion'), 'extremity':_tool('anatomy20','extremity'),
       'garment':_tool('wardrobe20','garment'),'outfit_fit':_tool('wardrobe20','fit'),
       'textile':_tool('wardrobe20','textile'),'hair_studio':_tool('hair20','create'),
       'persona':persona19.create,'sketch':draw19.stroke,'hair_depth':hair19.fit,'heels':stance.pose,'tilt':stance.pose,'drape':garment_controls,'face':portrait.portrait,'expression':portrait.pose,'lock':locks.grow,
       'shirt':tailor.tailor,'tune':tailor.tune,'joints':motion.joints}
HINTS=[
    (('bake cage','game topology','production cage','bake normal'),'studio',dict(production=True)),
    (('persona','character dna'),'persona',dict(name='Persona')),
    (('flatten hair','hair depth','thin hair','hair closer','hair floats'),'hair_depth',dict(head_mesh='Face')),
    (('sculpt drawing','sculpt sketch','apply contour'),'sketch',{}),
    (('flat foot','flat feet','remove heels','reset heels'),'heels',dict(degrees=0)),
    (('heel','tiptoe'),'heels',dict(degrees=18)),
    (('tilt joint','pose offset'),'tilt',dict(bone='head',degrees=5)),
    (('thigh dip','anatomy','retopolog','quad cage','hip compression'),'studio',dict(anatomy={'hips':True})),
    (('material match','transfer material','sheet paint'),'studio',dict(surface=True)),
    (('cloth control','cloth tension','follow body'),'drape',dict(body='Body')) ,
    (('match sheet','reference check','compare sheet','studio','match reference'),'studio',{}),
    (('optimize hair','reduce hair','optimise hair'),'studio',dict(hair={})),
    (('support loop','edge loop','knee volume'),'studio',dict(loops=True,volume=True)),
    (('knuckle','fingernail','palm'),'studio',dict(hands=True)),
    (('animation clipping','check motion','gameplay clip'),'studio',dict(checks=[])),
    (('iris','pupil','eye color'),'look',dict(mode='iris')),
    (('blink','smile','frown','expression'),'expression',dict(scores={'eyeBlinkLeft':1.,'eyeBlinkRight':1.})),
    (('jaw','cheek','socket','eyelid','face','eye'),'face',dict(style='natural')),
    (('armpit','underarm','axilla','thigh','hip fold'),'joints',{}),
    (('spring','jiggle','secondary'),'rig_copy',dict(secondary=True)),
    (('finger','pivot','rig','bone'),'rig_audit',{}),
    (('extrude','lock','strand','branch'),'lock',dict(length_mm=35,lift_mm=8,auto_lift=True)),
    (('hair','groom'),'groom',{}),
    (('shirt','drape','hem','cloth','jacket'),'shirt',dict(tightness=.22,thickness_mm=1.2)),
    (('texture','paint'),'texture',{}),
    (('tear','hole','seam'),'audit',{}),
]


def route(obj,intent):
    text=intent.lower().strip()
    if any(w in text for w in ('layer hair','layered hair','hair mass','fork hair','hair crown')):
        from . import hair26
        head=hair26.head_of(obj) if hair26.KEY in obj else obj
        op='hair_layers' if hair26.names(head) else 'hair_crown'
        step=dict(op=op)
        if hair26.KEY in obj:
            step.update(locks=[obj.name])
        return dict(next=dict(action='portrait',design=dict(head=head.name,steps=[step,dict(op='hair_check')])),
                    hint='Use registered drawings for silhouette fitting. Inspect coverage and the side view before painting.')
    if any(w in text for w in ('sculpt review','review anatomy','review draft','review sculpt')):
        return dict(next=dict(action='sculpt_review',object=obj.name),hint='Review clay, angles and materials before editing.')
    if any(k in text for k in ('my drawing','my sketch','line i drew','my markup','drawn line','my annotation')):
        return dict(next=dict(action='marks'),hint='Read the latest drawing, then use design.id for its local curve.')
    from . import copilot20
    parsed=copilot20.parse(text)
    if parsed:
        return dict(next=dict(action='edit',object=obj.name,region=text),hint='Confirm with since only.')
    if not text:
        text=obj.name.lower()
    task,spec=next(((task,spec) for words,task,spec in HINTS if any(w in text for w in words)),('inspect',{}))
    tip=''
    if task=='studio':
        spec=dict(spec)
        tip='Start with body and parts. Set design.recipe to the review JSON file.'
        if 'hair' in spec:
            spec['hair']={'object':obj.name}
            tip='Choose this hair alone or include head in parts and name it under hair.scalp.'
        elif 'checks' in spec:
            tip='Set checks to inner/outer pairs and motion_file to clip JSON. List all meshes in parts.'
        elif 'surface' in spec:
            tip='Set views or recipe with reference views and include visible parts.'
        elif 'anatomy' in spec:
            tip='Select the body. Add clothing to parts and anatomy.layers. Use anatomy.quads for a retopology copy.'
    if task=='drape':
        tip='Use the garment as object and set design.body to its support mesh.'
    if task=='heels':
        tip='Start in a neutral pose. Optionally name the bound sole in design.sole. Zero restores flats.'
    if task=='shirt' and obj.get(tailor.BODY):
        task,spec='tune',dict(tightness=obj.get('_pd_tightness',.22))
        tip='Set tightness from 0 (loose) to 1 (close). Clear cached simulation first.'
    elif task=='shirt':
        spec=dict(spec)
        for fabric in ('denim','cotton','leather','silk'):
            if fabric in text:spec['fabric']=fabric
        for word,style in [('long sleeve','long'),('vest','vest'),('short sleeve','tee')]:
            if word in text:spec['pattern']=style
        tip='Body active. Set pattern (tee, vest, long), select faces or supply an open panel.'
    if task=='lock':
        tip='Select separated hair faces or set faces to polygon indices.'
    if task=='face':
        tip='Use paired Eyeball.L/R or design.eyes. For traced construction use face_eyes.'
    if task=='expression':
        channel=next((k for word,k in [('smile','mouthSmile'),('frown','mouthFrown')] if word in text),'eyeBlink')
        spec={'scores':{channel+s:1. for s in ('Left','Right')}}
    if task=='look':
        tip='Choose an eyeball with a dedicated UV material. Set iris and pupil scales, list the other eye in parts.'
    if task=='expression' and not (obj.data.shape_keys and 'eyeBlinkLeft' in obj.data.shape_keys.key_blocks):
        task,spec,tip='face',{},'Prepare expression keys first.'
    if task=='rig_copy':
        tip='Writes a temporary rigged copy. List clothing in parts and secondary.parts.'
    if task in TASKS or task=='rig_audit':
        command=dict(action='quick',object=obj.name,design=dict(task=task,**spec))
    else:
        command=dict(action=task,object=obj.name)
        if spec:
            command['design']=spec
    return dict(next=command,hint=tip)


def revision(obj,spec,measured=None):
    """Include geometry, masks, key mix and referenced meshes in preview validity."""
    h=hashlib.blake2s(digest_size=10)
    h.update(json.dumps(spec,sort_keys=True,allow_nan=False).encode())
    h.update(str(bpy.context.scene.unit_settings.scale_length).encode())
    names=[obj.name]
    if spec['task']=='extremity':
        # Finger geometry depends on the joint paths and sole landmarks.
        # Hash the complete plan instead of traversing every skin slot twice.
        from . import digits20
        plans=digits20.blueprints(obj,spec)
        if measured is not None:measured.extend(plans)
        h.update(json.dumps(plans,sort_keys=True,allow_nan=False,default=lambda x:x.tolist()).encode())
    if spec['task']=='hair_studio' and spec.get('head_mesh'):names.append(spec['head_mesh'])
    if spec['task'] in ('textile','garment','outfit_fit'):
        from . import wardrobe20
        h.update(wardrobe20.stamp(obj,spec))
    if spec['task']=='proportion' and 'centers' not in spec:
        from . import anatomy20
        if spec.get('region') in anatomy20.FACE:names+=list(spec.get('eyes',['Eyeball.L','Eyeball.R']))
    if spec['task']=='persona':
        names.extend(p.name for p in persona19.identity(obj,spec) if p!=obj)
        h.update(str((persona19.palette(spec),persona19.defaults(obj,spec))).encode())
    if spec['task']=='hair_depth':names.append(spec['head_mesh'])
    if spec['task']=='sketch':
        mark=draw19.mark_for(obj,spec)
        h.update((mark.uid+mark.record).encode())
        h.update(forms.field(draw19.evaluated(obj).data.vertices).tobytes())
    if spec['task']=='drape':names.append(spec['body'])
    if spec['task']=='heels' and cf._rig(obj):
        sole=stance._target(cf._rig(obj),spec)
        from . import toe_roll
        names.extend(p.name for p in toe_roll.meshes(obj,cf._rig(obj),sole) if p!=obj)
    if spec.get('panel'):
        names.append(spec['panel'])
    if spec['task']=='face' and 'centers' not in spec:
        names+=list(spec.get('eyes',['Eyeball.L','Eyeball.R']))
    names+=list(spec.get('avoid',[]))
    if len(names)>(34 if spec['task']=='persona' else 12):
        raise ValueError('Too many guides')
    for name in names:
        p=cf._mesh(name)
        mesh=p.data
        if len(mesh.vertices)>180000:
            raise ValueError('Isolate a part under 180k vertices')
        h.update(str((p.session_uid,mesh.session_uid,p.matrix_world[:],[(m.type,m.name,m.show_viewport) for m in p.modifiers])).encode())
        h.update(forms.coords(p).tobytes())
        if mesh.shape_keys:
            for k in mesh.shape_keys.key_blocks:
                h.update(str((k.name,k.value,k.mute,k.vertex_group)).encode())
                if spec['task']=='face':
                    h.update(forms.field(k.data).tobytes())
        h.update(forms.faces(p).tobytes())
        h.update(forms.field(mesh.polygons,'select',1,'?').tobytes())
        if spec['task']=='tune' and p.get('pd_masks'):
            h.update(str(p.get('_pd_tightness')).encode())
            for name in p['pd_masks']:
                h.update(forms.weights(p,name).tobytes())
        for g in ('group','protect','hem_group'):
            if spec.get(g) and p.vertex_groups.get(spec[g]):
                h.update(forms.weights(p,spec[g]).tobytes())
        if mesh.attributes.get('.sculpt_mask'):
            h.update(forms.field(mesh.attributes['.sculpt_mask'].data,'value',1).tobytes())
        rig=cf._rig(p)
        if rig:
            if spec['task'] in ('tilt','heels'):
                h.update(str(stance.stamp(rig)).encode())
            h.update(str([(b.name,tuple(b.head_local),tuple(b.tail_local)) for b in rig.data.bones]).encode())
            h.update(str(rig.matrix_world[:]).encode())
        needs_skin=spec['task'] in ('hair_studio','garment','persona') or spec.get('pattern') in ('tee','vest','long')
        if spec['task']=='proportion':
            from . import anatomy20
            # The rig-space torso field only reads joint positions, the rest
            # mix, orientation and explicit masks. Finger and limb edits also
            # need per-vertex binding and the generated digit anchors.
            needs_skin=not (rig and spec.get('region') in anatomy20.TRUNK)
            h.update(str((p.get('pd_forward'),p.get('pd_extremity'),p.get('pd_hand_joints'))).encode())
        if needs_skin:
            # Include skin weights without formatting a string per vertex.
            import array
            h.update(str([(k.index,k.name) for k in p.vertex_groups]).encode())
            slots=array.array('I')
            weights=array.array('f')
            for vert in mesh.vertices:
                for g in vert.groups:
                    slots.append(g.group)
                    weights.append(g.weight)
                slots.append(0xffffffff)
            h.update(slots)
            h.update(weights)
    return h.hexdigest()


def run(obj,data):
    spec=dict(data.get('design',{}))
    task=spec.setdefault('task','route')
    if task=='route':
        return route(obj,data.get('region') or spec.get('intent',''))
    if task=='expression' and spec.get('score_file'):
        from .landmarks import read
        spec['landmarker']=read(bpy.path.abspath(spec['score_file']))
    cf._mesh(obj.name)
    if task=='quality':
        from . import inspector20
        return inspector20.review(obj,data)
    if task=='rig_audit':
        return motion.audit(obj,spec)
    if task not in TASKS:
        raise ValueError('Choose route, quality, rig_audit or '+', '.join(TASKS))
    if not cf.single_source(obj):
        raise ValueError('Use the original local mesh with no linked duplicates')
    measured=[]
    stamp=revision(obj,spec,measured)
    apply=data.get('confirmed') is True
    if data.get('since') and stamp!=data['since']:
        return dict(state='changed',note='Preview again with the new selection or sculpt')
    if task=='extremity':
        from . import digits20
        result=digits20.build(obj,spec,apply,measured)
    else:result=TASKS[task](obj,spec,apply)
    if apply:
        if task in ('proportion','face','persona','extremity','joints') and not spec.get('draft_only'):
            result['visual_review']=dict(state='awaiting_review',action='sculpt_review',object=obj.name)
        return dict(state='applied',**result)
    return dict(state='preview',since=stamp,**result)


class PAINTDROP_OT_quick(bpy.types.Operator):
    bl_idname='paintdrop.quick'
    bl_label='Paintdrop Character Tools'
    bl_options={'REGISTER','UNDO'}
    task: StringProperty(options={'HIDDEN'})
    style: EnumProperty(name='Shape',items=[(k,k.title(),'') for k in portrait.STYLES])
    strength: FloatProperty(name='Strength',min=.01,max=1.,default=.72)
    fold: FloatProperty(name='Underarm fold',min=0.,max=1.,default=.65)
    tilt: FloatProperty(name='Outer corner tilt',min=-.045,max=.045,default=0.,precision=3)
    expressions: BoolProperty(name='Create expression controls',default=True)
    left: StringProperty(name='Left eye',default='Eyeball.L')
    right: StringProperty(name='Right eye',default='Eyeball.R')
    length_mm: FloatProperty(name='Length (mm)',min=1,max=400,default=35)
    lift_mm: FloatProperty(name='Lift (mm)',min=.5,max=100,default=8)
    curl_mm: FloatProperty(name='Bend (mm)',min=-100,max=100,default=3)
    auto_lift: BoolProperty(name='Try extra lift on contact',default=True)
    depth_ratio: FloatProperty(name='Strand depth ratio',min=.08,max=1,default=.26)
    head_mesh: StringProperty(name='Face guide',default='Face')
    gap_mm_hair: FloatProperty(name='Root clearance (mm)',default=3.,min=.2,max=25)
    limit_mm: FloatProperty(name='Max travel (mm)',default=10.,min=.1,max=30)
    obstacle: StringProperty(name='Avoid mesh (optional)')
    segments: IntProperty(name='Segments',min=3,max=16,default=6)
    tightness: FloatProperty(name='Tightness',min=0,max=1,default=.22)
    gap_mm: FloatProperty(name='Hem gap (mm)',min=.5,max=30,default=3.)
    ease_mm: FloatProperty(name='Ease (mm)',min=0,max=30,default=4.)
    thickness_mm: FloatProperty(name='Thickness (mm)',min=.1,max=10,default=1.2)
    rings: IntProperty(name='Hem rings',min=1,max=8,default=2)
    physics: BoolProperty(name='Simulate cloth',default=True)
    secondary: BoolProperty(name='Add missing secondary bones',default=False)
    settle_frames: IntProperty(name='Shirt settling frames',min=0,max=48,default=0)
    score_file: StringProperty(name='Landmarker JSON',subtype='FILE_PATH')
    recipe: StringProperty(name='Studio recipe (.json)',subtype='FILE_PATH')
    layout_mode: EnumProperty(name='Image layout',items=[('single','Front',''),('turn_left','Front / facing left / back',''),('turn_right','Front / facing right / back','')])
    reference: StringProperty(name='Reference image',subtype='FILE_PATH')
    profile: StringProperty(name='Shared profile (optional)',maxlen=64)
    watch: BoolProperty(name='Review after edits',default=False)
    fit_selected: BoolProperty(name='Allow corrections on active mesh',default=False)
    branches: IntProperty(name='Forks per lock',min=0,max=2,default=0)
    pattern: EnumProperty(name='Cut',items=[('selection','Selection or panel',''),('tee','Short sleeves',''),('vest','Vest',''),('long','Long sleeves','')])
    fabric: EnumProperty(name='Fabric',items=[(k,k.title(),'') for k in ('cotton','denim','leather','silk')])
    folded: BoolProperty(name='Raised seams and hems',default=True)
    reduction: FloatProperty(name='Target reduction',min=0,max=.6,default=.4,subtype='FACTOR')
    scalp: StringProperty(name='Head mesh (optional)')
    hands: BoolProperty(name='Refine palms, fingers and nails',default=False)
    loops: BoolProperty(name='Add support rings',default=True)
    relax: BoolProperty(name='Reduce extreme shoulder and hip stretch',default=False)
    volume: BoolProperty(name='Pose volume response',default=True)
    panel: StringProperty(name='Existing panel (optional)')
    material: StringProperty(name='Fabric (optional)')
    group: StringProperty(name='Body mask (optional)')
    degrees: FloatProperty(name='Angle (degrees, 0 resets)',min=-120,max=120,default=18.)
    roll: BoolProperty(name='Level forefoot if toe bones are missing',default=True)
    sole: StringProperty(name='Shoe sole (auto if blank)')
    bone: StringProperty(name='Pose bone',default='head')
    axis: EnumProperty(name='Axis',items=[(a,a,'Armature axis') for a in 'XYZ'])
    body: StringProperty(name='Body or underlayer',default='Body')
    tension: FloatProperty(name='Tension',min=0,max=1,default=.55)
    looseness: FloatProperty(name='Looseness',min=0,max=1,default=.2)
    weight: FloatProperty(name='Weight',min=0,max=1,default=.45)
    transfer: BoolProperty(name='Match materials to reference',default=False)
    hips: BoolProperty(name='Correct raised thighs',default=True)
    flow_export: BoolProperty(name='Include rest GLB (skin and morphs)',default=False)
    flow_quads: IntProperty(name='Approximate cage quads',min=200,max=50000,default=8000)
    flow_target: IntProperty(name='Triangle ceiling with selected parts',min=650,max=150000,default=120000)
    flow_rings: IntProperty(name='Region contours',min=0,max=3,default=2)
    flow_res: EnumProperty(name='Atlas',items=[(str(s),str(s),'') for s in (256,512,1024,2048)],default='1024')
    quads: IntProperty(name='Quad cage target (0 skips)',min=0,max=30000,default=0)
    guides: BoolProperty(name='Finger and face guides',default=False)
    face_mesh: StringProperty(name='Face (optional)')
    hand_mesh: StringProperty(name='Hand mesh (optional)')
    follow: BoolProperty(name='Follow sculpted layers',default=True)
    creature: BoolProperty(name='Creature anatomy',default=False)
    motion_file: StringProperty(name='Clip JSON (optional)',subtype='FILE_PATH')
    fields={'production':('flow_quads','flow_target','flow_rings','flow_res','flow_export'),
            'heels':('degrees','sole','roll'),'tilt':('bone','axis','degrees'),
            'anatomy':('hips','quads','creature','guides','face_mesh','left','right','hand_mesh'),
            'drape':('body','tension','looseness','thickness_mm','weight'),
            'contact':('motion_file','follow','tension','looseness','thickness_mm','weight'),
            'studio':('recipe','reference','layout_mode','fit_selected','transfer','watch','profile'),'reduce':('reduction','scalp'),'articulate':('loops','volume','relax','hands'),
            'shirt':('pattern','panel','material','fabric','folded','group','tightness','gap_mm','ease_mm','thickness_mm','rings','physics'),
            'tune':('tightness',),'expression':('score_file',),
            'face':('style','left','right','strength','tilt','expressions'),
            'hair_depth':('head_mesh','strength','gap_mm_hair','limit_mm'),
            'lock':('depth_ratio','length_mm','lift_mm','curl_mm','segments','branches','obstacle','auto_lift'),
            'joints':('strength','fold'),'rig_copy':('secondary','settle_frames')}

    def draw(self,context):
        for k in self.fields.get(self.task,()):
            if self.task=='anatomy' and self.creature and k not in ('quads','creature'):continue
            if k in ('head_mesh','scalp','face_mesh','hand_mesh','panel','left','right','material','obstacle','sole','body'):
                self.layout.prop_search(self,k,bpy.data,'materials' if k=='material' else 'objects')
            elif k=='bone' and cf._rig(context.active_object):
                self.layout.prop_search(self,k,cf._rig(context.active_object).data,'bones')
            elif k=='group':
                self.layout.prop_search(self,k,context.active_object,'vertex_groups')
            else:
                self.layout.prop(self,k)
        if self.task=='studio':
            self.layout.label(text='Choose a recipe or a reference image.')
            self.layout.label(text='A recipe defines its own correction permissions.')
        if self.task=='heels':
            self.layout.label(text='Neutral rig, 0 to 42 degrees. 0 restores flats.')
        if self.task in ('contact','anatomy'):
            self.layout.label(text='Active body and selected clothes. Writes a copy.')
        if self.task=='shirt':
            self.layout.label(text='Creates a copy. Play from the first frame.')
        if self.task=='rig_copy':
            self.layout.label(text='Fits hips and fingertips on a separate copy.')

    def invoke(self,context,event):
        if self.task=='hair_depth':self.strength=.38
        if self.task=='tune':
            self.tightness=context.active_object.get('_pd_tightness',.22)
        if self.task in self.fields:
            return context.window_manager.invoke_props_dialog(self,width=390)
        return self.execute(context)

    def execute(self,context):
        from . import live,after
        try:
            if context.mode!='OBJECT' or live.busy():
                raise ValueError('Finish your stroke and return to Object Mode')
            obj=context.active_object
            if not obj or obj.type!='MESH':
                raise ValueError('Select an active mesh')
            spec={k:getattr(self,k) for k in self.fields.get(self.task,())}
            if self.task=='face':
                spec['eyes']=[spec.pop('left'),spec.pop('right')]
            if self.task=='hair_depth':
                spec['gap_mm']=spec.pop('gap_mm_hair')
            if self.task=='lock':
                obstacle=spec.pop('obstacle')
                spec['avoid']=[obstacle] if obstacle else []
            global _last_job
            if self.task in ('studio','reduce','articulate','anatomy','contact','production'):
                parts=[p.name for p in context.selected_objects if p!=obj and p.type=='MESH']
                if self.task=='studio':
                    if bool(self.recipe)==bool(self.reference):
                        raise ValueError('Select either a recipe or a reference image')
                    spec=dict(recipe=self.recipe) if self.recipe else dict(
                        views=[dict(view='front',reference=self.reference,layout=self.layout_mode)],auto=[obj.name] if self.fit_selected else [])
                    if self.transfer:spec['surface']=True
                    spec['watch']=self.watch
                    if self.profile:spec['profile']=self.profile
                elif self.task=='anatomy':
                    opt=dict(type='creature' if self.creature else 'human',hips=self.hips and not self.creature,layers=parts)
                    if self.quads:opt['quads']=self.quads
                    spec=dict(anatomy=opt)
                    if not self.creature:
                        opt['guides']=self.guides
                        if self.face_mesh:
                            opt['face']=self.face_mesh
                            opt['eyes']=[self.left,self.right]
                        if self.hand_mesh:opt['hand_mesh']=self.hand_mesh
                        opt['layers']=[n for n in parts if n not in (self.face_mesh,self.hand_mesh,self.left,self.right)]
                        for name in [self.hand_mesh,self.face_mesh]+opt.get('eyes',[]):
                            if name and name!=obj.name and name not in parts:parts.append(name)
                elif self.task=='production':
                    spec=dict(production=dict(quads=self.flow_quads,rings=self.flow_rings,
                                             resolution=int(self.flow_res),target=self.flow_target,export=self.flow_export))
                elif self.task=='contact':
                    if not parts:raise ValueError('Also select the clothes to fit')
                    file=spec.pop('motion_file')
                    spec=dict(drape=dict(spec,garments=parts))
                    if file:spec['motion_file']=bpy.path.abspath(file)
                elif self.task=='reduce':
                    parts=[self.scalp] if self.scalp else []
                    spec=dict(hair=dict(object=obj.name,scalp=self.scalp,reduction=self.reduction,
                                        avoid=parts))
                result=live.dispatch(dict(action='studio',object=obj.name,parts=parts,design=spec))
                _last_job=result['job']
            elif self.task=='rig_copy':
                parts=[p.name for p in context.selected_objects if p!=obj and p.type=='MESH']
                clothes=[p.name for p in context.selected_objects if p.type=='MESH' and p.get(tailor.BODY)==obj]
                options=dict(joint_fit=True,response=True,settle_frames=self.settle_frames,
                             secondary={'parts':[obj.name]+clothes} if self.secondary else False,
                             response_parts=clothes,clearance_pairs=[[obj.name,n] for n in clothes])
                result=live.dispatch(dict(action='rig_copy',object=obj.name,parts=parts,design=options))
                _last_job=result['job']
            else:
                result=run(obj,dict(design=dict(task=self.task,**spec),confirmed=True))
                if result.get('state')=='applied':
                    after.changed()
            self.report({'INFO'},str(result)[:320])
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'},str(exc)[:240])
            return {'CANCELLED'}


def latest():
    from . import live
    if _last_job and _last_job in live._jobs:
        return live.status(_last_job)
    return {}


class PAINTDROP_OT_archive(bpy.types.Operator):
    bl_idname='paintdrop.archive'
    bl_label='Keep Versioned Copy'
    bl_description='Choose your version library folder. Always writes a new file'
    directory: StringProperty(subtype='DIR_PATH')
    job: StringProperty(options={'HIDDEN'})
    def invoke(self,context,event):
        if not self.directory and bpy.data.filepath:
            self.directory=bpy.path.abspath('//')
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self,context):
        from pathlib import Path
        import shutil
        from . import live
        try:
            if not self.directory or live.busy() or context.mode!='OBJECT':
                raise ValueError('Choose a library folder in Object Mode')
            dest=Path(bpy.path.abspath(self.directory)).resolve()
            if dest.name!=VERSION:
                dest=dest/VERSION
            dest.mkdir(parents=True,exist_ok=True)
            title=Path(bpy.data.filepath).stem or 'Character'
            if self.job:
                info=live.status(self.job)
                if info.get('state')!='ready' or not info.get('copy'):
                    raise ValueError('Wait until the rig copy is ready')
                title+=' - studio' if live._jobs[self.job]['options']['action']=='studio' else ' - rigged'
            path=dest/(title+'.blend')
            revision=1
            while path.exists() or path.is_symlink() or (self.job and (path.with_suffix('.json').exists() or path.with_suffix('.glb').exists() or path.with_suffix('.proof').exists())):
                revision+=1
                path=dest/(title+f' ({revision}).blend')
            if self.job:
                with open(info['copy'],'rb') as src, path.open('xb') as out:
                    shutil.copyfileobj(src,out)
                with open(info['report'],'rb') as src, path.with_suffix('.json').open('xb') as out:
                    shutil.copyfileobj(src,out)
                if info.get('glb'):
                    with open(info['glb'],'rb') as src, path.with_suffix('.glb').open('xb') as out:
                        shutil.copyfileobj(src,out)
                if info.get('proof'):
                    images=path.with_suffix('.proof')
                    images.mkdir()
                    for item in live._jobs[self.job]['path'].glob('*.png'):
                        shutil.copyfile(item,images/item.name)
            elif 'FINISHED' not in bpy.ops.wm.save_as_mainfile(filepath=str(path),copy=True,compress=True,relative_remap=True):
                raise ValueError('Blender could not save this copy')
            self.report({'INFO'},'Saved '+str(path))
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'},str(exc)[:200])
            return {'CANCELLED'}


class PAINTDROP_PT_quick(bpy.types.Panel):
    bl_label='Character Tools · '+VERSION
    bl_space_type='VIEW_3D'
    bl_region_type='UI'
    bl_category='Paintdrop'
    bl_options={'DEFAULT_CLOSED'}

    def draw(self,context):
        layout=self.layout
        obj=context.active_object
        if context.mode=='OBJECT':
            from . import versions21
            versions21.draw(layout,context)
            layout.operator('paintdrop.archive',text='Save Versioned Copy').job=''
            from . import studio_watch
            watch=studio_watch.info()
            if watch['watching']:
                layout.operator('paintdrop.stop_review',text='Stop Automatic Reviews',icon='PAUSE')
                if watch['full']:
                    layout.label(text='Review queue full',icon='INFO')
                    from . import live
                    for k,j in live._jobs.items():
                        if k==watch['job'] or k==live.follow.key or j['proc'].poll() is None:continue
                        row=layout.row(align=True)
                        row.label(text=j['name'][:18]+' / '+j['options']['action'])
                        if live.status(k).get('copy'):
                            row.operator('paintdrop.archive',text='Keep').job=k
                        row.operator('paintdrop.dismiss_result',text='',icon='X').job=k
                elif watch['pending']:layout.label(text='Review pending after edits')
            elif watch['warning']:
                layout.label(text=watch['warning'][:55],icon='INFO')
            info=latest()
            if info.get('state')=='ready':
                layout.operator('paintdrop.archive',text='Keep Reviewed Copy').job=_last_job
                if info.get('warning'):layout.label(text=info['warning'],icon='INFO')
                if 'triangles' in info:layout.label(text=f"{info['triangles']:,} triangles")
                for key,label in [('strain','Blender'),('linear_strain','Linear skin')]:
                    counts=info.get(key)
                    if not counts:continue
                    bad=[(n,k) for k,n in counts.items() if n is not None]
                    if len(bad)!=len(counts):
                        layout.label(text=label+' / incomplete pose checks',icon='ERROR')
                    if bad:
                        n,pose=max(bad)
                        layout.label(text=(f'{label} / {pose} / {n} extreme edges' if n else
                                           f'{label} / {len(bad)} poses within limits'),
                                     icon='INFO' if n else 'CHECKMARK')
                if info.get('warnings'):layout.label(text='Review binding warnings in the report',icon='ERROR')
                if info.get('proof'):
                    from . import live
                    job=live._jobs[_last_job]
                    if job['options'].get('design',{}).get('profile') and not job.get('rated') and info.get('edits'):
                        layout.operator('paintdrop.remember',text='Remember Approved Settings')
                    layout.operator('paintdrop.show_proof',text='View Sheet Comparison',icon='IMAGE_DATA')
            elif info.get('state')=='failed':
                layout.label(text=str(info.get('error','Rig job failed'))[:62],icon='ERROR')
            elif info.get('state')=='running':
                layout.label(text='Reviewing isolated copy...',icon='TIME')
        if not obj or obj.type!='MESH' or context.mode!='OBJECT':
            layout.label(text='Select a mesh in Object Mode')
            layout.label(text='For cloth or hair select faces first')
            return
        def button(task,text):
            layout.operator('paintdrop.quick',text=text).task=task
        button('face','Shape Face and Eyelids')
        if obj.data.shape_keys:
            keys=obj.data.shape_keys.key_blocks
            for key in keys:
                if key.name.startswith('PD | Face '):
                    layout.prop(key,'value',text=key.name[5:],slider=True)
            for name in ('eyeBlinkLeft','eyeBlinkRight','jawOpen','mouthSmileLeft','mouthSmileRight'):
                if name in keys:
                    layout.prop(keys[name],'value',text=name,slider=True)
            if 'eyeBlinkLeft' in keys:
                button('expression','Import Expression Scores')
        layout.separator()
        layout.label(text='Select faces, then exit Edit Mode')
        button('lock','Extrude Hair Locks')
        button('hair_depth','Fit Hair Depth to Face')
        if obj.data.shape_keys:
            for k in obj.data.shape_keys.key_blocks:
                if k.name.startswith('PD | Hair depth'):layout.prop(k,'value',text='Hair depth',slider=True)
        button('shirt','Make Fitted Shirt')
        layout.operator('paintdrop.persona',icon='SCENE_DATA')
        if obj.get(tailor.BODY):
            button('tune','Adjust Shirt Tightness')
            for m in obj.modifiers:
                if m.type=='SOLIDIFY':
                    layout.prop(m,'thickness')
                if m.name=='PD | Hem lock':
                    layout.prop(m,'offset',text='Hem gap')
            layout.label(text='Weight Paint the PD masks to tune fit')
        layout.separator()
        button('drape','Adjust Garment Fit')
        button('contact','Fit Through Motion on Copy')
        layout.separator()
        button('studio','Compare With Reference')
        button('anatomy','Anatomy and Quad Cage on Copy')
        button('production','Bake Production Cage on Copy')
        if any(m.type=='ARMATURE' and m.object for m in obj.modifiers):
            button('heels','Fit Heels or Restore Flats')
            button('tilt','Offset a Joint')
        button('reduce','Optimize Hair on Copy')
        button('articulate','Joint and Hand Pass on Copy')
        button('rig_audit','Check Rig')
        button('joints','Add Shoulder and Hip Response')
        button('rig_copy','Fit Bones on Rigged Copy')


class PAINTDROP_OT_show_proof(bpy.types.Operator):
    bl_idname='paintdrop.show_proof'
    bl_label='View Studio proof'
    def execute(self,context):
        path=latest().get('proof')
        if not path:return {'CANCELLED'}
        img=bpy.data.images.load(path,check_existing=True)
        img.pack()
        context.area.type='IMAGE_EDITOR'
        context.area.spaces.active.image=img
        return {'FINISHED'}


class PAINTDROP_OT_stop_review(bpy.types.Operator):
    bl_idname='paintdrop.stop_review'
    bl_label='Stop Automatic Reviews'
    def execute(self,context):
        from . import studio_watch
        studio_watch.stop()
        return {'FINISHED'}


class PAINTDROP_OT_remember(bpy.types.Operator):
    bl_idname='paintdrop.remember'
    bl_label='Remember approved settings for this profile'
    bl_description='Save measured fit and color limits for later reviews. No images or meshes are stored'
    job: StringProperty(options={'HIDDEN'})
    def invoke(self,context,event):
        self.job=_last_job
        return context.window_manager.invoke_confirm(self,event)
    def execute(self,context):
        from . import live
        try:
            live.dispatch(dict(action='feedback',job=self.job,confirmed=True))
        except Exception as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class PAINTDROP_OT_dismiss_result(bpy.types.Operator):
    bl_idname='paintdrop.dismiss_result'
    bl_label='Discard temporary result and its rollback data?'
    bl_description='Keep any wanted copies first. Saved files and live scene edits stay in place'
    job: StringProperty(options={'HIDDEN'})
    def invoke(self,context,event):
        return context.window_manager.invoke_confirm(self,event)
    def execute(self,context):
        from . import live
        if self.job not in live._jobs or self.job==live.follow.key or live.status(self.job)['state']=='running':
            return {'CANCELLED'}
        live.forget(self.job)
        return {'FINISHED'}


CLASSES=(persona19.PAINTDROP_OT_persona,PAINTDROP_OT_dismiss_result,PAINTDROP_OT_remember,PAINTDROP_OT_stop_review,PAINTDROP_OT_show_proof,PAINTDROP_OT_quick,PAINTDROP_OT_archive,PAINTDROP_PT_quick)
