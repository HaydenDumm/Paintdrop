"""Surface notes and proposed contour lines. Annotations never touch mesh attributes."""
import functools
import json
import math
import uuid

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, PointerProperty, StringProperty
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import closest_point_on_tri
from bpy_extras import view3d_utils as view

_handler = None
_active = None
MAX_POINTS = 128
MAX_NOTES = 128
COLORS = {'SURFACE': (.03, .92, 1., 1.), 'CONTOUR': (1., .47, .055, 1.)}


class PD_Mark(bpy.types.PropertyGroup):
    target: PointerProperty(type=bpy.types.Object)
    uid: StringProperty()
    mode: StringProperty()
    label: StringProperty(name='What should change?', maxlen=240)
    record: StringProperty()


def counts(me):
    return [len(me.vertices), len(me.polygons), len(me.loops)]


def weights(v, where):
    a,b,c=v
    u,w,p=b-a,c-a,where-a
    normal=u.cross(w)
    den=normal.length_squared
    if den<=1.e-24:return None
    x=p.cross(w).dot(normal)/den
    y=u.cross(p).dot(normal)/den
    return [1.-x-y,x,y]


def anchor(me,index,hit):
    """Choose a real triangle on an evaluated polygon, including concave n-gons."""
    if index is None or not 0<=index<len(me.polygons):return None
    poly=me.polygons[index]
    ring=list(poly.vertices)
    if len(ring)==3:
        tris=[ring]
    elif len(ring)==4:
        # Blender may choose either diagonal on a non-planar quad.
        tris=[[ring[i],ring[(i+1)%4],ring[(i+2)%4]] for i in range(4)]
    else:
        if len(ring)>256:return None
        from mathutils.geometry import tessellate_polygon
        tris=[[ring[i] for i in tri] for tri in tessellate_polygon([[me.vertices[i].co.copy() for i in ring]])]
    result=None
    dist=float('inf')
    for tri in tris:
        v=[me.vertices[i].co for i in tri]
        pt=closest_point_on_tri(hit,*v)
        loss=(hit-pt).length_squared
        if loss>=dist:continue
        w=weights(v,pt)
        if w is not None:
            result=[index,tri,w,[0.,0.,0.]]
            dist=loss
    return result


def point(me,a):
    i,tri,w,offset=a
    if i<0 or i>=len(me.polygons):return None
    face=me.polygons[i].vertices
    if any(k<0 or k>=len(me.vertices) or k not in face for k in tri):return None
    p=Vector(offset)
    for k,t in zip(tri,w):p+=me.vertices[k].co*t
    return p


@functools.lru_cache(maxsize=MAX_NOTES)
def decode(record):
    return json.loads(record)


def resolve(mark,evaluated):
    data=decode(mark.record)
    if counts(evaluated.data)!=data['mesh']:return None
    points=[point(evaluated.data,a) for a in data['anchors']]
    if any(p is None for p in points):return None
    return points


def pick_indices(n,limit):
    if n<=limit:return range(n)
    return [round(i*(n-1)/(limit-1)) for i in range(limit)]


def report(data):
    """Report the latest marks first. Coordinates are evaluated object-local units."""
    spec=data.get('design') or {}
    scene=bpy.context.scene
    graph=bpy.context.evaluated_depsgraph_get()
    obj_name=data.get('object')
    uid=spec.get('id')
    marks=[m for m in reversed(list(scene.pd_marks)) if (not obj_name or (m.target and m.target.name==obj_name))
           and (not uid or uid==m.uid)]
    detailed=data.get('detail') or uid
    result=[]
    for m in marks[:8]:
        obj=m.target
        row={'id':m.uid,'object':obj.name if obj else None,'kind':m.mode.lower()}
        result.append(row)
        if m.label:row['note']=m.label
        if not obj or obj.type!='MESH' or obj.name not in scene.objects:
            row['state']='missing'
            continue
        if obj.mode=='EDIT':
            row['state']='finish edit mode'
            continue
        obj_eval=obj.evaluated_get(graph)
        points=resolve(m,obj_eval)
        if not points:
            row['state']='topology changed, redraw'
            continue
        center=Vector([(min(x)+max(x))*.5 for x in zip(*points)])
        radius=max((p-center).length for p in points)
        rounded=lambda p:[round(x,6) for x in p]
        row.update(points=len(points),center=rounded(center),radius=round(radius,6))
        if detailed:
            doc=decode(m.record)
            row['curve']=[rounded(points[i]) for i in pick_indices(len(points),48)]
            row['view_direction_at_draw']=doc['direction']
            row['frame_at_draw']=doc['frame']
            if spec.get('anchors'):
                row['attachments']=doc['anchors']
    return dict(space='evaluated local',frame=scene.frame_current,total=len(marks),marks=result)


def store(scene,obj,mode,anchors,direction,label,mesh_counts):
    if len(scene.pd_marks)>=MAX_NOTES:raise ValueError('Remove a drawing first')
    if not anchors or len(anchors)>MAX_POINTS:raise ValueError('Invalid drawing')
    doc=json.dumps(dict(mesh=mesh_counts,anchors=anchors,frame=scene.frame_current,
                        direction=[round(x,6) for x in direction]),separators=(',',':'),allow_nan=False)
    mark=scene.pd_marks.add()
    mark.uid=uuid.uuid4().hex[:10]
    mark.target=obj
    mark.mode=mode
    mark.label=label
    mark.record=doc
    return mark


def draw_line(coords,color):
    if not coords:return
    import gpu
    from gpu_extras.batch import batch_for_shader
    shader=gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    shader.bind()
    shader.uniform_float('viewportSize',gpu.state.viewport_get()[2:])
    if len(coords)==1:coords=coords*2
    batch=batch_for_shader(shader,'LINE_STRIP',{'pos':coords})
    for width,tint in ((5.,(.012,.021,.039,1.)),(2.8,color)):
        shader.uniform_float('lineWidth',width)
        shader.uniform_float('color',tint)
        batch.draw(shader)


def overlay():
    context=bpy.context
    scene=context.scene
    if not scene or not scene.pd_show_marks or not context.region_data:return
    if not len(scene.pd_marks) and not _active:return
    import gpu
    graph=context.evaluated_depsgraph_get()
    rv=context.region_data
    inv=rv.view_matrix.inverted_safe()
    front=inv.col[2].xyz
    eye=inv.translation
    scale=1./max(1.,context.region.height)
    def lines(coords,mode):
        if not coords:return
        def toward(p):
            if rv.is_perspective:return p+(eye-p)*(.85*scale)
            return p+front*(max(.01,rv.view_distance)*1.6*scale)
        coords=[toward(p) for p in coords]
        if len(coords)==1:
            size=(max(.01,rv.view_distance) if not rv.is_perspective else (eye-coords[0]).length)*6*scale
            p=coords[0]
            coords=[p+size*(math.sin(i*math.pi/8)*inv.col[0].xyz+math.cos(i*math.pi/8)*inv.col[1].xyz) for i in range(17)]
        draw_line(coords,COLORS[mode])
    depth=gpu.state.depth_test_get()
    blend=gpu.state.blend_get()
    try:
        gpu.state.blend_set('ALPHA')
        for m in scene.pd_marks:
            obj=m.target
            if not obj or obj.type!='MESH' or obj.mode=='EDIT' or not obj.visible_get(viewport=context.space_data):continue
            try:
                ob=obj.evaluated_get(graph)
                pts=resolve(m,ob)
                if pts:
                    gpu.state.depth_test_set('LESS_EQUAL' if m.mode=='SURFACE' else 'NONE')
                    lines([ob.matrix_world@p for p in pts],m.mode)
            except (ReferenceError,ValueError,TypeError,KeyError,IndexError):
                continue
        if _active and _active['area']==context.area.as_pointer():
            gpu.state.depth_test_set('NONE')
            lines(_active['preview'],_active['mode'])
    finally:
        gpu.state.depth_test_set(depth)
        gpu.state.blend_set(blend)


class PAINTDROP_OT_draw_note(bpy.types.Operator):
    bl_idname='paintdrop.draw_note'
    bl_label='Draw on Model'
    bl_description='Click for a pin or drag for a line. Release to save each mark and keep drawing. Ctrl+Z undoes one mark. Esc or right-click finishes'
    bl_options={'UNDO','BLOCKING'}

    @classmethod
    def poll(cls,context):
        return context.area and context.area.type=='VIEW_3D' and context.mode in ('OBJECT','SCULPT') and not _active

    def invoke(self,context,event):
        global _active
        if context.space_data.region_quadviews:
            self.report({'WARNING'},'Use a single viewport for drawing')
            return {'CANCELLED'}
        self.region=next(r for r in context.area.regions if r.type=='WINDOW')
        self.view=context.space_data.region_3d
        self.saved_ids=[]
        self.mode=context.scene.pd_mark_mode
        self.frame=context.scene.frame_current
        self.area=context.area.as_pointer()
        context.scene.pd_show_marks=True
        _active={'area':self.area,'preview':[],'mode':self.mode}
        self.reset_stroke(context)
        context.window.cursor_modal_set('PAINT_BRUSH')
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def reset_stroke(self,c):
        # Pick a new surface and contour origin on the next press.
        self.target=None
        self.tree=None
        self.samples=[]
        self.off_mesh=False
        _active['preview']=[]
        c.area.header_text_set('Click or drag to draw   |   Ctrl+Z undo mark   |   Esc, Enter or right-click to finish')
        c.area.tag_redraw()

    def start(self,c,origin,ray):
        dg=c.evaluated_depsgraph_get()
        if c.scene.pd_active_only or c.mode=='SCULPT':
            self.target=c.active_object
        else:
            hit,_,_,_,obj,_=c.scene.ray_cast(dg,origin,ray)
            self.target=obj if hit else None
        obj=self.target
        if not obj or obj.type!='MESH' or not obj.visible_get(viewport=c.space_data):
            raise ValueError('Start on a visible mesh')
        if obj.mode=='SCULPT' and obj.use_dynamic_topology_sculpting:
            raise ValueError('Turn off Dynamic Topology to keep annotations attached')
        ev=obj.evaluated_get(dg)
        if len(ev.data.polygons)>2500000:
            raise ValueError('Use a lighter viewport subdivision for drawing')
        self.tree=BVHTree.FromObject(obj,dg)
        self.counts=counts(ev.data)
        self.world=ev.matrix_world.copy()
        self.inv=self.world.inverted()
        self.direction=(self.inv.to_3x3()@ray).normalized()
        self.plane_normal=self.view.view_matrix.inverted().col[2].xyz

    def sample(self,c,event):
        r=self.region
        xy=Vector((event.mouse_x-r.x,event.mouse_y-r.y))
        if not (0<=xy.x<r.width and 0<=xy.y<r.height):return
        if self.off_mesh:return
        if self.samples and (xy-self.samples[-1][0]).length<2:return
        ray=view.region_2d_to_vector_3d(r,self.view,xy)
        origin=view.region_2d_to_origin_3d(r,self.view,xy)
        if not self.tree:self.start(c,origin,ray)
        ob=self.target.evaluated_get(c.evaluated_depsgraph_get())
        if counts(ob.data)!=self.counts or self.world!=ob.matrix_world:
            raise ValueError('The mesh changed during drawing. Draw again.')
        if self.mode=='CONTOUR' and self.samples:
            den=self.plane_normal.dot(ray)
            if abs(den)<1.e-7:return
            pos=origin+ray*(self.plane_normal.dot(self.origin-origin)/den)
            a=self.samples[0][1][:3]+[list(self.inv@pos-self.pivot)]
        else:
            local=self.inv@origin
            p,_,index,_=self.tree.ray_cast(local,(self.inv.to_3x3()@ray).normalized())
            if p is None:
                if not self.samples:raise ValueError('Begin the line on the target mesh')
                # Do not bridge across a gap in the silhouette.
                self.off_mesh=True
                return
            a=anchor(ob.data,index,p)
            if not a:raise ValueError('Choose a supported mesh face')
            pos=self.world@p
            if not self.samples:
                self.origin=pos.copy()
                self.pivot=p.copy()
        self.samples.append((xy,a,pos))
        if len(self.samples)>MAX_POINTS*4:
            self.samples=self.samples[::2]
        _active['preview']=[row[2] for row in self.samples]
        c.area.tag_redraw()

    def end(self,c):
        global _active
        _active=None
        self.tree=None
        if c.area:
            c.area.header_text_set(None)
            c.area.tag_redraw()
        if c.window:c.window.cursor_modal_restore()
        # A session with completed marks must participate in Blender undo.
        return {'FINISHED'} if self.saved_ids else {'CANCELLED'}

    def cancel(self,context):
        self.end(context)

    def modal(self,context,event):
        c=context
        try:
            if (not _active or not c.area or self.area!=c.area.as_pointer()
                    or c.scene.frame_current!=self.frame or event.type=='WINDOW_DEACTIVATE'
                    or (event.value=='PRESS' and event.type in {'ESC','RIGHTMOUSE','RET','NUMPAD_ENTER'})):
                return self.end(c)
            if not self.samples and event.type in {'MIDDLEMOUSE','WHEELUPMOUSE','WHEELDOWNMOUSE',
                    'TRACKPADPAN','TRACKPADZOOM','NDOF_MOTION','NUMPAD_1','NUMPAD_3','NUMPAD_5','NUMPAD_7'}:
                return {'PASS_THROUGH'}
            if event.type=='Z' and event.value=='PRESS' and (event.ctrl or event.oskey) and not event.shift:
                if not self.samples and self.saved_ids:
                    uid=self.saved_ids.pop()
                    for i,mark in enumerate(c.scene.pd_marks):
                        if mark.uid==uid:
                            c.scene.pd_marks.remove(i)
                            break
                self.reset_stroke(c)
                return {'RUNNING_MODAL'}
            if event.type=='LEFTMOUSE' and event.value=='PRESS':
                # Sidebar and toolbar regions can overlap the drawing canvas.
                if any(r.type!='WINDOW' and r.width>1 and r.height>1 and
                       r.x<=event.mouse_x<r.x+r.width and r.y<=event.mouse_y<r.y+r.height
                       for r in c.area.regions):
                    return self.end(c)
                self.sample(c,event)
            elif event.type=='MOUSEMOVE' and self.tree:
                self.sample(c,event)
            elif event.type=='LEFTMOUSE' and event.value=='RELEASE':
                if self.samples:
                    self.sample(c,event)
                    anchors=[self.samples[i][1] for i in pick_indices(len(self.samples),MAX_POINTS)]
                    mark=store(c.scene,self.target,self.mode,anchors,self.direction,c.scene.pd_note,self.counts)
                    self.saved_ids.append(mark.uid)
                    c.scene.pd_note=''
                    self.reset_stroke(c)
        except ValueError as exc:
            # A missed press or a changed surface invalidates only this stroke.
            self.reset_stroke(c)
            self.report({'WARNING'},str(exc)[:200])
        except Exception as exc:
            self.report({'WARNING'},str(exc)[:200])
            return self.end(c)
        return {'RUNNING_MODAL'}


class PAINTDROP_OT_erase_note(bpy.types.Operator):
    bl_idname='paintdrop.erase_note'
    bl_label='Remove drawing'
    bl_options={'UNDO'}
    uid: StringProperty()
    def execute(self,context):
        for i,m in enumerate(context.scene.pd_marks):
            if m.uid==self.uid:
                context.scene.pd_marks.remove(i)
                context.area.tag_redraw()
                return {'FINISHED'}
        return {'CANCELLED'}


class PAINTDROP_PT_annotations(bpy.types.Panel):
    bl_label='Draw on Model'
    bl_space_type='VIEW_3D'
    bl_region_type='UI'
    bl_category='Paintdrop'
    def draw(self,context):
        layout=self.layout
        s=context.scene
        layout.prop(s,'pd_mark_mode',expand=True)
        layout.prop(s,'pd_active_only')
        layout.prop(s,'pd_note',text='',placeholder='Optional note for the AI')
        layout.operator('paintdrop.draw_note',icon='GREASEPENCIL')
        if context.mode not in {'OBJECT','SCULPT'}:
            layout.label(text='Use Object or Sculpt Mode')
        if s.pd_marks:
            layout.prop(s,'pd_show_marks')
            for m in reversed(list(s.pd_marks)[-6:]):
                row=layout.row(align=True)
                row.label(text=m.target.name if m.target else 'Missing',icon='MESH_DATA')
                row.prop(m,'label',text='')
                row.operator('paintdrop.sculpt_note',text='Shape').uid=m.uid
                if m.target and m.target.type=='MESH' and m.target.data.shape_keys:
                    for key in m.target.data.shape_keys.key_blocks:
                        if key.name.startswith('PD | Sketch ') and m.uid in key.name:
                            layout.prop(key,'value',text=key.name[12:].split()[0],slider=True)
                if m.target:
                    for mod in m.target.modifiers:
                        if mod.type=='NODES' and mod.node_group and mod.node_group.get('pd_sketch')==m.uid:
                            prop=mod.node_group.get('pd_amount','')
                            if getattr(mod,'properties',None) and hasattr(mod.properties,'inputs'):
                                gain=getattr(mod.properties.inputs,prop,None)
                                if gain:layout.prop(gain,'value',text='Cloth strength',slider=True)
                            elif prop in mod:layout.prop(mod,'["'+prop+'"]',text='Cloth strength',slider=True)
                row.operator('paintdrop.erase_note',text='',icon='X').uid=m.uid


from . import draw19
CLASSES=(PD_Mark,draw19.PAINTDROP_OT_sculpt_note,PAINTDROP_OT_draw_note,PAINTDROP_OT_erase_note,PAINTDROP_PT_annotations)


@persistent
def clear_active(_):
    global _active
    _active=None
    decode.cache_clear()


def register():
    global _handler
    scene=bpy.types.Scene
    scene.pd_marks=CollectionProperty(type=PD_Mark)
    scene.pd_mark_mode=EnumProperty(name='Guide',items=[('SURFACE','Surface','Follow the mesh and its pose'),
        ('CONTOUR','Contour','Sketch a proposed shape on the view plane at the first hit, including beyond the silhouette')])
    scene.pd_active_only=BoolProperty(name='Active mesh only',description='Draw on the selected layer through other geometry')
    scene.pd_note=StringProperty(name='Note',maxlen=240)
    scene.pd_show_marks=BoolProperty(name='Show drawings',default=True)
    if clear_active not in bpy.app.handlers.load_pre:bpy.app.handlers.load_pre.append(clear_active)
    if not bpy.app.background:_handler=bpy.types.SpaceView3D.draw_handler_add(overlay,(),'WINDOW','POST_VIEW')


def unregister():
    global _handler,_active
    _active=None
    if clear_active in bpy.app.handlers.load_pre:bpy.app.handlers.load_pre.remove(clear_active)
    if _handler:
        bpy.types.SpaceView3D.draw_handler_remove(_handler,'WINDOW')
        _handler=None
    decode.cache_clear()
    for name in ('pd_marks','pd_mark_mode','pd_active_only','pd_note','pd_show_marks'):
        if hasattr(bpy.types.Scene,name):delattr(bpy.types.Scene,name)
