"""Exercise the saved annotation path and the packaged sheet detectors."""
import sys
from importlib import import_module
from types import SimpleNamespace
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree


def test_draw_session(m):
    """Exercise the modal callbacks with Blender ray casts and a fixed test projection."""
    scene=bpy.context.scene
    original=len(scene.pd_marks)
    region=SimpleNamespace(type='WINDOW',x=0,y=0,width=800,height=600)
    area=SimpleNamespace(regions=[region],as_pointer=lambda:1,
                         header_text_set=lambda text:None,tag_redraw=lambda:None)
    space=next(a.spaces.active for a in bpy.context.screen.areas if a.type=='VIEW_3D')
    c=SimpleNamespace(scene=scene,area=area,space_data=space,mode='OBJECT',
                      evaluated_depsgraph_get=bpy.context.evaluated_depsgraph_get,
                      window=SimpleNamespace(cursor_modal_set=lambda name:None,cursor_modal_restore=lambda:None),
                      window_manager=SimpleNamespace(modal_handler_add=lambda op:None))
    op=m.PAINTDROP_OT_draw_note
    tool=SimpleNamespace(report=lambda *args:None)
    for name in ('invoke','start','sample','reset_stroke','end','modal'):
        setattr(tool,name,getattr(op,name).__get__(tool))
    def send(kind,value='PRESS',x=100,ctrl=False):
        return tool.modal(c,SimpleNamespace(type=kind,value=value,mouse_x=x,mouse_y=100,
                                            ctrl=ctrl,shift=False,oskey=False))
    objects=[]
    projection=m.view
    previous=(scene.pd_mark_mode,scene.pd_active_only,scene.pd_note,scene.pd_show_marks)
    try:
        for x in (101,105):
            bpy.ops.mesh.primitive_cube_add(location=(x,100,0))
            objects.append(bpy.context.object)
        m.view=SimpleNamespace(region_2d_to_vector_3d=lambda r,v,xy:Vector((0,0,-1)),
                               region_2d_to_origin_3d=lambda r,v,xy:Vector((100+xy.x/100,100,5)))
        for mode in ('SURFACE','CONTOUR'):
            scene.pd_mark_mode=mode
            scene.pd_active_only=False
            scene.pd_note='First'
            assert tool.invoke(c,None)=={'RUNNING_MODAL'}
            tool.view=SimpleNamespace(view_matrix=Matrix.Identity(4))
            send('LEFTMOUSE')
            send('MOUSEMOVE','NOTHING',130)
            send('MOUSEMOVE','NOTHING',300)
            assert send('LEFTMOUSE','RELEASE',300)=={'RUNNING_MODAL'}
            first=scene.pd_marks[-1]
            assert first.target==objects[0] and first.label=='First'
            assert len(m.decode(first.record)['anchors'])==(2 if mode=='SURFACE' else 3)
            assert not tool.samples and not tool.tree and not tool.off_mesh and not m._active['preview']
            assert send('WHEELUPMOUSE')=={'PASS_THROUGH'}
            assert send('LEFTMOUSE',x=300)=={'RUNNING_MODAL'}  # miss
            assert send('LEFTMOUSE','RELEASE',300)=={'RUNNING_MODAL'}
            send('LEFTMOUSE',x=500)
            assert send('LEFTMOUSE','RELEASE',500)=={'RUNNING_MODAL'}
            pin=scene.pd_marks[-1]
            assert pin.target==objects[1] and not pin.label and len(m.decode(pin.record)['anchors'])==1
            assert len(scene.pd_marks)==original+2
            assert send('Z',ctrl=True)=={'RUNNING_MODAL'} and len(scene.pd_marks)==original+1
            send('LEFTMOUSE',x=500)
            assert send('ESC' if mode=='SURFACE' else 'RIGHTMOUSE')=={'FINISHED'}
            assert m._active is None and len(scene.pd_marks)==original+1
            scene.pd_marks.remove(original)
        assert tool.invoke(c,None)=={'RUNNING_MODAL'}
        assert send('RET')=={'CANCELLED'} and m._active is None
    finally:
        m.view=projection
        m._active=None
        while len(scene.pd_marks)>original:scene.pd_marks.remove(original)
        scene.pd_mark_mode,scene.pd_active_only,scene.pd_note,scene.pd_show_marks=previous
        for obj in objects:bpy.data.objects.remove(obj,do_unlink=True)
    print('PASS continuous surface and contour drawing, fresh targets, misses, undo and exit')


def test_markup(pkg):
    m=import_module(pkg+'.markup')
    live=import_module(pkg+'.live')
    scene=bpy.context.scene
    test_draw_session(m)
    bpy.ops.mesh.primitive_cube_add(location=(2,4,1))
    obj=bpy.context.object
    dg=bpy.context.evaluated_depsgraph_get()
    tree=BVHTree.FromObject(obj,dg)
    hit,_,i,_=tree.ray_cast(Vector((.23,.2,4)),Vector((0,0,-1)))
    me=obj.data
    a=m.anchor(me,i,hit)
    assert (m.point(me,a)-hit).length<1.e-6
    mark=m.store(scene,obj,'SURFACE',[a],(0,0,-1),'Raise this fold',m.counts(me))
    uid=mark.uid
    b=a[:3]+[[1.,.2,0.]]
    m.store(scene,obj,'CONTOUR',[a,b],(0,0,-1),'Follow line',m.counts(me))
    summary=live.dispatch(dict(action='marks'))
    assert summary['total']==2 and 'curve' not in summary['marks'][0]
    assert summary['marks'][0]['kind']=='contour'
    assert live.dispatch(dict(action='marks',object='Missing'))['total']==0
    obj.shape_key_add(name='Basis')
    up=obj.shape_key_add(name='Up')
    for k in up.data:k.co.z+=.25
    up.value=1.
    bpy.context.view_layer.update()
    doc=live.dispatch(dict(action='marks',design=dict(id=uid)))
    row=doc['marks'][0]
    assert row['note']=='Raise this fold' and abs(row['curve'][0][2]-1.25)<1.e-5
    outline=live.dispatch(dict(action='marks',detail=True))['marks'][0]
    assert abs(outline['curve'][1][0]-1.23)<1.e-5
    obj.modifiers.new('Subdivide','SUBSURF')
    bpy.context.view_layer.update()
    assert 'redraw' in live.dispatch(dict(action='marks'))['marks'][0]['state']
    scene.pd_marks.clear()
    bpy.data.objects.remove(obj,do_unlink=True)
    print('PASS surface drawings follow posed geometry, contours extend off mesh, topology invalidates attachments')

    root=Path(m.__file__).resolve().parent/'sculpt'/'engine'
    sys.path.insert(0,str(root))
    try:
        import fringe,drapery
        def camera():
            return SimpleNamespace(mask=np.zeros((740,481),bool),img=np.full((740,481,3),.5),Q=1.,x0=-240.,y0=0.)
        front,side,back=[camera() for _ in range(3)]
        cv=dict(front=front,side=side,back=back)
        for c in cv.values():c.mask[:,186:294]=True
        assert not drapery.isolate(cv)[1] and not drapery.isolate({'front':front})[1]
        for y in range(192,602):
            for c,x in [(front,230+y//5),(back,230+y//5),(side,320)]:
                c.mask[y,x:x+25]=True
                c.img[y,x:x+25]=(.04,.07,.48)
        cut,piece=drapery.isolate(cv)
        assert piece['group']=='drape' and side.mask[470,330] and not cut['side'].mask[470,330]
        parts=[dict(name=k,rings=[[0,-50,50,-50,50],[150,-40,40,-30,30]],cap=[8,5])
               for k in ('hair','head','scalp_cut')]
        fringe.shape(parts,front,[])
        assert len(parts)==3
        for x in (226,245):front.img[10:21,x:x+7]=(.1,.1,.1)
        fringe.shape(parts,front,[])
        assert [p['name'] for p in parts[3:]]==['hair.arch']
    finally:
        sys.path.pop(0)
    print('PASS packaged silhouette tracing requires distinct hair and multiview cloth evidence')
