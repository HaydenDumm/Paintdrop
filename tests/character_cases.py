"""0.1.6 integration tests in the temporary Blender profile."""
from importlib import import_module
from pathlib import Path
import json
import os
import runpy
import sys
import bpy
import numpy as np


def test_character(pkg):
    # The save lifecycle suite ends by unloading the extension.
    import addon_utils
    if not addon_utils.check(pkg)[1]:
        addon_utils.enable(pkg)
    live=import_module(pkg+'.live')
    forms=import_module(pkg+'.forms')
    motion=import_module(pkg+'.motion')
    skeleton=import_module(pkg+'.skeleton')
    face=import_module(pkg+'.face')
    def quick(obj,task,apply=False,stamp=None,**options):
        data=dict(action='quick',object=obj.name,design=dict(task=task,**options),confirmed=apply)
        if stamp:
            data['since']=stamp
        return json.loads(live.call(data))
    def sphere(r):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=r,segments=48,ring_count=36)
        return bpy.context.object
    def throws(fn):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError('Expected a validation error')
    root=Path(os.environ['PAINTDROP_REPO'])
    server=runpy.run_path(str(root/'bridge/paintdrop_mcp.py'))
    tools=server['_tools']
    full=live.bridge._info()['tools']
    tools.__globals__['_catalogue']=lambda:full
    sys.argv.append('--quick')
    try:
        compact=tools()
        sizes=[len(json.dumps(d).encode()) for d in (full,compact)]
        assert len(compact)==2 and sizes[1]<sizes[0]*.25
        print('PASS quick MCP catalogue bytes',*sizes)
    finally:
        sys.argv.pop()
    body=sphere(.22)
    task=live.dispatch(dict(action='quick',object=body.name,region='fold at armpit'))
    assert task['next']['design']['task']=='joints'
    ids=[p.index for p in body.data.polygons if -.14<p.center.z<.16]
    q=quick(body,'shirt',faces=ids)
    assert q['state']=='preview'
    body.data.vertices[0].co.x+=.001
    assert quick(body,'shirt',True,q['since'],faces=ids)['state']=='changed'
    assert not body.modifiers
    print('PASS quick task routing and stale preview refusal')
    before=forms.coords(body)
    shirt=quick(body,'shirt',True,faces=ids,tightness=.12,thickness_mm=1.5)
    o=bpy.data.objects[shirt['object']]
    assert shirt['free_vertices'] and shirt['hem_vertices'] and len(o.data.materials)==2
    assert [m.type for m in o.modifiers]==['SURFACE_DEFORM','SHRINKWRAP','CLOTH','SHRINKWRAP','SOLIDIFY']
    assert abs(o.modifiers[-1].thickness-.0015)<1.e-6
    assert o.modifiers[-2].vertex_group=='PD hem' and o.modifiers[2].settings.vertex_group_mass=='PD pins'
    assert np.array_equal(forms.coords(body),before)
    positions=[]
    for i in range(1,7):
        bpy.context.scene.frame_set(i)
        ev=o.evaluated_get(bpy.context.evaluated_depsgraph_get())
        positions.append(forms.field(ev.data.vertices))
    movement=np.linalg.norm(positions[-1]-positions[0],axis=1)[:len(o.data.vertices)]
    assert np.isfinite(movement).all()
    hem=forms.weights(o,'PD hem')
    assert movement[hem<.01].max()>1.e-6
    assert movement[hem>.99].max()<.001
    print('PASS simulation, graded pinning, hem lock, materials and thickness',shirt['free_vertices'],shirt['hem_vertices'])
    free=np.flatnonzero(hem<.01)
    o.vertex_groups['PD pins'].add([int(free[0])],.75,'REPLACE')
    quick(o,'tune',True,tightness=.88)
    assert abs(forms.weights(o,'PD pins')[free[0]]-.75)<.004
    assert forms.weights(o,'PD fit')[free[1]]>.87
    quick(o,'tune',True,tightness=0)
    assert forms.weights(o,'PD pins')[free[1]]==0
    print('PASS tightness controls preserve custom paint')
    pattern=sphere(.21)
    throws(lambda:quick(body,'shirt',True,panel=pattern.name))
    assert not any(k.name.startswith('PD Shirt.') for k in bpy.data.objects)
    print('PASS closed pattern rollback')
    hair=sphere(.064)
    old=hair.data
    rootface=max((f for f in old.polygons if len(f.vertices)==4),key=lambda f:f.center.x)
    indices=list(rootface.vertices)
    hair.vertex_groups.new(name='head').add(indices,1.,'REPLACE')
    args=dict(faces=[rootface.index],length_mm=45,lift_mm=12)
    plan=quick(hair,'lock',**args)
    assert old==hair.data and plan['added']==24
    lock=quick(hair,'lock',True,plan['since'],**args)
    assert lock['crossings']==0 and len(hair.data.vertices)==len(old.vertices)+24
    assert hair.data.vertices[-1].groups[0].weight==1.
    import bmesh
    bm=bmesh.new()
    bm.from_mesh(hair.data)
    assert all(e.is_manifold for e in bm.edges)
    bm.free()
    print('PASS tapered manifold hair extrusion with shared roots and weights')
    head=sphere(.1)
    cfg=dict(centers=[[-.031,-.067,.012],[.031,-.067,.012]],style='stylized')
    old=forms.coords(head)
    for style in ('natural','stylized','angular'):
        assert quick(head,'face',**dict(cfg,style=style))['peak_mm']>0
    assert not head.data.shape_keys
    face_result=quick(head,'face',True,**cfg)
    assert len(face_result['controls'])==14
    assert np.array_equal(old,forms.field(head.data.shape_keys.reference_key.data))
    k=head.data.shape_keys.key_blocks
    assert not k['eyeBlinkLeft'].value and not k['eyeBlinkRight'].value
    quick(head,'expression',True,landmarker=dict(faceBlendshapes=[{'categories':[{'categoryName':'eyeBlinkLeft','score':.7}]}]))
    assert abs(k['eyeBlinkLeft'].value-.7)<1.e-6 and k['eyeBlinkRight'].value==0
    import tempfile
    with tempfile.TemporaryDirectory() as root_dir:
        record=Path(root_dir)/'frame.json'
        record.write_text(json.dumps(dict(face_blendshapes=[[dict(category_name='eyeBlinkLeft',score=.1)]])))
        quick(head,'expression',True,score_file=str(record))
        assert abs(k['eyeBlinkLeft'].value-.1)<1.e-6
    throws(lambda:quick(head,'expression',True,scores={'eyeBlinkLeft':-2}))
    print('PASS independent jaw, eyelid and expression layers with score import')
    landmarks=[[.5,.5,0] for _ in range(478)]
    for idx,values in {10:[.5,.12],152:[.5,.92],33:[.28,.36],263:[.72,.36]}.items():
        landmarks[idx]=values
    curves,_,_=face.curves(dict(height_mm=200,front=dict(landmarker={'faceLandmarks':[landmarks]},image_size=[500,500])),[])
    assert len(curves['upper.L'])==9 and len(curves['iris.R'])==4 and len(curves['jaw.L'])==8
    print('PASS landmark import into existing trace workflow')
    # A symmetric procedural body for the fitted rest skeleton.
    shell=sphere(.37)
    for v in shell.data.vertices:
        v.co.x*=.70
        v.co.y*=.34
        v.co.z=1+2.5*v.co.z
    shell.data.update()
    points=dict(hips=[0,0,.87],spine=[0,0,1.1],chest=[0,0,1.21],neck=[0,0,1.5],
                head=[0,0,1.58],crown=[0,0,1.88],uarmL=[.22,0,1.37],farmL=[.31,0,1.09],
                handL=[.34,0,.93],palmL=[.35,0,.87],thighL=[.14,0,.86],
                shinL=[.15,0,.51],footL=[.14,0,.15],toeL=[.14,-.1,.10])
    fingers=[[[.35+.013*i,0,.86-.015*j] for j in range(4)] for i in range(5)]
    import time
    def worker(config):
        token=live.dispatch(config)['job']
        for _ in range(600):
            info=live.status(token)
            if info['state']!='running':
                assert info['state']=='ready',info
                return token,info
            time.sleep(.1)
        raise AssertionError('Rig worker timeout')
    design=dict(joints=points,fingers={'L':fingers})
    _,info=worker(dict(action='rig_copy',object=shell.name,design=dict(skeleton=design,response=True)))
    assert info['skipped']=={} and Path(info['copy']).is_file()
    assert not shell.modifiers and not shell.data.shape_keys
    print('PASS new rig in a background copy with all poses and untouched source')
    rig=skeleton.build([shell],design)
    audit=quick(shell,'rig_audit')
    assert audit['fingers']==30 and not audit['unweighted'] and not audit['reverse_tips']
    assert len(rig.data.bones)==47
    g=shell.vertex_groups.new(name='lock')
    g.add([v.index for v in shell.data.vertices if v.co.z>1.66],1.,'REPLACE')
    spec=dict(secondary=dict(chains=[dict(name='locks',object=shell.name,group='lock',parent='head',
                                      points=[[0,0,1.8],[0,.16,1.78],[0,.19,1.67]])]))
    secondary=skeleton.secondary([shell],rig,spec)
    assert len(secondary['added'])==6
    print('PASS 47-bone rest skeleton, fingers, paired secondary weights and hair chains')
    assert len(quick(shell,'joints',True)['drivers'])==4
    from mathutils import Matrix
    for b,r in next(import_module(pkg+'.rig_review').pose_set(rig,{'poses':['arms']}))[1]:
        b.matrix_basis=r
    bpy.context.view_layer.update()
    keys=shell.data.shape_keys.key_blocks
    assert keys['PD | Axilla L'].value>.9 and keys['PD | Hip L'].value<.001
    for b in rig.pose.bones:
        b.matrix_basis=Matrix.Identity(4)
    bpy.context.view_layer.update()
    assert keys['PD | Axilla L'].value<.001
    print('PASS pose correctives activate in the intended direction and reset')
    rig.location.z+=.065
    rig.keyframe_insert('location',frame=6)
    rig.location.z-=.065
    rig.keyframe_insert('location',frame=1)
    original=rig.animation_data.action
    peaks=skeleton.springs(rig,dict(bones=['breastL','buttR','locks_0'],start=1,end=15,limit_mm=8))
    assert all(0<v<=8.001 for v in peaks.values()) and original!=rig.animation_data.action
    print('PASS bounded secondary motion on separate action')
    ids=[p.index for p in shell.data.polygons if .96<p.center.z<1.4]
    piece=quick(shell,'shirt',True,faces=ids,physics=True)['object']
    token,info=worker(dict(action='rig_copy',object=shell.name,parts=[piece],design=dict(settle_frames=3)))
    report=json.loads(Path(info['report']).read_text())
    assert report['frozen_panels'][piece]['vertices']==len(bpy.data.objects[piece].data.vertices)*2
    assert bpy.data.objects[piece].modifiers.get('PD | Drape')
    original=bpy.data.filepath
    with tempfile.TemporaryDirectory() as folder:
        for _ in range(2):
            assert 'FINISHED' in bpy.ops.paintdrop.archive(directory=folder,job=token)
        assert len(list(Path(folder).glob('*/**/*.blend')))==2
        assert bpy.data.filepath==original
    print('PASS settled shirt in worker, live simulation preserved and non-overwriting version copies')
    # The large oval shell has no separate thigh cross-sections. Sample two
    # cylindrical bands at the measured heights, offset from the rest pivots.
    band=bpy.data.meshes.new('Thigh samples')
    points=[(s*(.15+.06*np.cos(t)),.07*np.sin(t),.86-.35*h)
            for s in (-1,1) for h in (.22,.30,.38) for t in np.linspace(0,2*np.pi,32,endpoint=False)]
    band.from_pydata(points,[],[])
    legs=bpy.data.objects.new('Thigh samples',band)
    bpy.context.scene.collection.objects.link(legs)
    legs.modifiers.new('Skin','ARMATURE').object=rig
    legs.matrix_world=rig.matrix_world.copy()
    bpy.context.view_layer.update()
    first=motion.fit_rest(legs,{})
    second=motion.fit_rest(legs,{})
    assert len(first['offsets'])==2 and not second['offsets'],(first,second)
    assert not motion.audit(legs,{})['proposed_mm']
    print('PASS repeated fitting leaves settled thigh pivots alone')
