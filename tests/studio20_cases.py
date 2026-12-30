"""Tests using the registered extension and an isolated file."""
import bpy
import json
from importlib import import_module
from mathutils import Vector
import numpy as np


def test_studio20(pkg):
    live,quick,planner,rig20,skeleton,forms=[import_module(pkg+'.'+k) for k in
        ('live','quick','copilot20','rig20','skeleton','forms')]
    window=bpy.context.window
    previous=window.scene
    scene=window.scene=bpy.data.scenes.new('PD studio verification')
    try:
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32,ring_count=18,radius=.1)
        obj=bpy.context.object
        obj.vertex_groups.new(name='shoulder').add(list(range(len(obj.data.vertices))),1.,'REPLACE')
        before=forms.coords(obj)
        def edit(**data):return live.dispatch(dict(action='edit',**data))
        assert not planner.parse('do not make both hands 15% bigger')
        assert not planner.parse('make feet narrower and shoulders wider')
        assert planner.parse('make her shoulders 5% wider')['percent']==5
        assert planner.parse('toes 2% narrower')['percent']==-2
        assert planner.parse('add a leather vest')['pattern']=='vest'
        assert planner.parse('feet width -5%')['percent']==-5
        a=edit(region='shoulders 5% wider')
        assert a['state']=='preview' and np.array_equal(forms.coords(obj),before)
        obj.data.vertices[7].co.x+=.001
        assert edit(confirmed=True,since=a['since'])['state']=='changed'
        assert edit(confirmed=True,since=a['since'])['state']=='expired'
        obj.data.vertices[7].co.x-=.001
        a=edit(region='shoulders 5% wider')
        change=edit(confirmed=True,since=a['since'])
        assert change['state']=='applied' and 'undo' in change
        assert np.ptp(forms.coords(obj)[:,0])>np.ptp(before[:,0])
        artist=obj.shape_key_add(name='artist revision',from_mix=False)
        artist.value=1.
        artist.data[4].co.z+=.002
        undo=edit(region='undo',confirmed=True,since=change['undo'])
        assert undo['state']=='applied' and obj.data.shape_keys.key_blocks[change['layer']].mute
        assert artist.value==1. and np.isclose(forms.coords(obj)[4,2]-before[4,2],.002)
        print('PASS short-edit preview, one-time confirmation, stale refusal and selective undo')
        report=live.dispatch(dict(action='quality'))
        assert not report['affected_vertices'] and report['triangles']>0
        bpy.ops.mesh.primitive_plane_add(size=2)
        plane=bpy.context.object
        q=live.dispatch(dict(action='quality',parts=[obj.name]))
        assert q['affected_vertices']['Open boundaries']==4
        assert q['contacts'][obj.name]>0
        q=live.dispatch(dict(action='quality',region='Open boundaries',confirmed=True))
        assert q['selected']==4 and plane.mode=='OBJECT' and all(v.select for v in plane.data.vertices)
        print('PASS quality inspector finds open and crossing geometry and selects exact vertices')
        m=bpy.data.meshes.new('Test loose wire')
        m.from_pydata([(0,0,0),(1,0,0),(0,1,0),(-1,0,0),(0,-1,0)],[(0,3)],[(0,1,2)])
        wire=bpy.data.objects.new('Wire',m)
        scene.collection.objects.link(wire)
        req=dict(action='quality',object=wire.name,design=dict(repair_copy=True))
        assert live.dispatch(req)['state']=='preview'
        repaired=live.dispatch(dict(req,confirmed=True))
        clone=scene.objects[repaired['copy']]
        assert clone.hide_get() and clone.hide_render and len(clone.data.vertices)==3 and len(m.vertices)==5
        assert len(clone.data.polygons)==1
        print('PASS repair trims loose geometry on a separate hidden mesh')
        marks=dict(hips=[0,0,.85],spine=[0,0,1.0],chest=[0,0,1.2],neck=[0,0,1.40],
                   head=[0,0,1.5],crown=[0,0,1.68],uarmL=[.18,0,1.34],farmL=[.35,.03,1.1],
                   handL=[.48,-.05,.91],palmL=[.50,-.05,.84],thighL=[.11,0,.86],
                   shinL=[.1,-.035,.45],footL=[.1,0,.08],toeL=[.1,-.15,.015])
        rig=skeleton.build([plane],dict(joints=marks))
        names=[b.name for b in rig.data.bones if b.use_deform][:6]
        for k in names:plane.vertex_groups[k].add([0,1],.4,'REPLACE')
        mask=plane.vertex_groups.new(name='trim')
        mask.add([0],.76,'REPLACE')
        patch=live.dispatch(dict(action='quality',object=plane.name,design=dict(repair_copy=True),confirmed=True))
        clone=scene.objects[patch['copy']]
        assert abs(clone.vertex_groups[mask.name].weight(0)-.76)<1e-6
        assert abs(plane.vertex_groups[names[0]].weight(0)-.4)<1e-6
        assert not live.dispatch(dict(action='quality',object=clone.name))['affected_vertices'].get('Over four influences')
        assert patch['normalize']>=2
        print('PASS repair limits influences and keeps masks and original weights')
        before_trim=rig20.game_weights([plane],rig)[plane.name]
        assert before_trim['previous_max']>=6 and before_trim['changed']>=2
        assert abs(plane.vertex_groups[mask.name].weight(0)-.76)<1e-6
        assert not live.dispatch(dict(action='quality',object=plane.name))['affected_vertices'].get('Over four influences')
        print('PASS game skin reduction leaves non-bone groups alone')
        targets=rig20.controls(rig,dict(forward='-Y'))
        assert len(targets)==4 and not rig20.controls(rig,{})
        for name in targets:
            goal=rig.pose.bones[name]
            assert not goal.bone.use_deform and goal['IK']==0
            goal['IK']=1.
            goal.location.y+=.01
            rig.update_tag()
            bpy.context.view_layer.update()
            limb=next(b for b in rig.pose.bones if name in b.constraints)
            assert limb.constraints[name].influence==1. and (goal.head-limb.tail).length<.012
            goal['IK']=0.
        rig.update_tag()
        bones={b.name:b.matrix_basis.copy() for b in rig.pose.bones}
        report=rig20.stress([plane],rig,dict(forward='-Y'))
        assert len(report)==9 and not any(v['missing'] for v in report.values())
        assert all(np.allclose(b.matrix_basis,bones[b.name],atol=.00001) for b in rig.pose.bones)
        report={}
        rig20.validate([plane],rig,{},report,{},True)
        assert len(report['linear_blend'])==9 and len(report['stress'])==9
        assert next(m for m in plane.modifiers if m.type=='ARMATURE').use_deform_preserve_volume
        print('PASS linear skin check restores volume preservation')
        assert rig20.record([plane],{plane.name:np.array([2,0,2,0],'i')},'linear')[plane.name]==2
        found=live.dispatch(dict(action='quality',object=plane.name))
        assert found['affected_vertices']['Last linear / crouch']==2
        print('PASS last stress check retains per-pose editable vertex selections')
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            info={'strain':{'turn':1},'linear_strain':{'turn':2}}
            for k in ('copy','report','glb'):
                src=root/k
                src.write_text(k)
                info[k]=str(src)
            (root/'result.json').write_text(json.dumps(info))
            live._jobs['archive-test']=dict(path=root,proc=SimpleNamespace(poll=lambda:0,warm=False),
                                            options=dict(action='rig_copy'))
            try:
                for _ in range(2):
                    assert 'FINISHED' in bpy.ops.paintdrop.archive(directory=folder,job='archive-test')
                for suffix,k in [('blend','copy'),('json','report'),('glb','glb')]:
                    assert [p.read_text() for p in (root/quick.VERSION).glob('*.'+suffix)]==[k,k]
            finally:live._jobs.pop('archive-test')
        print('PASS versioned archive preserves previous rig, stress report and GLB')
        print('PASS IK target reach, inactive FK preservation, nine-pose stress and state recovery')
    finally:
        if bpy.context.mode=='EDIT_MESH':bpy.ops.object.mode_set(mode='OBJECT')
        window.scene=previous
        bpy.data.scenes.remove(scene)
