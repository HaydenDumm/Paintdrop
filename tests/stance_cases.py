"""Pose offsets must survive a repeated fit and leave animation channels intact."""
from importlib import import_module
import bpy
import numpy as np
from mathutils import Vector


def test_stance(pkg):
    quick=import_module(pkg+'.quick')
    stance=import_module(pkg+'.stance')
    studio=import_module(pkg+'.studio')
    proj=import_module(pkg+'.projection')
    bpy.ops.object.select_all(action='DESELECT')
    bpy.ops.object.armature_add(enter_editmode=True)
    rig=bpy.context.object
    arm=rig.data
    root=arm.edit_bones[0]
    root.name='hips'
    root.head=(0,0,.9)
    root.tail=(0,0,1.1)
    for side,x in zip('LR',(.12,-.12)):
        foot=arm.edit_bones.new('foot'+side)
        foot.parent=root
        foot.head=(x,0,.11)
        foot.tail=(x,-.18,.04)
        toe=arm.edit_bones.new('toe'+side)
        toe.parent=foot
        toe.head=foot.tail
        toe.tail=(x,-.23,.04)
    bpy.ops.object.mode_set(mode='OBJECT')
    me=bpy.data.meshes.new('sole')
    me.from_pydata([(x,y,0) for x in (.12,-.12) for y in (.06,-.18,-.23)],[],[(0,1,3),(3,1,4),(1,2,4),(4,2,5)])
    obj=bpy.data.objects.new('Stance test',me)
    bpy.context.scene.collection.objects.link(obj)
    for s,i in zip('LR',(0,3)):
        obj.vertex_groups.new(name='foot'+s).add([i,i+1],1.,'REPLACE')
        obj.vertex_groups.new(name='toe'+s).add([i+2],1.,'REPLACE')
    obj.modifiers.new('Deform','ARMATURE').object=rig
    obj.select_set(True)
    bpy.context.view_layer.objects.active=obj
    bpy.context.view_layer.update()
    c=studio.prepare({'object':obj.name,'design':{'selected':True,'anatomy':True}},None)
    assert c['parts']==[] and c['design']['anatomy']['hips']
    def fit(degrees):
        cfg={'design':dict(task='heels',degrees=degrees,sole=obj.name)}
        preview=quick.run(obj,cfg)
        assert preview['state']=='preview'
        return quick.run(obj,dict(cfg,since=preview['since'],confirmed=True))
    cfg={'design':dict(task='heels',degrees=20,sole=obj.name)}
    token=quick.run(obj,cfg)['since']
    assert not list(stance.helpers(rig))
    rig.pose.bones['hips'].location.x=.04
    bpy.context.view_layer.update()
    assert quick.run(obj,dict(cfg,confirmed=True,since=token))['state']=='changed'
    start=stance._floor(obj)
    before=[b.matrix_basis.copy() for b in rig.pose.bones]
    for angle in (15,20,20):
        result=fit(angle)
        assert .03 < rig.pose.bones['hips'].head.z-.9 < .08 and result['ground_error_mm']<.1,result
        assert len(list(stance.helpers(rig)))==5
        # Toes counterrotate so the forefoot remains level.
        diff=rig.pose.bones['toeL'].tail-rig.pose.bones['toeL'].head
        assert abs(diff.normalized().z)<.0001
        assert abs(stance._floor(obj)-start)<1.e-5
    fit(0)
    assert not list(stance.helpers(rig))
    assert abs(rig.pose.bones['hips'].head.z-.9)<1.e-5
    for angle in (-15,0):
        quick.run(obj,dict(design=dict(task='tilt',axis='Y',bone='hips',degrees=angle),confirmed=True))
    assert not list(stance.helpers(rig))
    assert all(np.allclose(b.matrix_basis,m) for b,m in zip(rig.pose.bones,before))
    print('PASS reversible heels, grounded toes, stale poses, joint offsets and selection scope')
    bpy.data.objects.remove(obj,do_unlink=True)
    bpy.data.objects.remove(rig,do_unlink=True)
    # Span expansion must agree with a scalar raster including shared edges.
    triangles=np.array([[[0.,0.],[4,0],[0,4]],[[4.,0.],[4,4],[0,4]],[[1.,2.]]*3])
    old=proj._BATCH
    try:
        proj._BATCH=7
        groups=list(proj._samples(triangles,5,0,5))
        ids,x,y,weights=[np.concatenate(a) for a in zip(*groups)]
        assert len(ids)==30 and set(ids)=={0,1}
        assert np.allclose(np.einsum('ij,ijk->ik',weights,triangles[ids]),np.c_[x,y])
    finally:
        proj._BATCH=old
    print('PASS triangle coverage and barycentrics across seven-pixel batches')
