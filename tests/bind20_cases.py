"""Classified appendages near unrelated bones must keep their own motion."""
from importlib import import_module
import bpy
import numpy as np


def test_bind20(pkg):
    skeleton,forms=[import_module(pkg+'.'+name) for name in ('skeleton','forms')]
    # Two separate patches at the same height and position test that surface
    # diffusion cannot cross from a hand to a hanging garment. The tail tip
    # and hair share another spot above the neck.
    samples={'hand':(.22,.00,.92),'drape':(.22,.00,.92),
             'hair':(.04,.02,1.61),'tail':(.04,.02,1.61),
             'foot':(.11,-.11,.03),'head':(.04,-.06,1.56)}
    m=bpy.data.meshes.new('PD | Semantic patches')
    points=[];faces=[]
    for xyz in samples.values():
        i=len(points)
        points.extend(np.array(xyz)+np.array([[0,0,0],[.006,0,0],[0,.006,0],[.006,.006,0]]))
        faces.extend([(i,i+1,i+2),(i+1,i+3,i+2)])
    m.from_pydata(points,[],faces)
    asset=bpy.data.objects.new(m.name,m)
    bpy.context.scene.collection.objects.link(asset)
    for i,label in enumerate(samples):
        asset.vertex_groups.new(name=label).add(list(range(4*i,4*i+4)),1.,'REPLACE')
    parts=m.attributes.new('part_id','INT','POINT')
    parts.data.foreach_set('value',np.repeat(np.arange(len(samples),dtype='i'),4))
    joints=dict(hips=[0,0,.88],spine=[0,0,.99],chest=[0,0,1.19],neck=[0,0,1.38],
                head=[0,0,1.44],crown=[0,0,1.67],uarmL=[.13,0,1.33],
                farmL=[.19,0,1.15],handL=[.22,0,.99],palmL=[.24,0,.88],
                thighL=[.08,0,.89],shinL=[.11,0,.48],footL=[.11,0,.10],toeL=[.11,-.14,.02])
    rig=skeleton.build([asset],dict(inferred=True,joints=joints))
    try:
        names=set(rig.data.bones.keys())
        table={key:forms.weights(asset,key) for key in names if key in asset.vertex_groups}
        values=np.stack(list(table.values()))
        assert np.allclose(values.sum(0),1.) and ((values>0).sum(0)<=4).all()
        assert np.all(table['handL'][:4]>.95)
        assert np.all(table['chest'][4:8]==1.)
        assert np.all(table['head'][8:12]==1.)
        assert np.all(table['hips'][12:16]==1.)
        assert np.all(table['footL'][16:20]>.9)
        assert 'PD region | head' in asset.vertex_groups
        rig.pose.bones['handL'].location.x=.05
        bpy.context.view_layer.update()
        moved=forms.field(asset.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices)
        shift=np.linalg.norm(moved-np.array(points),axis=1)
        assert shift[:4].min()>.04 and shift[4:].max()<1.e-4
        print('PASS semantic binding moves hands independently of nearby drapery and keeps raised tails off the head')
    finally:
        armature=rig.data
        bpy.data.objects.remove(asset,do_unlink=True)
        bpy.data.objects.remove(rig,do_unlink=True)
        bpy.data.armatures.remove(armature)
        bpy.data.meshes.remove(m)

    _compact_contact(skeleton,forms)


def _compact_contact(skeleton,forms):
    # Two short surface strips touch near the elbow. The paw is free.
    # A shoulder-width falloff used to tug the waist during strikes.
    heights=np.linspace(.46,.27,39)
    m=bpy.data.meshes.new('PD | Short biped')
    points=[(x,0.,z) for z in heights for x in (.15,.165,.18,.195)]
    ids=[i for z in heights for i in ([0 if z>.34 else 1]*2+[2 if z>.39 else 3]*2)]
    faces=[(j,j+1,j+5,j+4) for i in range(len(heights)-1) for j in (4*i,4*i+2)]
    faces.append((1,2,6,5))
    points.extend([(.1,0.,.14),(.11,0.,.12),(.10,0.,.01)])
    faces.append(tuple(range(len(points)-3,len(points))))
    ids.extend([4,4,5])
    m.from_pydata(points,[],faces)
    asset=bpy.data.objects.new(m.name,m)
    bpy.context.scene.collection.objects.link(asset)
    for i,label in enumerate(['torso','pelvis','forearm','hand','thigh','foot']):
        group=asset.vertex_groups.new(name=label)
        group.add(np.flatnonzero(np.array(ids)==i).tolist(),1.,'REPLACE')
    parts=m.attributes.new('part_id','INT','POINT')
    parts.data.foreach_set('value',np.array(ids,dtype='i'))
    joints=dict(hips=[0,0,.18],spine=[0,0,.38],chest=[0,0,.47],neck=[0,0,.53],
                head=[0,0,.65],crown=[0,0,.85],uarmL=[.16,0,.52],
                farmL=[.19,0,.45],handL=[.21,0,.39],palmL=[.22,0,.31],
                thighL=[.1,0,.18],shinL=[.078,0,.13],footL=[.09,0,.05],toeL=[.09,-.10,.01])
    rig=skeleton.build([asset],dict(inferred=True,joints=joints))
    try:
        warning=asset.get('pd_binding_warning','')
        assert 'forearm' in warning and 'hand' not in warning and 'Short thigh' in warning
        wrist=forms.weights(asset,'handL')
        assert wrist[np.array(ids)==1].max()<.01 and wrist[-4]>.97
        assert forms.weights(asset,'thighL')[-3]>.25
        assert forms.weights(asset,'footL')[-1]>.95
        print('PASS compact biped isolates free paws from the waist and preserves thigh and foot support')
    finally:
        armature=rig.data
        bpy.data.objects.remove(asset,do_unlink=True)
        bpy.data.objects.remove(rig,do_unlink=True)
        bpy.data.armatures.remove(armature)
        bpy.data.meshes.remove(m)
