"""Run with blender -b -t 2 --factory-startup --python-exit-code 1 -P tests/test_kit21.py."""
import importlib
import json
from pathlib import Path
import sys
import tempfile
import types

import bmesh
import bpy
import numpy as np


def suite():
    assert bpy.app.background
    module=types.ModuleType('pd_kit_test')
    module.__path__=[str(Path(__file__).resolve().parents[1]/'paintdrop')]
    sys.modules[module.__name__]=module
    kit=importlib.import_module(module.__name__+'.kit21')
    forms=kit.forms
    scene=bpy.context.scene

    def build(kind, name, **options):
        opts=dict(name=name,kind=kind,**options)
        with tempfile.TemporaryDirectory() as folder:
            result=kit.run('garment_kit' if kind=='garment' else 'accessory_kit', opts, Path(folder))
            assert json.loads(json.dumps(result))['names'][0]==name
            with bpy.data.libraries.load(result['file']) as (src,dst):
                assert set(result['names']).issubset(src.objects)
            print('PASS',kind,result['names'],result.get('trim',''))
        return result

    def rejects(call, message):
        try:call()
        except ValueError as e:
            if message not in str(e):raise
            return
        raise AssertionError('Expected rejection: '+message)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=36,ring_count=28,radius=.17)
    body=bpy.context.object
    body.name='Body'
    other=bpy.data.objects.new('Second persona',body.data)
    scene.collection.objects.link(other)
    initial=forms.coords(body)
    group=body.vertex_groups.new(name='Waist')
    group.add(np.flatnonzero(abs(initial[:,2])<.075).tolist(),1.,'REPLACE')
    bpy.ops.object.armature_add()
    rig=bpy.context.object
    rig.name='Master'
    bpy.ops.object.mode_set(mode='EDIT')
    for i in range(5):
        b=rig.data.edit_bones.new('Arm'+str(i))
        b.head=(0.,0.,i*.05)
        b.tail=(0.,0.,i*.05+.03)
    bpy.ops.object.mode_set(mode='OBJECT')
    for b in rig.data.bones:
        body.vertex_groups.new(name=b.name).add(list(range(len(body.data.vertices))),1/6,'REPLACE')
    body.modifiers.new('Skin','ARMATURE').object=rig
    bpy.context.view_layer.update()
    pose={'frames':[{'label':'half','rotation':{'Arm1':[.99939,0.,0.,.03490]}}]}
    shirt=build('garment','Blouse',body=body.name,group='Waist',ease_mm=4,trim_mm=3,
                  neighbours=['Body'],poses=pose)
    assert shirt['trim']['loops']==1 and shirt['trim']['max_step_mm']<=.5
    assert shirt['influences']==4 and shirt['offset_error_mm']<.05
    for name in shirt['names']:
        item=scene.objects[name]
        assert item.data is not body.data
        for v in item.data.vertices:
            weights=[g.weight for g in v.groups if item.vertex_groups[g.group].name in rig.data.bones]
            assert len(weights)<=4 and abs(sum(weights)-1)<1.e-5
    assert scene.objects['Blouse'].modifiers[-1].type=='SOLIDIFY'
    bm=bmesh.new()
    bm.from_mesh(scene.objects['Blouse Trim'].data)
    assert all(e.is_manifold for e in bm.edges)
    bm.free()
    lapel=[[-.08,0.,-.04], [.08,0.,-.04], [.08,0.,.05], [.04,0.,.05],
           [.04,0.,.03], [.02,0.,.03], [.02,0.,.07], [-.08,0.,.07]]
    drawing=bpy.data.curves.new('Lapel guide','CURVE')
    drawing.dimensions='3D'
    spline=drawing.splines.new('POLY')
    spline.points.add(len(lapel)-1)
    for point,p in zip(spline.points,lapel):point.co=(*p,1.)
    spline.use_cyclic_u=True
    outline=bpy.data.objects.new('Guide',drawing)
    scene.collection.objects.link(outline)
    selected=[p.index for p in body.data.polygons if p.center.y<0]
    notch=build('garment','Lapel',body='Body',faces=selected,curve='Guide',hem='strip',trim_mm=2)
    assert notch['trim']['loops']==1
    rect=[[-.081,0.,-.066],[.084,0.,-.066],[.084,0.,.072],[-.081,0.,.072]]
    faceids=[p.index for p in body.data.polygons if p.center.y<0]
    tab=build('garment','Bib',body=body.name,faces=faceids,cut=rect,hem='welt',trim_mm=2.)
    assert tab['trim']['loops']==1
    q=forms.coords(scene.objects['Bib'])
    assert abs(q[:,0].max()-.084)<.005
    bpy.ops.mesh.primitive_cube_add(size=.5,location=(2.,0.,0.))
    guard=bpy.context.object
    guard.name='Guard'
    opts=dict(neighbours=[guard.name],path=[[.4,0.,1.],[.4,.05,.8],[.45,.09,.73]],links=10,
              links_per_bone=3,hook=True,poses={'frames':[{'rotation':{'PD.Link.003':[.9962,0.,.0872,0.]}}]})
    chain=build('chain','Chain',**opts)
    assert chain['bones']==4 and len(chain['poses'])==2
    links=scene.objects['Chain']
    tri=forms.faces(links)
    tree=forms.tree(forms.coords(links),tri)
    assert all(i>=j or set(tri[i]).intersection(tri[j]) for i,j in tree.overlap(tree))
    build('scarf','Wrap',center=[.4,.4,.4],neighbours=[guard.name])
    build('cowl','Collar',center=[.5,.6,.8],tail=False,neighbours=[guard.name])
    bpy.ops.mesh.primitive_cube_add(size=1.,location=(1.,0.,0.))
    belt=bpy.context.object
    belt.scale=(.36,.01,.04)
    belt.name='Belt'
    belt.data.materials.append(bpy.data.materials.new('Leather'))
    bpy.context.view_layer.update()
    build('torn','Tattered',belt=belt.name,neighbours=[guard.name,belt.name])
    build('strap','Band',belt=belt.name,path=[[1.,0.,0.],[1.2,.01,.05],[1.33,.04,.05]],neighbours=[guard.name])
    assert scene.objects['Band'].active_material==belt.active_material
    assert len(scene.objects['Band'].data.vertices)>len(belt.data.vertices)
    bpy.ops.mesh.primitive_torus_add(major_segments=48,minor_segments=8,major_radius=.09,minor_radius=.005)
    wrapped=bpy.context.object
    wrapped.name='Rope'
    build('strap','Band2',belt=wrapped.name,wrapped=True,path=[[0.,0.,.4],[.55,.01,.39]])
    assert np.ptp(forms.coords(scene.objects['Band2'])[:,0])>.539
    build('chain','Anchored',body=body.name,path=[[.45,0.,.3],[.45,.04,.12]],attach_bone='Arm1',
          poses=pose,neighbours=[guard.name])
    assert scene.objects['Anchored Rig'].parent==rig
    assert scene.objects['Anchored'].parent==scene.objects['Anchored Rig']
    assert scene.objects['Anchored Rig'].matrix_world.to_translation().length<1.e-5
    assert np.array_equal(initial,forms.coords(body)) and other.data==body.data
    rejects(lambda:build('chain','Bad',**dict(opts,path=[[2.,0.,.35],[2.,0.,.05]])),'intersections')
    rejects(lambda:build('chain','Buried',**dict(opts,path=[[2.,0.,.1],[2.,0.,.05]])),'intersections')
    rejects(lambda:build('garment','Body',body='Body',group='Waist'),'separate')
    if '--jobs' in sys.argv:
        jobs=importlib.import_module(module.__name__+'.jobs21')
        target=bpy.data.collections.new('Kit worker targets')
        scene.collection.children.link(target)
        def job(action,**spec):
            spec.update(collection=target.name,protected=[body.name])
            task=jobs.start(action,spec)
            key=task['job']
            jobs.jobs[key]['process'].wait(timeout=90)
            state=jobs.status(key)
            assert state['state']=='ready',state
            result=state['result']
            report=jobs.parts21.apply_parts(dict(spec,names=result['names'],file=result['file']))
            print('WORKER',action,report)
            assert set(report['added'])==set(result['names'])
            again=jobs.parts21.apply_parts(dict(spec,names=result['names'],file=result['file']))
            assert set(again['replaced'])==set(result['names'])
            assert len([p for p in target.objects if p.name.endswith('.001')])==0
        job('garment_kit',name='Test vest',body=body.name,group='Waist',neighbours=[body.name],poses=pose)
        assert kit.clothing._rig(scene.objects['Test vest'])==rig
        assert kit.clothing._rig(scene.objects['Test vest Trim'])==rig
        job('accessory_kit',name='Test chain',kind='chain',**opts)
        assert kit.clothing._rig(scene.objects['Test chain'])==scene.objects['Test chain Rig']
        job('accessory_kit',name='Test cowl',kind='cowl',center=[.4,.4,.4],neighbours=[guard.name])
        assert kit.clothing._rig(scene.objects['Test cowl Tail'])==scene.objects['Test cowl Rig']
        jobs.close()
    print('KIT21 OK')


if __name__=='__main__':
    suite()
