"""blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/test_anatomy23.py"""
from pathlib import Path
import sys
import types

import bpy
from mathutils import Matrix
import numpy as np


def reject(operation):
    try:
        operation()
    except ValueError:
        return
    raise AssertionError('An ambiguous region should have failed')


def suite():
    assert bpy.app.background
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/'tests'))
    module = types.ModuleType('pd_anatomy_test')
    module.__path__ = [str(root/'paintdrop')]
    sys.modules[module.__name__] = module
    from pd_anatomy_test import anatomy18, anatomy20, anatomy23, forms
    from bench_anatomy23 import specimen
    from anatomy_cases import test_anatomy
    test_anatomy(module.__name__)
    obj, rig = specimen()
    bounds = anatomy23.bounds
    xyz = forms.coords(obj)
    clear = bpy.context.active_object
    calf, radius = bounds(obj,'left calf')
    assert np.allclose(calf,[.138,0,.389]) and abs(radius-.1564)<.00001
    assert bounds(obj,'calf.L')==bounds(obj,'shin.L')
    assert bounds(obj,'thigh.R')[0][0]<0
    assert bounds(obj,'glutes')[0][1]>0
    assert np.isclose(bounds(obj,'head')[0][2],1.7289)
    assert np.isclose(bounds(obj,'neck')[0][2],1.5717)
    assert np.isclose(bounds(obj,'calves')[0][0],0)
    for word in ('calves','both thighs','knees'):
        brushes = anatomy23.brush_bounds(obj,word)
        assert len(brushes)==2
        for center, r in brushes:
            selected = xyz[np.linalg.norm(xyz-center,axis=1)<r]
            assert len(selected)>3 and np.all(selected[:,0]*center[0]>0)
            assert abs(center[0])>=r
    assert len(anatomy23.brush_bounds(obj,'head'))==1
    assert anatomy23.brush_bounds(obj,'calf.L')==[(calf,radius)]
    print('PASS bilateral bounds are distinct, avoid the centerline and retain explicit sides')
    assert np.array_equal(forms.coords(obj),xyz) and clear==bpy.context.active_object
    reject(lambda:bounds(obj,'nose tip'))
    reject(lambda:bounds(obj,'calf L R'))
    reject(lambda:bounds(obj,'tail'))
    print('PASS bounded rest landmarks, explicit sides, ambiguity and no live geometry change')

    # Exercise mesh-space conversion and ensure no retained anchors after moves.
    rig.matrix_world = Matrix.Translation((.01,-.03,.03))
    bpy.context.view_layer.update()
    assert np.allclose(bounds(obj,'calf.L')[0],np.array(calf)+[.01,-.03,.03])
    obj.matrix_world = rig.matrix_world.copy()
    bpy.context.view_layer.update()
    assert np.allclose(bounds(obj,'calf.L')[0],calf)
    rig.data.bones['shinL'].name = 'base_shinL'
    if 'shinL' in obj.vertex_groups:
        obj.vertex_groups['shinL'].name = 'base_shinL'
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode='EDIT')
    bone = rig.data.edit_bones.new('shinL')
    bone.head,bone.tail = (0,0,1.8),(0,0,1.57)
    for name, x in [('DEF-upper_arm.L',.153), ('mixamorig:RightArm',-.153)]:
        shoulder = rig.data.edit_bones.new(name)
        shoulder.head,shoulder.tail = (x,0,1.46),(x*1.3,0,1.19)
    bpy.ops.object.mode_set(mode='OBJECT')
    shoulders = anatomy23.brush_bounds(obj,'shoulders')
    assert len(shoulders)==2
    for center,r in shoulders:
        touched = xyz[np.linalg.norm(xyz-center,axis=1)<r]
        assert len(touched)>3 and np.all(abs(touched[:,0])>.06)
    print('PASS separate shoulder targets from DEF and Mixamo bones spare the trunk center')
    assert np.allclose(bounds(obj,'calf.L')[0],calf)
    bone = rig.data.bones['shinL']
    controls = anatomy23.limb_bones(obj,rig,{'shinL':bone}, {'shinL':'shinL'})
    assert controls['shinL'] is bone
    spec = dict(region='calf',side='L',mode='width',percent=3)
    change = anatomy20.proportion(obj,spec,True)
    moved = np.linalg.norm(forms.coords(obj)-xyz,axis=1)>1.e-7
    assert moved.sum()>100 and not moved[xyz[:,0]<0].any() and not moved[xyz[:,2]>.56].any()
    obj.data.shape_keys.key_blocks[change['layer']].value = 0.
    assert np.array_equal(forms.coords(obj),xyz)
    print('PASS transformed rest rig, bound base chain preferred, explicit override and reversible one-side edit')

    names = set(obj.vertex_groups.keys())
    before = anatomy23.group_weights(obj,names)
    for name in ('base_shinL','head'):
        assert np.array_equal(before[name],forms.weights(obj,name))
    report = anatomy18.run([obj],rig,dict(anatomy=dict(type='human')))
    labels = report['regions'][obj.name]
    assert len(labels)==14 and labels['calf.L']['vertices']==6285
    # Test the exact 0.2.2 mask quantization, including low nonzero weights.
    values = np.linspace(0.,1.,len(xyz))
    anatomy18.region(obj,'test',values,{},'artist')
    label = 'PD region | test'
    expected = (np.rint(np.rint(values*32.)/32.*255)/255).astype('f')
    assert np.array_equal(anatomy23.group_weights(obj,{label})[label],expected)
    obj.vertex_groups[label].add([10],.4,'REPLACE')
    anatomy18.region(obj,'test',values,{},'artist')
    assert np.isclose(anatomy23.group_weights(obj,{label})[label][10],.4)
    print('PASS exact mask weighting, current group values and preservation of artist guides')

    obj.modifiers.clear()
    assert bounds(obj,'calf.L')[0][0]>0
    assert len(anatomy23.brush_bounds(obj,'calves'))==2
    bpy.ops.mesh.primitive_uv_sphere_add(segments=12,ring_count=8)
    tiny = bpy.context.object
    tiny.vertex_groups.new(name='tail').add([1,2,3],.75,'REPLACE')
    assert bounds(tiny,'tail')[1]>0
    assert anatomy23.group_weights(tiny,{'tail'})['tail'][1]==.75
    reject(lambda:bounds(tiny,'calves'))
    print('PASS named groups without an armature, tiny meshes and unknown shape rejection')


if __name__=='__main__':
    suite()
