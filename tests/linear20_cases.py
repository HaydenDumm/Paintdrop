"""A bent skin patch exercises actual Blender deformation and mask protection."""
from importlib import import_module

import bpy
import numpy as np


def _patch():
    data = bpy.data.armatures.new('Test joint')
    rig = bpy.data.objects.new(data.name,data)
    bpy.context.scene.collection.objects.link(rig)
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    upper = data.edit_bones.new('thighL')
    upper.head,upper.tail = (0.,0.,.5),(0.,0.,0.)
    lower = data.edit_bones.new('shinL')
    lower.head,lower.tail = upper.tail,(0.,0.,-.5)
    lower.parent = upper
    bpy.ops.object.mode_set(mode='OBJECT')
    data.pose_position = 'REST'
    mesh = bpy.data.meshes.new('Skin patch')
    obj = bpy.data.objects.new(mesh.name,mesh)
    bpy.context.scene.collection.objects.link(obj)
    points = [(i*.004,.028,j*.004) for i in range(5) for j in range(-9,10)]
    mesh.from_pydata(points,[],[(i,i+1,i+20,i+19) for i in range(76) if i%19!=18])
    mesh.update()
    hand = obj.vertex_groups.new(name='hand')
    thigh = obj.vertex_groups.new(name='thigh')
    mask = obj.vertex_groups.new(name='coat mask')
    top = obj.vertex_groups.new(name='thighL')
    bottom = obj.vertex_groups.new(name='shinL')
    field = mesh.attributes.new('part_id','INT','POINT')
    for i,(_,_,z) in enumerate(points):
        w = .5-z*4.-.04*np.tanh(z/.013)
        field.data[i].value = hand.index if i<19 else thigh.index
        mask.add([i],.73,'REPLACE')
        top.add([i],1.-float(w),'REPLACE')
        bottom.add([i],float(w),'REPLACE')
    mod = obj.modifiers.new('Skin','ARMATURE')
    mod.object = rig
    mod.use_deform_preserve_volume = True
    bpy.context.view_layer.update()
    return obj,rig


def _weights(obj):
    return np.array([[obj.vertex_groups[name].weight(i) for name in ('thighL','shinL','coat mask')]
                     for i in range(len(obj.data.vertices))])


def test_linear20(pkg):
    solver = import_module(pkg+'.linear20')
    obj,rig = _patch()
    spec = dict(skeleton=dict(inferred=True),forward='-Y')
    old = _weights(obj)
    coords = solver.forms.field(obj.data.vertices)
    try:
        assert not solver.refine(obj,rig,{})['accepted']
        obj.vertex_groups['shinL'].lock_weight = True
        assert not solver.refine(obj,rig,spec)['accepted']
        obj.vertex_groups['shinL'].lock_weight = False
        assert np.array_equal(old,_weights(obj))

        # The second sample sees temporary transfers. A timeout there must
        # restore weights, preserve-volume mode and the original rest state.
        probe = solver._probe
        def interrupt(*args):
            if not np.array_equal(old,_weights(obj)):
                raise TimeoutError()
            return probe(*args)
        try:
            solver._probe = interrupt
            assert solver.refine(obj,rig,spec)['skipped']=='time limit'
        finally:
            solver._probe = probe
        assert np.array_equal(old,_weights(obj))
        assert rig.data.pose_position=='REST' and obj.modifiers[0].use_deform_preserve_volume

        result = solver.refine(obj,rig,spec)
        assert result['accepted'] and result['peak_mm']<=3.3
        assert result['before']['linear']>result['after']['linear']
        assert result['before']['dq']==result['after']['dq']==0
        new = _weights(obj)
        assert np.array_equal(old[:19],new[:19])
        assert np.array_equal(old[:,2],new[:,2])
        assert np.array_equal(coords,solver.forms.field(obj.data.vertices))
        assert np.allclose(new[:,:2].sum(1),1.) and np.min(new)>=0.
        assert np.max(abs(new-old))<=.050001
        assert rig.data.pose_position=='REST' and obj.modifiers[0].use_deform_preserve_volume

        # Restoring edge lengths by reversing a face is an invalid solution.
        tri = np.array([[0,1,2]])
        edges = np.array([[0,1],[1,2],[2,0]])
        x = np.array([[[0.,0.,0.],[.45,0.,0.],[0.,1.,0.]],[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]])
        trial = x.copy()
        trial[0,1,0] = -1.
        assert not solver._accept(x,trial,edges,tri,np.array([1.,2.**.5,1.]),1)[0]
        print('PASS inferred weights reduce linear strain, retain DQ, masks and hand weights and roll back a timeout')
    finally:
        mesh,armature = obj.data,rig.data
        bpy.data.objects.remove(obj,do_unlink=True)
        bpy.data.objects.remove(rig,do_unlink=True)
        bpy.data.meshes.remove(mesh)
        bpy.data.armatures.remove(armature)
