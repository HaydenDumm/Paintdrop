"""Background regression tests for live fittings and adaptive clearance."""
from importlib import import_module
import numpy as np
import bpy


def test_drape18(pkg):
    drape = import_module(pkg+'.drape18')
    cf = import_module(pkg+'.clothing')
    tailor = import_module(pkg+'.tailor')
    forms = import_module(pkg+'.forms')

    def reject(fn):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError('Invalid garment request succeeded')

    def sphere(r):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24,ring_count=24,radius=r,location=(0,0,.004))
        return bpy.context.object

    bpy.ops.object.armature_add(location=(0,0,0))
    rig = bpy.context.object
    rig.data.bones[0].name = 'thighL'
    bone = rig.data.bones[0].name

    def skin(o,weight):
        o.modifiers.new('Test skin','ARMATURE').object = rig
        o.vertex_groups.new(name=bone).add(list(range(len(o.data.vertices))),weight,'REPLACE')
        bpy.context.view_layer.update()
        return o

    body = skin(sphere(.05),1.)
    garment = skin(sphere(.0515),0.)
    garment.name = 'Test jacket'
    layers = [body,garment]
    pairs = [[body.name,garment.name]]
    before = forms.coords(body)
    args = dict(parts=layers,rig=rig,checks=pairs,drape={})
    reject(lambda:drape.run(dict(args,checks=pairs*2)))
    reject(lambda:drape.run(dict(args,checks=[pairs[0][::-1]])))
    reject(lambda:drape.controls(garment,body,dict(weight=-.2)))
    assert not cf.modifier(garment)
    planned = drape.controls(garment,body,{},False)
    assert planned['state']=='preview' and not cf.modifier(garment)
    from mathutils import Quaternion
    frames = [dict(rotation={bone:list(Quaternion((1,0,0),v))}) for v in (.55,.62,.70,.76)]
    response = drape.run(dict(args,motion=dict(frames=frames)))
    assert response['accepted'] and sum(response['after'].values()) < sum(response['before'].values())
    assert all(a<=b for a,b in zip(response['groups']['after'],response['groups']['before']))
    assert np.allclose(before,forms.coords(body),atol=1.e-6)
    print('PASS motion-conditioned cloth keys reduce contacts and preserve neutral shape')
    original = forms.coords(garment)
    play = import_module(pkg+'.playback')
    poses = play.decode(rig,dict(frames=frames))
    with play.preview(rig) as pose:
        pose(poses[-1][1])
        posed = drape._mesh(garment)
    result = drape.controls(garment,body,dict(tension=.8,looseness=.1))
    drape.controls(garment,body,dict(tension=.6,looseness=.2))
    with play.preview(rig) as pose:
        pose(poses[-1][1])
        assert np.allclose(posed,drape._mesh(garment),atol=1.e-5)
    print('PASS changing following strength preserves garment corrective key amplitude')
    assert result['shell']=='preserved' and cf.modifier(garment).is_bound
    assert not garment.modifiers.get(cf.SHELL)
    body.data.shape_keys.reference_key.data[1].co.z += .002
    body.data.update()
    bpy.context.view_layer.update()
    linked = drape._mesh(garment)
    assert np.max(np.abs(linked - (original+np.array(garment.location)))) > .0001
    other = skin(sphere(.052),1.)
    reject(lambda:drape.controls(garment,other,{}))
    key_names = list(garment.data.shape_keys.key_blocks.keys())
    frozen = drape._bake(layers,rig,{})
    assert garment.name in frozen['fits'] and not cf.modifier(garment)
    assert list(garment.data.shape_keys.key_blocks.keys())==key_names
    assert np.allclose(linked,drape._mesh(garment),atol=.0001)
    assert cf._rig(garment)==rig
    print('PASS closed clothing follows a sculpt and freezes without losing rig or keys')
    # Support chains must reject cycles. A user's modifier with a similar or
    # copied name must be preserved when a managed binding is released.
    drape.controls(garment,body,{})
    drape.controls(other,garment,{})
    reject(lambda:drape.controls(body,other,{}))
    reject(lambda:cf.finish(garment,False))
    cf.finish(other,False)
    owned = garment.modifiers[drape._AFTER]
    owned.name = 'renamed helper'
    custom = garment.modifiers.new(drape._AFTER,'NODES')
    assert not drape.managed(garment,custom)
    reject(lambda:cf.finish(garment,False))
    custom.name = 'artist node'
    owned.name = drape._AFTER
    cf.finish(garment,False)
    assert garment.modifiers.get('artist node')==custom
    assert not garment.get(drape._FLAG) and not garment.data.attributes.get(drape._BASE)
    print('PASS layered fit rejects cycles and preserves user-made modifiers')
    panel_body = skin(sphere(.16),1.)
    ids = [f.index for f in panel_body.data.polygons if abs(f.center.z)<.1]
    panel = bpy.data.objects[tailor.tailor(panel_body,dict(faces=ids,folded=True),True)['object']]
    controls = dict(tension=.8,weight=.85,thickness_mm=2.,looseness=.12)
    result = drape.controls(panel,panel_body,controls)
    assert result['simulation'] and panel.modifiers['PD | Drape'].settings.mass>.5
    assert abs(panel.modifiers[cf.SHELL].thickness-.0035)<1.e-6
    assert panel.modifiers['PD | Drape'].collision_settings.use_collision
    report = drape.run(dict(parts=[panel_body,panel],rig=rig,drape=dict(
        garments=[panel.name],bake=True,target=50000)))
    assert report['bake']['panels'][panel.name]['vertices'] > 0
    assert [m.type for m in panel.modifiers]==['ARMATURE']
    bare = skin(sphere(.07),1.)
    coat = skin(sphere(.075),1.)
    assert drape.controls(coat,bare,{})['state']=='adjusted'
    m = coat.modifiers[drape._BEFORE]
    original_group = m.node_group
    artist_group = bpy.data.node_groups.new('Custom test group','GeometryNodeTree')
    m.node_group = artist_group
    cf.finish(coat,False)
    assert bpy.data.node_groups.get('Custom test group')==artist_group
    for group in (artist_group,original_group):
        if not group.users:
            bpy.data.node_groups.remove(group)
    print('PASS releasing a garment preserves a replacement node group')
    print('PASS physical garment controls tune tension, mass and folded gauge before export')

    # A low hip strap intersects the edge of a trouser panel. The test
    # uses the same motion driver and BVH acceptance path as a Studio copy.
    thigh = import_module(pkg+'.thigh')
    bpy.ops.object.armature_add(enter_editmode=True,location=(0,0,0))
    rig = bpy.context.object
    ed = rig.data.edit_bones
    ed[0].name = 'hips'
    for side, x in (('L',.2),('R',-.2)):
        b = ed.new('thigh'+side)
        b.head, b.tail = (x,0,0),(x,0,-1)
    bpy.ops.object.mode_set(mode='OBJECT')

    def panel(name,x0,x1):
        me = bpy.data.meshes.new(name)
        me.from_pydata([(x0,-.02,.02),(x1,.02,.02),(x1,.02,.06),(x0,-.02,.06)],[],[(0,1,2,3)])
        obj = bpy.data.objects.new(name,me)
        bpy.context.scene.collection.objects.link(obj)
        me.update()
        return skin(obj,0.)

    base = panel('Test skin',.30,.30)
    denim = panel('Test trousers',.339,.341)
    belt = panel('Test belt',.34,.34)
    objects = {ob.name:ob for ob in (base,denim,belt)}
    pairs = [[base.name,denim.name],[denim.name,belt.name]]
    poses = [('neutral',{})]+[(str(t),thigh.bend(rig.data.bones['thighL'],t,1)) for t in (55,65)]
    spec = dict(checks=pairs,drape={},forward='+Y')
    with play.preview(rig) as pose:
        prior,w,_ = drape._contacts(objects,pairs,poses,pose,1000,1)
        assert prior[1]['crossings']>0
        for opt in (dict(belts=False),dict(belt_mm=.01),{}):
            spec['drape'] = opt
            after,keys,info = drape._belt_response(objects,base,rig,spec,w,poses,pose,1,prior)
            if opt:
                assert not keys and prior==after
                continue
            assert info['accepted'] and belt.name in keys
            assert prior[0]==after[0] and not after[1]['crossings']
    print('PASS waist strap follows hip flexion, retains rest fit and rolls back a failed proposal')
