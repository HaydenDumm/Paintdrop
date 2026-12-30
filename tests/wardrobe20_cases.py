"""Native Blender checks for garment cuts, maps, clearance and small edits."""
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
import numpy as np


def test_wardrobe20(pkg):
    quick, forms, cloth, tailor, textile, wardrobe = [
        import_module(pkg+'.'+m) for m in ('quick','forms','clothing','tailor','textile20','wardrobe20')]

    def submit(obj, **spec):
        trial=quick.run(obj,dict(design=spec))
        assert trial['state']=='preview'
        record=quick.run(obj,dict(design=spec,since=trial['since'],confirmed=True))
        assert record['state']=='applied'
        return record

    def expect_error(fn):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError('Invalid wardrobe request accepted')

    bpy.ops.mesh.primitive_uv_sphere_add(segments=36,ring_count=30,radius=.35,location=(0,0,0))
    body=bpy.context.object
    body.name='Wardrobe test actor'
    while body.data.uv_layers:
        body.data.uv_layers.remove(body.data.uv_layers.active)
    coords=forms.coords(body)
    group=body.vertex_groups.new(name='Test panel')
    group.add(np.flatnonzero(abs(coords[:,2])<.19).tolist(),1.,'REPLACE')
    base=dict(task='garment',pattern='selection',group=group.name,fabric='denim',color='#5C6492',
              stitch=True,physics=False,resolution=128)
    check=quick.run(body,dict(design=base))
    assert check['color']=='#5C6492' and not body.modifiers
    body.data.vertices[0].co.z+=.001
    assert quick.run(body,dict(design=base,since=check['since'],confirmed=True))['state']=='changed'
    body.data.vertices[0].co.z=coords[0,2]
    result=submit(body,**base)
    assert result['trim_faces']>0 and result['contact']['after']==[0]
    panel=bpy.data.objects[result['object']]
    assert np.array_equal(coords,forms.coords(body))
    assert cloth.modifier(panel).is_bound and panel.modifiers[-1].type=='SOLIDIFY'
    assert panel.data.uv_layers.active and not body.data.uv_layers
    maps=[n.image for mat in panel.data.materials for n in mat.node_tree.nodes if n.type=='TEX_IMAGE']
    assert len(maps)==4 and all(im.packed_file for im in maps)
    assert sum(im.colorspace_settings.name=='Non-Color' for im in maps)==2
    print('PASS fitted garment follows its source with stitched hems, local UVs and packed PBR maps')

    masks=panel['pd_masks']
    center=np.argmin(forms.weights(panel,masks[0]))
    pins=panel.vertex_groups[masks[1]]
    pins.add([int(center)],.35,'REPLACE')
    fit=dict(task='outfit_fit',tightness=.83,gap_mm=2.9,thickness_mm=1.3)
    preview=quick.run(panel,dict(design=fit))
    mod=panel.modifiers[wardrobe.PANEL]
    mod.offset+=.0004
    assert quick.run(panel,dict(design=fit,since=preview['since'],confirmed=True))['state']=='changed'
    record=submit(panel,**fit)
    assert record['gap_mm']==2.9 and abs(pins.weight(int(center))-.35)<1.e-6
    assert abs(mod.offset*1000*cloth._scale(panel)-2.9)<.001
    assert panel.modifiers[wardrobe.HEM].offset==mod.offset
    saved=tailor.controls(panel)
    def reject():
        raise ValueError('Simulated contact regression')
    expect_error(lambda:tailor.tune(panel,dict(tightness=.3),True,verify=reject))
    assert panel['_pd_tightness']==.83
    assert all(np.array_equal(saved[k],v) for k,v in tailor.controls(panel).items())
    print('PASS rejected fit restores weights without quantizing painted masks')
    outer=submit(body,**dict(base,support=panel.name,fabric='armor',stitch=False))
    obj=bpy.data.objects[outer['object']]
    assert obj.modifiers[wardrobe.LAYER].target==panel and outer['contact']['after']==[0,0]
    expect_error(lambda:submit(obj,task='outfit_fit',gap_mm=.1))
    expect_error(lambda:submit(panel,task='outfit_fit',gap_mm=20.))
    expect_error(lambda:submit(body,**dict(base,physics=True,fabric='armor')))
    print('PASS layered support clearance, stale preview refusal and locked artist pin weights')

    with TemporaryDirectory() as tmp:
        # A test fixture generated in Blender. Blue fabric across the waist.
        path=Path(tmp)/'pattern.png'
        image=bpy.data.images.new('Test swatch',96,96,alpha=True)
        buf=np.ones((96,96,4),'f')
        buf[21:75,:,:3]=(.17,.24,.72)
        image.pixels.foreach_set(buf.ravel())
        image.update()
        image.filepath_raw=str(path)
        image.file_format='PNG'
        image.save()
        bpy.data.images.remove(image)
        cfg=dict(reference=str(path),crop=[.4,.4,.6,.6],fabric='silk',style='natural',resolution=128)
        expected=textile.swatch(cfg)
        old=panel.active_material
        paint=submit(panel,task='textile',**cfg)
        assert old!=panel.active_material and paint['color']==expected['hex']
        color=import_module(pkg+'.swatches').from_hex(paint['color'])
        assert color[2]>color[0]+.3
        info=submit(body,task='garment',trace=True,physics=True,self_collision=True,**cfg)
        shirt=bpy.data.objects[info['object']]
        sim=shirt.modifiers[wardrobe.DRAPE]
        assert sim.collision_settings.use_self_collision and sim.collision_settings.use_collision
        assert abs(sim.settings.mass-.08)<1.e-5 and info['color']==expected['hex']
        assert abs(forms.coords(shirt)[:,2]).max()<.25
    print('PASS reference pigment cut and reskin, silk simulation and self collision')


    from mathutils import Matrix
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32,ring_count=24,radius=.28)
    support=bpy.context.object
    bpy.ops.object.armature_add()
    rig=bpy.context.object
    bone=rig.data.bones[0]
    support.modifiers.new('Armature','ARMATURE').object=rig
    support.vertex_groups.new(name=bone.name).add(list(range(len(support.data.vertices))),1.,'REPLACE')
    region=support.vertex_groups.new(name='Elbow')
    region.add(np.flatnonzero(abs(forms.coords(support)[:,2])<.15).tolist(),1.,'REPLACE')
    bpy.context.view_layer.update()
    plate=submit(support,task='garment',pattern='selection',group=region.name,rigid_bone=bone.name,
                 fabric='armor',resolution=128,trim=True)
    armor=bpy.data.objects[plate['object']]
    assert plate['contact']['after']==[0] and cloth.modifier(armor).is_bound
    assert not any(m.type in ('SHRINKWRAP','CLOTH') for m in armor.modifiers)
    pb=rig.pose.bones[bone.name]
    source,_=wardrobe._positions(armor)
    matrix=rig.matrix_world@pb.matrix
    pb.matrix_basis=Matrix.Rotation(.4,4,'Z')
    bpy.context.view_layer.update()
    transform=np.array((rig.matrix_world@pb.matrix)@matrix.inverted())
    new,_=wardrobe._positions(armor)
    assert np.max(abs(new-source))>.001
    assert np.allclose(new,source@transform[:3,:3].T+transform[:3,3],atol=.00001)
    print('PASS single-bone armor retains the fitted shell and moves as a rigid plate')
