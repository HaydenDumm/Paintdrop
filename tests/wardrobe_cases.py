import bpy
import time
import numpy as np
from importlib import import_module


def test_wardrobe(pkg):
    live=import_module(pkg+'.live')
    bpy.ops.mesh.primitive_cylinder_add(vertices=64,radius=.12,depth=.5)
    obj=bpy.context.object
    def run(action,**kw):
        r=live.dispatch(dict(action=action,object=obj.name,**kw))
        for _ in range(600):
            if r.get('state') not in ('running','rebasing'):
                assert r.get('state')!='failed',r
                return r
            time.sleep(.04)
            r=live.status(r['job'])
        raise TimeoutError
    before=live.geometry(obj.data)['v']
    design=dict(name='Band',z=[-.03,.03],fit='strap',thickness_mm=2,tilt=.15,resolution=128)
    r=run('garment',design=design,fabric='leather',proof='three')
    assert r['triangle_pairs']==[0,0],r
    preview_path=r['preview']
    preview=bpy.data.images.load(r['preview'])
    rgb=live.pixels(preview)
    assert np.any(rgb[:,:384]!=rgb[:,384:]),'preview did not show the addition'
    bpy.data.images.remove(preview)
    assert run('apply',job=r['job'])['state']=='applied'
    belt=bpy.data.objects['Band']
    assert belt.modifiers[0].type=='SOLIDIFY' and belt.data.uv_layers.active
    assert all(n.image.packed_file for n in live.images(belt.data.materials[0]).values())
    original=obj
    obj=belt
    tint=run('texture',reference=preview_path,crop=[0,0,1,1],design=dict(keep_light=True,paint=0))
    assert tint['layer_texels']>0
    pigment=run('texture',fabric='leather',design=dict(paint=.8,wear=.6,edges=True,seams=[[[.2,.2],[.7,.8]]],glow_rgb=[.19,.24,.37],tolerance=.4))
    assert pigment['hem_texels'] and pigment['wear_texels'] and pigment['glow_texels'] and pigment['layer_texels']
    run('apply',job=pigment['job'])
    assert live.materials.shader(belt.data.materials[0]).inputs['Emission Strength'].is_linked
    assert run('rollback',job=pigment['job'])['state']=='reverted'
    obj=original
    print('PASS object-space paint, edge wear, masked emission and material rollback')
    belt.modifiers[0].thickness=.003
    prefs=run('feedback',job=r['job'])
    assert abs(prefs['design']['thickness_mm']-3)<.001
    try:
        run('rollback',job=r['job'])
        raise AssertionError('clobbered edits')
    except ValueError:
        pass
    print('PASS garment thickness, material, learned gauge and rollback protection')
    r=run('garment',design=dict(design,name='Outer',tilt=0,gap_mm=1),parts=['Band'])
    assert r['triangle_pairs'][1]==0,r
    run('apply',job=r['job'])
    assert run('rollback',job=r['job'])['state']=='reverted'
    assert np.array_equal(before,live.geometry(obj.data)['v'])
    print('PASS layered band and independent rollback')
    guide=dict(points=[[0,0,.25],[0,-.1,.27],[0,-.14,.2],[.04,-.16,.13]])
    spec=dict(name='Locks',guides=[guide],children=2,resolution=128)
    r=run('hair',design=spec)
    assert r['locks']==3 and r['fabric']=='hair'
    run('apply',job=r['job'])
    hair=bpy.data.objects['Locks']
    assert len(hair.data.loop_triangles)==r['control_triangles']
    assert hair.data.vertices[0].co.length>0
    atlas=live.array(hair.data.uv_layers.active.data,'uv',2)
    assert atlas.min()>0 and atlas.max()<1
    tiles=atlas[:3*12*20*4].reshape(3,-1,2)
    assert tiles[0,:,0].max()<tiles[1,:,0].min()
    assert run('rollback',job=r['job'])['state']=='reverted'
    r=run('hair',design=spec)
    obj.data.vertices[0].co.y+=.001
    try:
        run('apply',job=r['job'])
        raise AssertionError('stale hair')
    except ValueError as e:
        assert 'changed' in str(e)
    obj.data.vertices.foreach_set('co',before.ravel())
    obj.data.update()
    print('PASS tapered locks, child strands, closed ends and stale guard')
    im=bpy.data.images.new('mask',128,128,alpha=True)
    pixels=np.zeros((128,128,4),'f')
    pixels[14:114,36:92]=1
    im.pixels.foreach_set(pixels.ravel())
    im.filepath_raw=str(live.bridge.INFO_FILE.parent/'mask.png')
    im.file_format='PNG'
    im.save()
    view=dict(view='front',crop=[0,0,1,1],frame=[-.32,-.32,.32,.32],reference=im.filepath_raw)
    r=run('silhouette',views=[view],strength=.8,design=dict(limit=.03))
    a,b=r['iou']['front']
    assert b>a+.08 and b>.97 and r['max_move']<=.030001,r
    run('apply',job=r['job'])
    assert run('rollback',job=r['job'])['state']=='reverted'
    assert np.array_equal(before,live.geometry(obj.data)['v'])
    blocked=run('silhouette',views=[view],parts=['Band'],strength=.6,design=dict(limit=.03))
    assert blocked['contacts'][1][0]<=blocked['contacts'][0][0]
    cropped=run('silhouette',views=[dict(view,visible=[.5,0,1,1])],strength=.8,design=dict(limit=.03))
    patch=np.load(live._jobs[cropped['job']]['path']/'delta.npy')
    assert not patch[before[:,0]<-.01].any() and patch[before[:,0]>.01].any()
    print('PASS fixed frame silhouette IoU, occlusion and rollback',a,b)

    budget=run('budget',parts=['Band'])
    assert budget['evaluated']>budget['base'] and budget['limit']==150000
    print('PASS evaluated triangle budget')
    group=obj.vertex_groups.new(name='Front')
    group.add([v.index for v in obj.data.vertices if v.co.y<0],1,'REPLACE')
    panel=run('garment',region='panel',design=dict(name='Apron',fit='panel',group='Front',resolution=128))
    assert panel['hem_vertices']>0 and panel['triangle_pairs'][1]==0,panel
    run('apply',job=panel['job'])
    assert run('rollback',job=panel['job'])['state']=='reverted'
    print('PASS UV panel with open hem')
    curve=bpy.data.curves.new('Guide','CURVE')
    curve.dimensions='3D'
    path=curve.splines.new('BEZIER')
    path.bezier_points.add(2)
    for p,xyz in zip(path.bezier_points,[(0,0,.25),(0,-.11,.21),(.06,-.17,.12)]):
        p.co=xyz
        p.handle_left_type=p.handle_right_type='AUTO'
    ob=bpy.data.objects.new('Guide',curve)
    bpy.context.collection.objects.link(ob)
    bpy.context.view_layer.update()
    r=run('hair',design=dict(name='Fringe',curve=ob.name,resolution=128))
    assert r['locks']==1
    path.bezier_points[1].co.x=.02
    try:
        run('apply',job=r['job'])
        raise AssertionError('stale guide')
    except ValueError as e:
        assert 'Guide changed' in str(e)
    print('PASS Bezier guide and artist edit guard')

    curve.bevel_depth=.003
    bpy.context.view_layer.update()
    names=['Band',ob.name]
    budget=run('budget',parts=names)
    report=run('game_copy',parts=names,design=dict(target=1600,protect=[obj.name],checks=[[obj.name,'Band']]))
    assert report['checked']==1 and report['crossings'][0]==0
    assert report['before']==budget['evaluated'] and report['after']<=1600,report
    assert np.array_equal(before,live.geometry(obj.data)['v'])
    with bpy.data.libraries.load(report['copy']) as (src,dst):
        assert len(src.objects)==3 and len(src.scenes)==1
    print('PASS evaluated mesh and curve copy',report['before'],report['after'])

    # Open, front-facing panel through a spherical obstacle.
    bpy.ops.mesh.primitive_uv_sphere_add(radius=.1)
    core=bpy.context.object
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=30,y_subdivisions=30,size=.3,location=(0,0,.09))
    obj=bpy.context.object
    solid=obj.modifiers.new('Cloth','SOLIDIFY')
    solid.thickness=.002
    solid.offset=-1.
    assert run('audit',detail=True,evaluated=True,parts=[core.name])['evaluated']
    trial=run('refit',parts=[core.name],strength=1,design=dict(gap_mm=2,limit_mm=20))
    assert trial['triangle_pairs'][0]>0 and trial['triangle_pairs'][1]==0,trial
    assert 0<trial['max_mm']<=20 and trial['clearance_mm']==4
    run('apply',job=trial['job'])
    assert 'intersection '+core.name not in run('audit',detail=True,evaluated=True,parts=[core.name])['candidates']
    assert run('feedback',job=trial['job'])['strength']>.99
    assert run('rollback',job=trial['job'])['state']=='reverted'
    print('PASS bounded panel collision correction',trial['triangle_pairs'])
