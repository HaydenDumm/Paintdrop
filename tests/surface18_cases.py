"""Regression tests for visible multi-view material fitting in a detached job."""
import json
import tempfile
import time
from pathlib import Path
from importlib import import_module
from types import SimpleNamespace

import bpy
import numpy as np


def test_surface18(pkg):
    vision = import_module(pkg+'.vision')
    live = import_module(pkg+'.live')
    surface = import_module(pkg+'.surface18')
    tailor = import_module(pkg+'.tailor')

    def job(obj,design):
        result = live.dispatch(dict(action='studio',object=obj.name,design=design))
        token = result['job']
        try:
            for _ in range(450):
                status = live.status(token)
                if status['state']!='running':
                    assert status['state']=='ready',status
                    report = json.loads(Path(status['report']).read_text())
                    assert Path(status['copy']).is_file()
                    return report
                time.sleep(.1)
            raise AssertionError('Surface job timed out')
        finally:
            live.forget(token)

    assert surface.kind(['elizabeth_leather'])=='leather'
    assert surface.kind(['Cloth_buckles'])=='metal'
    assert surface.kind(['hair fringe'])=='hair'
    assert surface.kind(['Eyeball.L']) is None
    assert surface.kind(['pelt'])=='fur'
    print('PASS reference material classification protects eyes and handles fur')

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        y,x = np.mgrid[-80:80,-80:80]
        a = np.full((160,160,3),.075,'f')
        a[x*x+y*y<64*64] = 128/255
        png = root/'target.png'
        vision.image(png,a)
        cam = vision.Camera({'reference':str(png),'view':'front','frame':[-1,-1,1,1]},[],'-Y',160)
        assert np.allclose(cam.target[80,80],128/255,atol=.001)
        image = bpy.data.images.load(str(png),check_existing=False)
        try:
            encoded = vision.srgb(vision.sample(image,np.array([[.5,.5]]),{}))
            assert np.allclose(encoded,128/255,atol=.001),encoded
        finally:
            bpy.data.images.remove(image)
        assert abs(vision.srgb(.5)*255-188)<1
        print('PASS byte PNG midgray remains 128, linear material midgray converts to 188')
        checker = np.zeros((2,2,3),'f')
        checker[:,1] = 1
        vision.image(root/'checker.png',checker)
        image = bpy.data.images.load(str(root/'checker.png'),check_existing=False)
        try:
            q = np.array([[.5,.5],[.25,.75],[.75,.25]])
            encoded = vision.srgb(vision.sample(image,q,{}))
            xq,yq,t = surface.taps(q,2,2)
            assert np.allclose(encoded,surface.mix_rgb(checker[yq,xq],t))
            assert abs(encoded[0,0]*255-188)<1
        finally:
            bpy.data.images.remove(image)
        print('PASS sheet preview and transfer interpolate sRGB texels in linear light')

        # A gold belt in front of purple denim in just one view must not
        # leave a yellow streak behind when the jeans articulate.
        swatch = np.ones((16,16,4),'f')
        swatch[:,:,:3] = (.27,.25,.38)
        swatch[::2,:,:3] += .055
        grid = (np.indices((16,16)).reshape(2,-1).T[:,::-1]+.5)/16.
        ref = swatch[:,:,:3].reshape(-1,3).copy()
        ref[84:122] = (.87,.58,.20)
        patch = SimpleNamespace(v=np.eye(3),f=np.array([[0,1,2]]))
        camera = SimpleNamespace(name='front',depth=1)
        observation = (camera,np.zeros(256,'i'),np.full((256,3),1/3),grid,ref)
        *_,confidence = surface.fit(patch,[observation],swatch,
                np.tile([0,1,0],(3,1)),dict(protect=True,delight=.65),'denim')
        assert not confidence[84:122].any() and confidence[:84].mean()>.8
        print('PASS projected gold belt is rejected on textured denim')

        bpy.ops.mesh.primitive_uv_sphere_add(radius=.16,segments=30,ring_count=24,location=(0,0,0))
        obj = bpy.context.object
        obj.name = 'PD18 shirt'
        mat = tailor.material('PD18 test jersey',(.08,.06,.04))
        obj.data.materials.append(mat)
        a[(x*x+y*y<64*64)&(x>0)] = (.65,.35,.22)
        vision.image(png,a)
        views = [dict(reference=str(png),view=v,frame=[-.2,-.2,.2,.2]) for v in ('front','back')]
        style = root/'style.json'
        style.write_text(json.dumps(dict(schema=1,profile=dict(materials={obj.name:'knit'}))))
        design = dict(views=views,resolution=160,surface=dict(style=str(style),resolution=128))
        outcome = job(obj,design)
        report = outcome['surface']
        assert report['changed']==1 and report['samples']>2000,report
        material = report['materials'][obj.name]
        assert material['kind']=='knit' and {'ao','roughness','normal'}<=set(material['maps'])
        assert all(b<a for a,b in material['views'].values()),material
        before,after = outcome['sheet']['color_mae'][obj.name]
        assert after<before and abs(after-material['mae_255'][1])<.25
        assert mat==obj.data.materials[0] and not any(n.type=='TEX_IMAGE' for n in mat.node_tree.nodes)
        print('PASS multiview pigment fit, style override, AO, textile roughness and normal on isolated copy')

        mesh = obj.data
        mesh.uv_layers.remove(mesh.uv_layers.active)
        attr = mesh.color_attributes.new(name='Reference',type='FLOAT_COLOR',domain='POINT')
        pigment = np.tile([.04,.05,.08,1.],(len(mesh.vertices),1)).astype('f')
        attr.data.foreach_set('color',pigment.ravel())
        node = mat.node_tree.nodes.new('ShaderNodeVertexColor')
        node.layer_name = attr.name
        mat.node_tree.links.new(node.outputs['Color'],mat.node_tree.nodes['Principled BSDF'].inputs['Base Color'])
        part = vision.Part(obj)
        color = part.color(np.array([0]),np.array([[.2,.6,.2]]),{})
        assert np.allclose(color,vision.srgb(pigment[:1,:3]))
        result = job(obj,design)
        assert result['sheet']['materials'][obj.name][0]['color']=='vertex'
        surface_report = result['surface']['materials'][obj.name]
        assert surface_report['mae_255'][1]<surface_report['mae_255'][0]
        assert 'vertex_color' in surface_report['maps'] and 'vertex_roughness' in surface_report['maps']
        assert len(mesh.color_attributes)==1
        print('PASS direct reconstruction color attributes without UVs are sampled and fitted on a copy')
        design['surface'] = dict(style={'painterly':{'quiet':[obj.name]}})
        report = job(obj,design)['surface']
        assert not report['changed'] and report['skipped'][obj.name]=='protected by style'
        print('PASS painterly quiet labels protect existing vertex paint')
        bpy.data.objects.remove(obj,do_unlink=True)
