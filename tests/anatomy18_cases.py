"""Exercise retopology guides and corrective interpolation on small synthetic meshes."""
from importlib import import_module
import json
import bpy
import numpy as np


def test_anatomy18(pkg):
    anatomy = import_module(pkg+'.anatomy18')
    thigh = import_module(pkg+'.thigh')
    forms = import_module(pkg+'.forms')
    playback = import_module(pkg+'.playback')
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32,ring_count=18,radius=1.4)
    head = bpy.context.object
    head.name = 'PD18 head'
    head.shape_key_add(name='Basis',from_mix=False)
    sculpt = head.shape_key_add(name='Artist edit',from_mix=False)
    sculpt.data[0].co.z += .002
    sculpt.value = .5
    before = forms.coords(head)
    opts = dict(type='human',face=head.name,guides=True,quads=620,
                centers=[[-.5,-.72,0.],[.5,-.72,0.]])
    info = anatomy.run([head],None,dict(anatomy=opts,forward='-Y'))
    assert np.array_equal(forms.coords(head),before)
    assert {'upper lid.L','lower lid.R','lips','jaw'} <= set(info['regions'][head.name])
    assert {'Eye.L','Eye.R','Lips'} <= set(info['features']['patches']), info
    for name in ('features','cage'):
        guide = bpy.data.objects[info[name]['object']]
        assert guide.hide_get() and guide.hide_render
        assert all(len(f.vertices)==4 and f.area>0. for f in guide.data.polygons)
    assert info['cage']['boundary_edges']==0
    assert info['cage']['nonmanifold_vertices']==0
    assert info['cage']['self_contacts'][1]<=info['cage']['self_contacts'][0]
    assert head.data.shape_keys.key_blocks['Artist edit'].value==.5
    json.dumps(info,allow_nan=False)
    print('PASS feature loops and separate quad cage leave keyed source geometry intact')
    head.name = 'PD18 tail'
    options = dict(type='auto', regions=[dict(object=head.name,name='tip',center=[0,0,1.4],radii=.7)])
    info = anatomy.run([head],None,dict(anatomy=options))
    assert info['type']=='creature' and {'tail','tip'} <= set(info['regions'][head.name])
    assert 'hip.L' not in info['regions'][head.name]
    artist_group = head.vertex_groups[anatomy.PREFIX+'tail']
    artist_group.add([0],.17,'REPLACE')
    next_report = anatomy.run([head],None,dict(anatomy=options))
    assert next_report['regions'][head.name]['tail']['source']=='existing'
    assert abs(artist_group.weight(0)-.17)<1.e-5
    print('PASS creature branch uses named anatomy and artist-defined regions')

    bpy.ops.object.armature_add(enter_editmode=True)
    rig = bpy.context.object
    bones = rig.data.edit_bones
    root = bones[0]
    root.name = 'hips'
    root.head = (0,0,1)
    root.tail = (0,0,1.23)
    for side,x in [('L',.14),('R',-.14)]:
        b = bones.new('thigh'+side)
        b.head = (x,0,1)
        b.tail = (x,0,.5)
        b.parent = root
    bpy.ops.object.mode_set(mode='OBJECT')
    points,faces = [],[]
    for x in (.14,-.14):
        for j,z in enumerate(np.linspace(.45,1.20,36)):
            k = len(points)
            for i in range(20):
                t = np.pi*i/10
                points.append((x+.1*np.cos(t),.12*np.sin(t),z))
                if j:
                    n = (i+1)%20
                    faces.append((k+i-20,k+n-20,k+n,k+i))
    mesh = bpy.data.meshes.new('PD18 legs')
    mesh.from_pydata(points,[],faces)
    mesh.update()
    obj = bpy.data.objects.new('PD18 legs',mesh)
    bpy.context.collection.objects.link(obj)
    skin = obj.modifiers.new('Skin','ARMATURE')
    skin.object = rig
    x,y,z = np.asarray(points).T
    w = forms.ramp(1.01,.75,z)
    groups = {'thighL':w*(x>0),'thighR':w*(x<0),'hips':1.-w}
    for name,value in groups.items():
        anatomy.tailor.mask(obj,name,value)
    bpy.context.view_layer.update()
    rest = forms.coords(obj)
    opts = dict(forward='-Y',anatomy=dict(hips=True))
    report = anatomy.run([obj],rig,opts)
    assert report['hips']['keys']>0,report['hips']
    assert any(r[obj.name]['after']['dip_mm']<r[obj.name]['before']['dip_mm']
               for r in report['hips']['poses'].values())
    assert np.array_equal(rest,forms.coords(obj))
    assert {'quadriceps.L','hamstrings.R','hip.R','knee.L'} <= set(report['regions'][obj.name])
    keys = [k for k in mesh.shape_keys.key_blocks if k.name.startswith(thigh.PREFIX)]
    with playback.preview(rig) as pose:
        for angle in (-30,0,5):
            pose(thigh.bend(rig.data.bones['thighL'],angle,-1))
            assert all(abs(k.value)<.001 for k in keys)
        active = []
        for angle in (38,51,64,77,90):
            pose(thigh.bend(rig.data.bones['thighL'],angle,-1))
            active.append(sum(k.value for k in keys))
            assert active[-1]<=1.001
            assert all(not k.value for k in keys if 'roll R' in k.name)
        assert max(active)>.99
    try:
        anatomy.run([obj],rig,opts)
        raise AssertionError('Stacked duplicate thigh responses')
    except ValueError as e:
        assert 'exists' in str(e)
    print('PASS forward-only pose-space hip support, independent sides and duplicate protection')
