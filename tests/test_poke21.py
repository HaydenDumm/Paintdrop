"""blender -b --factory-startup --python-exit-code 1 --python tests/test_poke21.py"""
from pathlib import Path
import json
import sys
import tempfile
import types

import bpy
import numpy as np

package = types.ModuleType('testpd')
package.__path__ = [str(Path(__file__).resolve().parents[1]/'paintdrop')]
sys.modules['testpd'] = package
from testpd import forms, inspector20, layers, links21, poke21


def part(name, vertices, faces=((0, 1, 2, 3),)):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def plane(name, size=.01, z=0.):
    return part(name, [(0,0,z), (size,0,z), (size,size,z), (0,size,z)])


def check(directory):
    body = plane('Shared body')
    garment = part('Top', [(0,0,-.001), (.01,0,.001), (.01,.01,.001), (0,.01,-.001)])
    before = forms.field(body.data.vertices)
    for frame in range(1,6):
        garment.location.z = .0005*(frame-3)
        garment.keyframe_insert(data_path='location',frame=frame)
    bpy.context.scene.frame_set(3)
    options = dict(body=body.name, garment=garment.name, frames=[1,2,3,4,5])
    measured = poke21.run('poke',options,directory)
    json.dumps(measured, allow_nan=False)
    print('POKE', measured['worst'], measured['seconds'])
    areas = [p['area_mm2'] for p in measured['poses']]
    assert np.allclose(areas, [47.5,97.5,72.5,47.5,22.5,0.], rtol=.10), areas
    assert measured['seconds'] < 20 and measured['worst']['pose'] == 'frame 1'
    assert not len(body.modifiers) and bpy.context.scene.frame_current == 3
    image = bpy.data.images.load(measured['picture'])
    rgba = np.array(image.pixels[:]).reshape(-1,4)
    assert ((rgba[:,0]>.75) & (rgba[:,1]<.15)).sum() > 100
    bpy.data.images.remove(image)
    assert measured['recommendation']['action'] == 'slim'
    result = poke21.apply(options, measured)
    assert body.modifiers[result['modifier']].type == 'DISPLACE'
    assert np.array_equal(forms.field(body.data.vertices), before)
    assert np.isclose(body.modifiers[result['modifier']].strength,-.0021)
    body.modifiers.remove(body.modifiers[-1])
    body.vertex_groups.remove(body.vertex_groups[-1])
    # Clean and externally hidden.
    blocker = plane('Outer',size=.05,z=.004)
    blocker.location=(-.02,-.02,0)
    clean = poke21.run('poke',dict(body=body.name,garment=blocker.name),directory)
    assert clean['worst']['area_mm2']==0 and clean['recommendation']['action']=='nothing'
    hidden = poke21.run('poke',dict(body=body.name,garment=garment.name,occluders=['Outer']),directory)
    assert hidden['worst']['area_mm2']==0
    # Localised holes in a closed coverage group are measured explicitly.
    patch = plane('Patch', .005, .001)
    covered = body.vertex_groups.new(name='Covered')
    covered.add([0,1,2,3],1.,'REPLACE')
    hole = dict(body=body.name,garment=patch.name,group='Covered',cover_gaps=True)
    missing = poke21.run('poke',hole,directory)
    assert abs(missing['worst']['area_mm2']-75.) < 7.5, missing
    assert missing['recommendation']['action']=='mask'
    try:
        poke21.apply(dict(hole,policy='bad'),missing)
        raise AssertionError('Invalid mask policy accepted')
    except ValueError:
        assert not body.modifiers and len(body.vertex_groups)==1 and not body.pd21_links
    twin = body.copy()
    bpy.context.scene.collection.objects.link(twin)
    result = poke21.apply(dict(hole,apply_group='Covered'), missing)
    assert not twin.modifiers and len(twin.vertex_groups)==1
    assert body.modifiers[result['modifier']].type == 'MASK'
    assert not body.modifiers[result['modifier']].show_viewport and len(body.pd21_links)==1
    # Quality allowances must not swallow other issues.
    other = part('Fold', [(0,0,0),(.01,0,0),(.01,.01,0),(0,.01,0),
                           (.04,0,0),(.05,0,0),(.05,.01,0),(.04,.01,0)],
                 [(0,1,2,3),(4,5,6,7)])
    other.vertex_groups.new(name='Hem').add([0,1,2,3],1.,'REPLACE')
    for name in ['Solid','New fabric']:
        other.data.materials.append(bpy.data.materials.new(name))
    other.data.polygons[1].material_index=1
    uv = other.data.uv_layers.new()
    uv.data.foreach_set('uv', np.zeros(len(uv.data)*2,'f'))
    other['pd_intended']=json.dumps(dict(hems='Hem',solid_materials=['Solid'],contacts={'Top':'Hem'}))
    bpy.context.view_layer.update()
    check = inspector20.review(other,dict(parts=['Top']))
    print('INSPECTOR',check)
    assert check['intended']['Open boundaries']==4 and check['affected_vertices']['Open boundaries']==4
    assert check['intended']['Collapsed UVs']==2 and check['affected_vertices']['Collapsed UVs']==4
    assert check['intended']['Contact with Top'] and check['contacts']['Top']==0
    check = inspector20.review(other,dict(parts=['Top'],design=dict(intended={})))
    detail = check['contact_details']['Top']
    assert detail['visible'] and detail['depth_mm'] > .5, detail
    hits=layers.contacts([['Fold','Top']], detailed=True,occluders=['Outer'])[0]
    print('CONTACT',hits)
    assert hits['depth_mm']>0 and not hits['visible']
    assert bpy.context.mode=='OBJECT' and np.array_equal(forms.field(body.data.vertices),before)
    print('PASS poke, visibility, signal proof, slim, mask, quality, contact details')


if __name__=='__main__':
    assert bpy.app.background
    links21.register()
    try:
        with tempfile.TemporaryDirectory() as temp:
            check(Path(temp))
    finally:
        links21.unregister()
