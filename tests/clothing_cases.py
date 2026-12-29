import bpy
from importlib import import_module
import numpy as np


def test_clothing(pkg):
    live = import_module(pkg+'.live')
    cf = import_module(pkg+'.clothing')

    def positions(o):
        mesh = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        return np.array([v.co[:] for v in mesh.vertices])

    def run(o, mode, parts=(), mm=0):
        return live.dispatch(dict(action='clothing', object=o.name, parts=[p.name for p in parts],
                                  design=dict(mode=mode, thickness_mm=mm)))

    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=.11)
    body = bpy.context.object
    body.shape_key_add(name="Basis")
    key = body.shape_key_add(name="Fit")
    key.value = 1
    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=.12, depth=.055, end_fill_type='NOTHING')
    shirt = bpy.context.object
    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=.14, depth=.015, end_fill_type='NOTHING')
    belt = bpy.context.object
    before = positions(shirt)
    base = positions(belt)
    assert run(body,'link',[shirt,belt])['state']=='linked'
    assert run(belt,'status')['body']==body.name
    assert cf.single_source(body) and body.data.users==2
    assert np.allclose(positions(shirt),before,atol=1.e-6)
    try:
        run(body,'link',[shirt])
        raise AssertionError("duplicate binding")
    except ValueError:
        pass
    for vertex in key.data:
        vertex.co.x += .006
    body.data.update()
    bpy.context.view_layer.update()
    after = positions(shirt)
    assert np.allclose(after-before,[.006,0,0],atol=1.e-6)
    assert np.allclose(positions(belt)-base,[.006,0,0],atol=1.e-6)
    assert run(shirt,'keep')['state']=='kept'
    assert np.allclose(positions(shirt),after,atol=1.e-6)
    assert run(belt,'release')['state']=='released'
    assert np.allclose(positions(belt),base,atol=1.e-6)
    assert body.data.users==1
    assert run(body,'link',[shirt],1.5)['state']=='linked'
    assert shirt.modifiers[-1].type=='SOLIDIFY' and len(positions(shirt))==2*len(before)
    assert np.isclose(shirt.modifiers[-1].thickness,.0015/bpy.context.scene.unit_settings.scale_length)
    run(shirt,'release')
    try:
        run(body,'link',[belt,shirt],1.)
        raise AssertionError("accepted duplicate thickness")
    except ValueError:
        assert not belt.modifiers and body.data.users==1
    for o in [body,shirt,belt]:
        bpy.data.objects.remove(o,do_unlink=True)
    print('PASS clothing fit, keys, cleanup, single-shell thickness and bake')
