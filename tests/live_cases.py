# Runs inside the isolated Blender installation used by run_tests.py.
import time
import json
import bpy
import numpy as np


def live_tests(pkg):
    from importlib import import_module
    live = import_module(pkg+'.live')
    def call(action, **args):
        return json.loads(live.call(dict(action=action, **args)))
    def ready(key):
        for _ in range(600):
            result = call('status',job=key)
            if result['state']!='running':
                assert result['state']=='ready',result
                return result
            time.sleep(.1)
        raise TimeoutError('Worker timeout')

    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16)
    o = bpy.context.object
    a = call('inspect')
    assert call('inspect',since=a['revision'])['mesh']=='unchanged'
    assert hasattr(bpy.context.scene,'dotsculpt')
    job = call('polish',center=[0,0,1],radius=.9)['job']
    v = min(o.data.vertices,key=lambda v:v.co.z)
    v.co.x += .022
    expected = v.co.copy()
    ready(job)
    result = call('apply',job=job)
    assert result['preserved']==1 and expected==v.co and result['vertices']>0,result
    print('PASS concurrent local sculpt, preserved untouched patch')
    job = call('polish')['job']
    o.data.vertices[22].co.x += .02
    ready(job)
    assert call('apply',job=job)['state']=='rebasing'
    ready(job)
    assert call('apply',job=job)['state']=='applied'
    assert call('feedback',job=job,note='round')['count']==1
    assert call('inspect')['preferences']['polish']['note']=='round'
    print('PASS rebase and approved brush preferences')
    mat = bpy.data.materials.new('cloth')
    mat.use_nodes = True
    o.data.materials.append(mat)
    nodes = mat.node_tree.nodes
    tex = nodes.new('ShaderNodeTexImage')
    tex.image = bpy.data.images.new('sample',64,64)
    tex.image.pixels.foreach_set(np.tile(np.array([.2,.2,.4,1],'f'),4096))
    mat.node_tree.links.new(tex.outputs[0],nodes['Principled BSDF'].inputs['Base Color'])
    dest = str(live.bridge.INFO_FILE.parent/'swatch.png')
    ref = bpy.data.images.new('cloth sample',32,32)
    ref.pixels.foreach_set(np.tile(np.array([.32,.25,.34,1],'f'),1024))
    ref.filepath_raw = dest
    ref.file_format = 'PNG'
    ref.save()
    bump = nodes.new('ShaderNodeNormalMap')
    img = nodes.new('ShaderNodeTexImage')
    img.image = bpy.data.images.new('denim N',64,64)
    img.image.colorspace_settings.name = 'Non-Color'
    img.image.pixels.foreach_set(np.tile(np.array([.5,.5,1,1],'f'),4096))
    mat.node_tree.links.new(img.outputs[0],bump.inputs['Color'])
    mat.node_tree.links.new(bump.outputs[0],nodes['Principled BSDF'].inputs['Normal'])
    job = call('texture',reference=dest,crop=[0,0,1,1],weave=True)['job']
    assert call('texture',reference=dest,crop=[0,0,1,1],weave=True)['job']==job
    print('PASS identical requests reuse worker')
    o.data.vertices[0].co.x += .1
    expected = o.data.vertices[0].co.copy()
    result = ready(job)
    start,end = result['median_error_255']
    assert end < start, result
    assert call('apply',job=job)['state']=='applied'
    assert o.data.materials[0]!=mat and o.data.vertices[0].co==expected
    maps = live.images(o.data.materials[0])
    assert result['normal'] and maps['normal'].image.packed_file
    assert np.std(live.pixels(maps['normal'].image)[:,:,0])>.001
    assert call('apply',job=job)['state']=='applied'
    print('PASS packed normals and idempotent apply')
    print('PASS swatch calibration and parallel mesh edit',result)
    job = call('texture')['job']
    ready(job)
    o.data.materials[0] = mat
    try:
        call('apply',job=job)
    except ValueError:
        pass
    else:
        raise AssertionError('overwrote material')
    assert call('preview')['base_preserved']
    live.close()
    print('PASS stale material refused and preview remains editable')
