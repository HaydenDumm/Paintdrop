"""End-to-end Blender checks for 0.1.1. Use the test runner's private profile."""
from importlib import import_module
import json
import time

import bpy
import numpy as np


def test_collaboration(pkg):
    live = import_module(pkg+'.live')
    def call(action, **kwargs):
        return live.dispatch(dict(action=action,**kwargs))

    def finish(key):
        for _ in range(1000):
            state = call('status',job=key)
            if state['state']!='running':
                assert state['state']=='ready',state
                return state
            time.sleep(.04)
        raise TimeoutError(key)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=48,ring_count=24)
    obj = bpy.context.object
    obj.name = 'Hero trousers'
    before = call('inspect')
    obj.data.vertices[40].co.x += .003
    summary = call('inspect',since=before['revision'])
    assert summary['moved']==1 and 'slots' not in summary, summary
    assert call('inspect',since=summary['revision'])['mesh']=='unchanged'
    assert call('regions')['regions']
    print('PASS incremental inspection and named region detection')

    cold = time.perf_counter()
    key = call('polish',center=[0,0,1],radius=.45,proof='front',symmetry=True)['job']
    r = finish(key)
    cold = time.perf_counter()-cold
    assert r['processed']<len(obj.data.vertices)//2,r
    assert call('proof',job=key)['data'].startswith('iVBOR')
    start = live.geometry(obj.data)['v']
    assert call('apply',job=key)['state']=='applied'
    assert (live._jobs[key]['checkpoint']/'patch.npz').is_file()
    bottom = min(obj.data.vertices,key=lambda v:v.co.z)
    bottom.co.z -= .01
    start[bottom.index] = bottom.co
    assert call('rollback',job=key)['state']=='reverted'
    assert np.array_equal(live.geometry(obj.data)['v'],start)
    print('PASS local brush, clay proof and sparse recovery with unrelated edits')

    times = []
    for i in range(8):
        t = time.perf_counter()
        key = call('polish',center=[0,0,1],radius=.45,strength=.32+i*.02)['job']
        r = finish(key)
        times.append(time.perf_counter()-t)
        assert r['warm']
        assert call('apply',job=key)['state']=='applied'
        assert len(live._jobs)<=4
    assert call('feedback',job=key)['learned'].keys()>={'fullness','folds'}
    print('PASS warm worker, bounded queue, eight consecutive edits and learning',round(cold,3),round(float(np.median(times)),3))

    mat = bpy.data.materials.new('Cotton jeans')
    mat.use_nodes = True
    obj.data.materials.append(mat)
    bs = live.materials.shader(mat)
    tex = mat.node_tree.nodes.new('ShaderNodeTexImage')
    tex.image = bpy.data.images.new('Unpainted',128,128)
    src = np.tile(np.array([.2,.22,.37,1],'f'),(128,128,1))
    tex.image.pixels.foreach_set(src.ravel())
    mat.node_tree.links.new(tex.outputs[0],bs.inputs['Base Color'])
    style = live.bridge.INFO_FILE.parent/'style.json'
    style.write_text(json.dumps({'schema':1,'profile':{'materials':{'Cotton jeans':'knit'},'painterly':{'strength':.7}}}))
    key = call('texture',maps=True,style=str(style),proof='back')['job']
    src[32:37,31:40,:3] = [1,0,.2]
    tex.image.pixels.foreach_set(src.ravel())
    r = finish(key)
    assert r['fabric']=='knit' and r['ao'] and r['roughness'] and r['normal'],r
    assert call('proof',job=key)['type']=='image'
    assert call('apply',job=key)['protected_texels']>=45
    new = obj.data.materials[0]
    assert live.materials.shader(new).inputs['Roughness'].is_linked
    assert len([n for n in new.node_tree.nodes if n.type=='TEX_IMAGE' and n.image.packed_file])==4
    edited = live.images(new)['color'].image
    assert np.allclose(live.pixels(edited)[34,35,:3],[1.,0.,.2])
    print('PASS simultaneous texture painting, style, proof, packed color/normal/roughness/AO')
    assert call('rollback',job=key)['state']=='reverted'
    assert obj.data.materials[0]==mat
    print('PASS material rollback preserves intervening brush strokes')

    key = call('texture',maps=True)['job']
    obj.data.vertices[4].co.y += .04
    finish(key)
    assert call('apply',job=key)['state']=='rebasing'
    finish(key)
    assert call('apply',job=key)['state']=='applied'
    assert call('status',job=key)['fabric']=='denim'
    print('PASS geometry-dependent bake rebases and auto-detects denim')
    key = call('texture',maps=True,follow=True)['job']
    finish(key)
    assert call('apply',job=key)['following']
    prior = obj.data.materials[0]
    obj.data.vertices[9].co.x += .005
    obj.data.update()
    bpy.context.view_layer.update()
    assert live.follow.due>0
    live.follow.due = time.monotonic()-.01
    live.follow.tick()
    again = call('status',job=key)['refresh']
    finish(again)
    assert obj.data.materials[0]==prior
    a,b = (live._jobs[k]['path'] for k in (key,again))
    assert np.array_equal(np.load(a/'paint.npy'),np.load(b/'paint.npy'))
    assert np.array_equal(np.load(a/'relief.npy'),np.load(b/'relief.npy'))
    assert call('apply',job=again)['following']
    maps = live.images(obj.data.materials[0])
    for channel,file in [('color','paint'),('normal','relief')]:
        original = np.load(b/(file+'.npy'))
        image = maps[channel].image
        assert image.packed_file and np.abs(live.pixels(image)-original).max()<.002
    print('PASS worker-packed PNG fidelity in Blender')

    assert call('unfollow')['state']=='stopped'
    protected = obj.data.materials[0]
    live.materials.shader(protected).inputs['Metallic'].default_value = .23
    try:
        call('rollback',job=again)
    except ValueError:
        assert obj.data.materials[0]==protected
    else:
        raise AssertionError('Rollback discarded a shader edit')
    print('PASS rollback respects later shader edits')
    print('PASS debounced sculpt refresh, no accumulated color or weave, approval before apply')
    key = call('polish')['job']
    call('cancel',job=key)
    live.close()
    assert not live._jobs and live.runner._process is None
    print('PASS cancellation and worker cleanup')

    m = bpy.data.meshes.new('Split plane')
    m.from_pydata([(0,0,0),(1,0,0),(1,1,0),(0,1,0),(1.001,0,0),(2,0,0),(2,1,0),(1.001,1,0)],
                  [],[(0,1,2,3),(4,5,6,7)])
    ob = bpy.data.objects.new('Split seam',m)
    bpy.context.collection.objects.link(ob)
    bpy.context.view_layer.update()
    audit = call('audit',object=ob.name)
    assert audit['weld_candidates']==4 and audit['boundary']==8,audit
    fixed = call('repair',object=ob.name,center=[1,.5,0],radius=.6)
    assert fixed['after']==6 and len(m.vertices)==8 and len(ob.modifiers)==1,fixed
    print('PASS scoped seam weld validated with original topology preserved')
    test_crown(pkg)


def test_crown(pkg):
    from types import SimpleNamespace
    isolate = import_module(pkg+'.sculpt.engine.branches').isolate
    y,x = np.mgrid[:240,-320:321]
    x = abs(x)
    body = (x<64)&(y>=90)
    def detect(mask):
        return isolate({'front':SimpleNamespace(mask=mask,x0=-320,y0=0,Q=1.)})[1]
    assert detect(body) is None
    single = body|((x>=44)&(x<55))
    assert detect(single) is None
    branched = body|((y>=98)&(y<116)&(x<221))
    for p in (86,142,213):
        branched |= (abs(x-p)<8)&(y<110)
    result = detect(branched)
    assert result and len(result)==3,result
    assert not detect(np.pad(branched[:,:321],((0,0),(0,320))))
    print('PASS conservative branching crown detection and single-sided rejection')
