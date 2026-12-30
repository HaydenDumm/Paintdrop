"""Isolated two-leg and trunk benchmark for anatomy generation and polish.

blender -b --factory-startup --disable-autoexec -t 2 --python-exit-code 1 -P tests/bench_anatomy23.py
To compare another checkout, append -- PATH_TO_CHECKOUT. No external assets.
"""
from pathlib import Path
import hashlib
import json
import sys
from time import perf_counter
import bpy
import numpy as np


def specimen():
    bpy.ops.object.armature_add(enter_editmode=True)
    rig = bpy.context.object
    bones = rig.data.edit_bones
    root = bones[0]
    root.name = 'hips'
    root.head, root.tail = (0,0,1), (0,0,1.22)
    for name, a, b in [('neck',1.52,1.63),('head',1.63,1.86),('chest',1.22,1.52)]:
        bone = bones.new(name)
        bone.head, bone.tail = (0,0,a), (0,0,b)
        bone.parent = root
    for side, x in [('L',.138),('R',-.138)]:
        for name, a, b in [('thigh',1.,.55),('shin',.55,.09)]:
            bone = bones.new(name + side)
            bone.head, bone.tail = (x,0,a), (x,0,b)
            bone.parent = root
    bpy.ops.object.mode_set(mode='OBJECT')

    points, faces = [], []
    def tube(center, bottom, top, rows, radius):
        z = np.linspace(bottom,top,rows)[:,None]
        angle = np.linspace(0,2*np.pi,120,endpoint=False)[None,:]
        r = radius(z)
        q = np.stack(np.broadcast_arrays(center+r*np.cos(angle),r*np.sin(angle),z),axis=2)
        i = np.arange(q.shape[0]*q.shape[1]).reshape(q.shape[:2])[:-1]+len(points)
        j = np.roll(i,-1,axis=1)
        faces.extend(np.stack((i,j,j+120,i+120),axis=2).reshape(-1,4).tolist())
        points.extend(q.reshape(-1,3).tolist())
    for x in (.138,-.138):
        tube(x,.05,1.07,224,lambda z:.055+.036*z+.013*np.exp(-((z-.38)/.10)**2))
    tube(0,1.07,1.85,96,lambda z:.07+.073/(1+np.exp(80*(z-1.50))))
    mesh = bpy.data.meshes.new('Benchmark')
    mesh.from_pydata(points,[],faces)
    mesh.update()
    body = bpy.data.objects.new('Body',mesh)
    bpy.context.collection.objects.link(body)
    body.modifiers.new('Skin','ARMATURE').object = rig
    x,y,z = np.array(points).T
    for side, ids in [('L',np.arange(len(x)) < 224*120),('R',(np.arange(len(x))//(224*120))==1)]:
        for name, mask in [('thigh',z>=.55),('shin',z<.55)]:
            group = body.vertex_groups.new(name=name+side)
            group.add(np.flatnonzero(ids & mask).tolist(),1.,'REPLACE')
    for name,lo,hi in [('chest',1.07,1.52),('neck',1.52,1.63),('head',1.63,1.86)]:
        group = body.vertex_groups.new(name=name)
        group.add(np.flatnonzero((z>=lo)&(z<hi)).tolist(),1.,'REPLACE')
    bpy.context.view_layer.update()
    return body, rig


def median_ms(fn, n=5):
    fn()
    times = []
    for _ in range(n):
        start = perf_counter()
        fn()
        times.append(1000*(perf_counter()-start))
    return round(float(np.median(times)),3)


def main():
    assert bpy.app.background
    base = Path(sys.argv[sys.argv.index('--')+1]) if '--' in sys.argv else Path(__file__).parents[1]
    import types
    module = types.ModuleType('paintdrop')
    module.__path__ = [str(base.resolve()/'paintdrop')]
    sys.modules[module.__name__] = module
    from paintdrop import anatomy, anatomy18, anatomy20, forms, bridge, live
    assert Path(anatomy.__file__).resolve().parent == base.resolve()/'paintdrop'
    obj, rig = specimen()
    stats = dict(vertices=len(obj.data.vertices))
    def generate():
        test = obj.copy()
        test.data = obj.data.copy()
        bpy.context.collection.objects.link(test)
        try:
            report = anatomy18.run([test],rig,dict(anatomy=dict(type='human')))
            assert len(report['regions'][test.name])==14, report
        finally:
            mesh = test.data
            bpy.data.objects.remove(test,do_unlink=True)
            bpy.data.meshes.remove(mesh)
    stats['generate_ms'] = median_ms(generate)
    stats['refine_calf_ms'] = median_ms(lambda:anatomy20.proportion(obj,dict(region='calf',percent=5),False))
    stats['all_regions_ms'] = median_ms(lambda:live.regions(obj))
    if (base/'paintdrop/anatomy23.py').exists():
        from paintdrop import anatomy23
        stats['bounds_one_ms'] = median_ms(lambda:anatomy23.bounds(obj,'calf.L'),21)
    v,f = forms.coords(obj),forms.faces(obj)
    offset = np.random.default_rng(547).normal(0,2.e-5,size=v.shape)
    weight = np.ones(len(v))
    def polish():
        return anatomy.refine(v,f,v+offset,weight,{'region':'calf','strength':.48})[0]
    stats['polish_ms'] = median_ms(polish)
    stats['polish_checksum'] = hashlib.sha256(polish().round(9).tobytes()).hexdigest()[:16]
    result = anatomy18.run([obj],rig,dict(anatomy=dict(type='human')))
    stats['groups'] = sorted(result['regions'][obj.name])
    digest = hashlib.sha256()
    for vtx in obj.data.vertices:
        for slot in vtx.groups:
            digest.update(f'{vtx.index} {slot.group} {slot.weight:.6f};'.encode())
    stats['group_checksum'] = digest.hexdigest()[:16]
    print(json.dumps(stats,sort_keys=True))


if __name__=='__main__':
    main()
