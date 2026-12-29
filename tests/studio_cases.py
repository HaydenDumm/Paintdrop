"""Integration tests for the packaged extension. Run only with tests/run_tests.py."""
import json
import time
import tempfile
from importlib import import_module
from pathlib import Path
import numpy as np
import bpy


def test_studio(pkg):
    def module(name):return import_module(pkg+'.'+name)
    live=module('live')
    vision=module('vision')
    studio=module('studio')
    forms=module('forms')
    tailoring=module('tailor')
    hair=module('locks')
    playback=module('playback')

    def reject(fn):
        try:fn()
        except (ValueError,RuntimeError):return
        raise AssertionError('Invalid operation succeeded')

    def ready(config):
        token=live.dispatch(config)['job']
        for _ in range(450):
            info=live.status(token)
            if info['state']!='running':
                assert info['state']=='ready',info
                return token,info
            time.sleep(.1)
        raise AssertionError('Worker timed out')

    bpy.ops.mesh.primitive_uv_sphere_add(radius=.06,segments=44,ring_count=28)
    cage=bpy.context.object
    root=max((f for f in cage.data.polygons if len(f.vertices)==4),key=lambda f:f.center.x)
    additions=hair.grow(cage,dict(faces=[root.index],length_mm=55,lift_mm=13,branches=1,auto_lift=True),True)
    assert additions['branches']==1 and additions['added']>24 and not additions['crossings']
    import bmesh
    bm=bmesh.new()
    bm.from_mesh(cage.data)
    assert all(e.is_manifold for e in bm.edges)
    bm.free()
    print('PASS tapered branch grows directly out of a manifold parent shaft')
    active=live.dispatch(dict(action='quick',object=cage.name,region='optimize hair'))
    assert active['next']['action']=='studio'
    original=forms.coords(cage)
    token,state=ready(active['next'])
    report=json.loads(Path(state['report']).read_text())
    assert min(report['hair']['iou'])>=.984 and state['hair'][1]<state['hair'][0]
    assert np.array_equal(original,forms.coords(cage))
    reject(lambda:live.dispatch(dict(action='apply',job=token)))
    print('PASS detached hair reduction respects all three silhouette guards')
    bpy.ops.mesh.primitive_uv_sphere_add(radius=.2,segments=30,ring_count=30)
    body=bpy.context.object
    ids=[p.index for p in body.data.polygons if abs(p.center.z)<.14]
    masses=[]
    for kind in ('cotton','silk','leather','denim'):
        spec=dict(faces=ids,fabric=kind,folded=True)
        garment=tailoring.tailor(body,spec,True)
        shirt=bpy.data.objects[garment['object']]
        assert shirt.modifiers[-1].vertex_group=='PD fold'
        assert max(forms.weights(shirt,'PD fold'))>.5
        masses.append(round(shirt.modifiers['PD | Drape'].settings.mass,3))
        assert shirt['pd_fabric']==kind and garment['seams']>0
    assert len(set(masses))==4
    reject(lambda:tailoring.tailor(body,dict(faces=ids,fabric='invalid'),True))
    print('PASS four distinct cloth presets with raised hems and physical drape')
    rig=next((o for o in bpy.context.scene.objects if o.type=='ARMATURE' and len(o.data.bones)),None)
    if not rig:
        bpy.ops.object.armature_add()
        rig=bpy.context.object
    bone=rig.data.bones[0].name
    eye=[1.,0.,0.,0.]
    frame=dict(rotation={bone:eye})
    assert len(playback.decode(rig,dict(space='godot',frames=[frame]*3)))==3
    reject(lambda:playback.decode(rig,dict(frames=[frame]*241)))
    reject(lambda:playback.decode(rig,dict(frames=[dict(rotation={bone:[0,0,0,0]})])))
    matrices=[b.matrix_basis.copy() for b in rig.pose.bones]
    with playback.preview(rig) as pose:pose({})
    assert all(np.allclose(m,b.matrix_basis,atol=1.e-6) for m,b in zip(matrices,rig.pose.bones))
    print('PASS motion validation, Godot space and pose restoration')

    bpy.ops.mesh.primitive_uv_sphere_add(radius=.12,segments=42,ring_count=28)
    o=bpy.context.object
    mat=tailoring.material('paintdrop test red',(.12,.025,.012))
    o.data.materials.append(mat)
    before=forms.coords(o)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        y,x=np.mgrid[-80:80,-80:80]
        a=np.full((160,160,3),.095,'f')
        a[(x/62)**2+(y/58)**2<1]=(.6,.28,.21)
        vision.image(root/'test.png',a)
        vision.image(root/'turn.png',np.concatenate([a]*3,axis=1))
        auto=vision.panels(dict(layout='turn_left',reference=str(root/'turn.png')))
        assert [view['view'] for view in auto]==['front','right','back']
        assert abs(auto[1]['crop'][0]-1/3)<.02 and abs(auto[1]['crop'][2]-2/3)<.02
        print('PASS automatic three-view reference separation')
        views=[dict(view=name,reference='test.png',frame=[-.165,-.165,.165,.165]) for name in ('front','right')]
        spec=dict(profile='test017',views=views,auto=[o.name],limit_mm=4.,resolution=160)
        file=root/'plan.json'
        file.write_text(json.dumps(spec))
        cfg=dict(action='studio',object=o.name,design=dict(recipe=str(file)))
        token,state=ready(cfg)
        r=json.loads(Path(state['report']).read_text())['sheet']
        assert all(row[2]>=row[1] for row in r['iou']) and r['accepted']
        assert r['materials'][o.name][0]['color']=='constant'
        assert r['peak_mm'][o.name]<=4.001
        assert r['color_mae'][o.name][1]<r['color_mae'][o.name][0]
        assert not o.data.shape_keys and np.array_equal(before,forms.coords(o)) and o.data.materials[0]==mat
        assert live.dispatch(dict(action='proof',job=token,design={'focus':0}))['type']=='image'
        assert Path(state['proof']).is_file() and state['focus']==2
        print('PASS two-view fitting, reversible copy, color improvement and proof crops')
        reject(lambda:live.dispatch(dict(action='feedback',job=token)))
        message=dict(action='feedback',job=token,confirmed=True)
        accepted=live.dispatch(message)
        assert accepted['count']==1 and 'color_limit' in accepted['limits']
        reject(lambda:live.dispatch(message))
        updated=studio.prepare(cfg,live.memory)
        assert updated['design']['color_limit']==accepted['limits']['color_limit']
        assert updated['design']['limit_mm']==4.
        assert 'FINISHED' in bpy.ops.paintdrop.archive(directory=str(root),job=token)
        assert len(list(root.glob('*/*.proof/*.png')))==3
        print('PASS explicit profile reuse, user limits and non-overwriting proof archive')
        watch=module('studio_watch')
        watch.start(updated,token)
        try:
            o.data.vertices[0].co.x+=.001
            o.data.update()
            bpy.context.view_layer.update()
            assert watch.info()['pending']
            watch.tick()
            assert watch.info()['reviews']==1
            watch._watch.update(last=time.monotonic()-10,dirty=time.monotonic()-3)
            watch.tick()
            if watch.info()['full']:
                # Earlier suites can fill all four slots. Monitoring may not
                # evict a user job, even if its result was already archived.
                assert len(live._jobs)==4 and watch.info()['reviews']==1
                live.forget(next(k for k in live._jobs if k!=token))
                watch.tick()
            assert watch.info()['reviews']==2,watch.info()
            newest=watch.info()['job']
            assert newest!=token
            assert not watch.info()['pending']
            assert not live.dispatch(dict(action='studio_watch',design={'mode':'stop'}))['watching']
            live.forget(newest)
        finally:watch.stop()
        print('PASS automatic review coalesces edits and detaches on stop')
        live.forget(token)

    # A small cylindrical limb with an existing keyed surface crossing an elbow.
    points=dict(hips=[0,0,.87],spine=[0,0,1.1],chest=[0,0,1.21],neck=[0,0,1.5],
                head=[0,0,1.58],crown=[0,0,1.88],uarmL=[.3,0,1.37],farmL=[.3,0,1.09],
                handL=[.3,0,.9],palmL=[.3,0,.83],thighL=[.14,0,.86],
                shinL=[.15,0,.51],footL=[.14,0,.15],toeL=[.14,-.1,.10])
    def tube(name,r):
        verts=[(.3+r*np.cos(t),r*np.sin(t),h) for h in np.linspace(.91,1.325,33)
               for t in np.arange(16)*np.pi/8]
        faces=[(i,i+1 if i%16<15 else i-15,i+17 if i%16<15 else i+1,i+16) for i in range(16*32)]
        m=bpy.data.meshes.new(name)
        m.from_pydata(verts,[],faces)
        m.update()
        p=bpy.data.objects.new(name,m)
        bpy.context.scene.collection.objects.link(p)
        return p
    limb=tube('elbow',.035)
    sleeve=tube('sleeve',.039)
    control=module('skeleton').build([limb,sleeve],dict(joints=points))
    limb.shape_key_add(name='Basis')
    mk=limb.shape_key_add(name='sculpt')
    mk.data[0].co.x+=.002
    initial=forms.coords(limb).copy()
    record=dict(space='local',frames=[dict(rotation={'farmL':[float(np.cos(q)),float(np.sin(q)),0.,0.]})
                                     for q in (.15,.25,.40,.56)])
    cfg=dict(action='studio',object=limb.name,parts=[sleeve.name],design=dict(
        loops=True,joints=['farmL'],volume=True,checks=[[limb.name,sleeve.name]],correct=True,
        samples=2,motion=record,wrinkles={sleeve.name:dict(fabric='denim')}))
    token,state=ready(cfg)
    report=json.loads(Path(state['report']).read_text())
    assert state['frames']==4 and np.array_equal(forms.coords(limb),initial)
    assert len(report['loops']['rings']['farmL'])==2
    assert report['loops']['vertices'][1]>len(initial)
    totals=report['motion']['groups']
    assert all(a<=b for a,b in zip(totals['after'],totals['before']))
    print('PASS isolated elbow rings, preserved sculpt, compression and motion regression checks')
    count=len(sleeve.data.vertices)
    trim=module('fabric').finish_cut(sleeve,limb,dict(pattern='tee'))
    assert trim==32 and len(sleeve.data.vertices)==count+32
    group_ids={g.index for g in sleeve.vertex_groups if g.name in control.data.bones}
    assert all(sum(w.weight for w in v.groups if w.group in group_ids)>.9 for v in sleeve.data.vertices[count:])
    print('PASS aligned continuous cuff strips inherit skin weights')
    live.forget(token)
