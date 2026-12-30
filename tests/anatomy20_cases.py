"""Exercise the two Character Studio quick tools on isolated local data."""
from importlib import import_module

import bmesh
import bpy
import numpy as np


def test_anatomy20(pkg):
    quick, forms, flow, anatomy = [import_module(pkg+'.'+m)
                                  for m in ('quick','forms','flow19','anatomy20')]
    # A clean scene avoids name, cursor, world scale and collection dependencies.
    window = bpy.context.window
    original = window.scene
    scene = bpy.data.scenes.new('PD anatomy tests')
    window.scene = scene
    try:
        bpy.ops.mesh.primitive_uv_sphere_add(segments=36,ring_count=22,radius=.1)
        source = bpy.context.object
        ids = {o.name for o in scene.objects}
        def edit(obj, spec):
            trial = quick.run(obj,dict(design=spec))
            assert trial['state']=='preview'
            final = quick.run(obj,dict(design=spec,since=trial['since'],confirmed=True))
            assert final['state']=='applied'
            return final

        for kind,source_side in [('hand','R'),('foot','L')]:
            spec = dict(task='extremity',kind=kind,side=source_side,origin=[0,0,0])
            trial = quick.run(source,dict(design=spec))
            assert ids == {o.name for o in scene.objects}
            result = edit(source,spec)
            part = scene.objects[result['parts'][0]['object']]
            ids.add(part.name)
            assert len(part.data.materials)==2 and part.modifiers[-1].type=='SUBSURF'
            assert all(len(p.vertices)==4 for p in part.data.polygons)
            assert len(part.data.vertices)-len(part.data.edges)+len(part.data.polygons)==2
            assert result['parts'][0]['digits']==5
            assert any(p.material_index==1 for p in part.data.polygons)
            uv = forms.field(part.data.uv_layers.active.data,'uv',2)
            assert np.all((uv>=0)&(uv<=1))
            for mesh in (part,part.evaluated_get(bpy.context.evaluated_depsgraph_get())):
                bm=bmesh.new()
                try:
                    bm.from_mesh(mesh.data)
                    assert all(e.is_manifold for e in bm.edges) and bm.calc_volume(signed=True)>0.
                finally:
                    bm.free()
                f=forms.faces(mesh)
                assert flow.crossings(forms.tree(forms.coords(mesh),f),f)==0
            print('PASS '+kind+' has five digits, continuous manifold quads, UVs and clean subdivision')
            region = 'thumb' if kind=='hand' else 'toes'
            v = forms.coords(part)
            opt = dict(task='proportion',region=region,percent=-8)
            info = edit(part,opt)
            changed = np.linalg.norm(forms.coords(part)-v,axis=1)>1.e-8
            assert changed.sum()>20 and changed.sum()<len(v)*.7
            part.data.shape_keys.key_blocks[info['layer']].value=0.
            assert np.allclose(forms.coords(part),v)
            print('PASS localized '+region+' edit can be cleared without changing base coordinates')

        task = dict(task='proportion',region='jaw',mode='width',percent=5,
                    forward='-Y',centers=[[-.034,-.061,.014],[.034,-.061,.014]])
        v = forms.coords(source)
        protect = source.vertex_groups.new(name='Preserve left')
        protect.add(np.where(v[:,0]>0)[0].tolist(),1.,'REPLACE')
        task['protect'] = protect.name
        preview = quick.run(source,dict(design=task))
        assert np.allclose(v,forms.coords(source))
        protect.add([0],.5,'REPLACE')
        assert quick.run(source,dict(design=task,since=preview['since'],confirmed=True))['state']=='changed'
        result = edit(source,task)
        delta = forms.coords(source)-v
        assert abs(delta).max()>1.e-4 and np.max(abs(delta[v[:,0]>0]))<1.e-7
        print('PASS measured jaw width respects artist masks and stale brush revisions')
        for invalid in (dict(task='proportion',region='foot',percent=50),
                        dict(task='extremity',kind='hand',side='both',origin=[0,0,0]),
                        dict(task='extremity',kind='hand',side='L',origin=[0,0,0],width_mm=2)):
            try:
                quick.run(source,dict(design=invalid,confirmed=True))
            except ValueError:
                continue
            raise AssertionError('Invalid anatomy request passed')
        assert ids == {o.name for o in scene.objects}
        print('PASS ambiguous anchors and implausible anatomy changes leave no new objects')
    finally:
        window.scene = original
        bpy.data.scenes.remove(scene)
