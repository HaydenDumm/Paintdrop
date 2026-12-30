"""Exercise the installed Hair Studio against a translated head in Object Mode."""
from importlib import import_module
import numpy as np
import bpy


def test_hair20(pkg):
    forms,quick,hair = [import_module(pkg+'.'+name) for name in ('forms','quick','hair20')]
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48,ring_count=24,radius=.1,location=(.04,0,1.4))
    head = bpy.context.object
    source = forms.coords(head)
    count = len(bpy.data.objects)
    base = dict(task='hair_studio',color='#493453',locks=24,triangles=9000)
    for mode in hair.MODES:
        design = dict(base,mode=mode,physics=mode=='hybrid')
        check = quick.run(head,dict(design=design))
        assert len(bpy.data.objects)==count
        assert check['state']=='preview' and check['head_contacts']==check['self_contacts']==0
        assert check['color']==base['color']
        result = quick.run(head,dict(design=design,confirmed=True,since=check['since']))
        obj = bpy.data.objects[result['groom']]
        count += 1
        assert obj.parent==head and np.array_equal(forms.coords(head),source)
        assert check['triangles']==result['triangles']==len(obj.data.loop_triangles)<=design['triangles']
        assert result['cards']=={'sculpted':0,'hybrid':48,'realistic':120}[mode]
        bpy.context.view_layer.update()
        assert not forms.guide(head,obj).overlap(forms.tree(source,forms.faces(head)))
        v,f = forms.coords(obj),forms.faces(obj)
        tree = forms.tree(v,f)
        assert not [(a,b) for a,b in tree.overlap(tree) if a<b and set(f[a]).isdisjoint(f[b])]
        assert obj.data.uv_layers.get('Hair flow')
        assert np.isfinite(forms.field(obj.data.uv_layers.active.data,'uv',2)).all()
        assert len(obj.data.materials)==(2 if result['cards'] else 1)
        for material in obj.data.materials:
            nodes = material.node_tree.nodes
            assert nodes.get('Principled BSDF').inputs['Tangent'].is_linked
            assert any(n.type=='TEX_IMAGE' and n.image.packed_file for n in nodes)
        if mode=='hybrid':
            cloth = obj.modifiers.get('PD | Hair tips')
            assert cloth.type=='CLOTH' and cloth.settings.vertex_group_mass==hair.ROOTS
            weights = forms.weights(obj,hair.ROOTS)
            assert weights.min()<.15 and weights.max()==1
        print('PASS',mode,'scalp fit, budget, texture and rest clearance')

    # An intervening edit to the guide must invalidate the token, even when
    # the active mesh itself never changed.
    spec = dict(base,head_mesh=head.name)
    preview = quick.run(obj,dict(design=spec))
    head.location.x += .003
    bpy.context.view_layer.update()
    assert quick.run(obj,dict(design=spec,since=preview['since'],confirmed=True))['state']=='changed'
    assert len(bpy.data.objects)==count
    for options in (dict(locks=42,triangles=1200),dict(mode='typo'),dict(physics='true')):
        try:
            quick.run(head,dict(design=dict(base,**options)))
        except ValueError:
            continue
        raise AssertionError('Invalid groom settings were accepted')
    assert np.array_equal(forms.coords(head),source)
    print('PASS stale head edits and invalid groom settings leave original geometry intact')
