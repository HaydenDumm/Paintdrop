"""Regression coverage for release 0.1.5. Run in the disposable test profile."""
from importlib import import_module
from pathlib import Path
import time
import bpy
import numpy as np


def test_refinement(pkg):
    live=import_module(pkg+'.live')
    cf=import_module(pkg+'.clothing')
    forms=import_module(pkg+'.forms')
    def call(action,o,**kwargs):
        return live.dispatch(dict(action=action,object=o.name,**kwargs))
    def current(o):
        bpy.context.view_layer.update()
        return forms.field(o.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices)
    def panel(radius,z=0.):
        bpy.ops.mesh.primitive_cylinder_add(vertices=48,radius=radius,depth=.10,end_fill_type='NOTHING',location=(0,0,z))
        return bpy.context.object
    def bind(body,parts,**kw):
        return call('clothing',body,parts=[p.name for p in parts],design=dict(mode='layers',**kw))
    def expect_bad(fn):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError("Expected rejected input")
    def release(p,keep=False):
        return call('clothing',p,design=dict(mode='keep' if keep else 'release'))
    def task(action,obj,**kw):
        result=call(action,obj,**kw)
        for _ in range(700):
            if result['state']!='running':
                assert result['state']=='ready',result
                return result
            time.sleep(.05)
            result=live.status(result['job'])
        raise TimeoutError
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48,ring_count=24,radius=.105)
    body=bpy.context.object
    body.name='Fit test subject'
    belt,shirt,shirt2=panel(.126),panel(.113),panel(.114)
    belt.name='waist belt'
    shirt.name='denim pants'
    shirt2.name='shirt'
    bpy.ops.mesh.primitive_cube_add(size=.014,location=(0,.13,.0))
    buckle=bpy.context.object
    buckle.name='waist buckle'
    selection=[buckle,belt,shirt,shirt2]
    expect_bad(lambda:bind(body,selection,supports={shirt.name:belt.name}))
    assert not any(p.modifiers for p in selection)
    expect_bad(lambda:bind(body,selection,rigid='invalid'))
    assert body.data.users==1 and all(not p.modifiers for p in selection)
    rows=bind(body,selection)['layers']
    assert {r['part']:r['support'] for r in rows}=={
        shirt.name:body.name,shirt2.name:body.name,belt.name:shirt.name,buckle.name:belt.name}
    assert set(call('inspect',body)['dependents'])=={p.name for p in selection}
    base=current(buckle)
    key=body.shape_key_add(name='Basis')
    key=body.shape_key_add(name='Fit')
    for v in key.data:
        v.co.y+=.004
    key.value=1
    body.data.update()
    after=current(buckle)
    assert np.allclose(after-base,[0,.004,0],atol=.0001),after-base
    expect_bad(lambda:release(belt))
    release(shirt2)
    assert cf.modifier(shirt).target and cf.modifier(shirt).is_bound
    release(buckle,True)
    assert np.allclose(current(buckle),after,atol=.0001)
    release(belt)
    release(shirt)
    assert body.data.users==1 and not cf.modifier(shirt)
    key.value=0.
    print('PASS ordered support, rigid motion, shared-guide release, failed batch rollback')
    bind(body,[shirt,belt,buckle],thickness_mm=1.2)
    assert cf.modifier(belt).is_bound and cf.modifier(shirt).is_bound
    assert len([m for m in shirt.modifiers if m.type=='SOLIDIFY'])==1
    expect_bad(lambda:release(shirt))
    for p in [buckle,belt,shirt]:
        release(p)
        p.modifiers.clear()
    assert body.data.users==1
    print('PASS nested fabric shells and outer-first release')
    # Fixed clothes can be the reference. New keys stay separate from the neutral mesh.
    initial=forms.field(body.data.vertices)
    spec=dict(mode='reverse',guide=shirt.name,gap_mm=2.,limit_mm=20)
    trial=call('contour',body,design=spec)
    assert trial['state']=='preview' and trial['vertices']>0
    applied=call('contour',body,design=spec,confirmed=True)
    assert applied['state']=='shaped' and applied['after']==0
    assert np.array_equal(initial,forms.field(body.data.vertices))
    assert np.max(current(body)[:,0])>.108
    print('PASS reverse fit to fixed garment, immutable basis and preview')
    label='upper-'+str(time.time_ns())
    region=dict(region=label,center=[0,0,.100],radius=.082)
    review=call('review',body,region=label)
    call('contour',body,design=dict(mode='fold',depth_mm=.6),confirmed=True,**region)
    assert call('review',body,since=review['since'])['moved']>0
    assert not call('review',body,region=label,design=dict(mode='recall'))['record']
    call('review',body,since=review['since'],region=label,confirmed=True)
    assert call('review',body,region=label,design=dict(mode='recall'))['brush']
    assert call('contour',body,design=dict(mode='replay'),**region)['max_mm']>0
    assert call('groom',shirt,design=dict(width_mm=200))['vertices']>0
    print('PASS local shape keys, hair taper and opt-in stroke learning')
    # Dedicated material copies, paired rollback and source immutability.
    eye=bpy.data.materials.new("Original iris")
    eye.use_nodes=True
    tex=eye.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image=bpy.data.images.new("Iris swatch",16,16)
    shirt.data.materials.append(eye)
    shirt2.data.materials.append(eye)
    pair=dict(parts=[shirt2.name],design=dict(mode='iris',iris=1.12,pupil=1.06))
    assert call('look',shirt,**pair)['state']=='confirmation'
    bad=dict(pair['design'],per_eye={shirt2.name:dict(iris=4)})
    expect_bad(lambda:call('look',shirt,parts=pair['parts'],design=bad,confirmed=True))
    assert shirt.active_material==shirt2.active_material==eye
    call('look',shirt,**pair,confirmed=True)
    assert shirt.active_material!=eye and shirt2.active_material!=eye
    assert not tex.inputs['Vector'].is_linked
    shirt.data.materials[0]=eye
    shirt2.data.materials[0]=eye
    call('look',shirt,design=dict(mode='strands'),confirmed=True)
    assert any(n.type=='BUMP' for n in shirt.active_material.node_tree.nodes)
    call('look',shirt2,design=dict(mode='cheeks'),center=[0,.114,.05],radius=.07,confirmed=True)
    assert shirt2.data.color_attributes.get('PD | Cheeks')
    print('PASS paired iris material rollback, preserved UV source, hair relief and cheek tint')
    mask=body.vertex_groups.new(name='protect')
    mask.add(list(range(len(body.data.vertices))),1,'REPLACE')
    expect_bad(lambda:call('contour',body,design=dict(mode='round',protect=mask.name),**region))
    assert not body.data.shape_keys.key_blocks.get('PD | round')
    print('PASS protected vertices skip refinement')
    pins=shirt.vertex_groups.new(name="Pin")
    pins.add([0,1],1,'REPLACE')
    call('clothing',shirt,design=dict(mode='trim',thickness_mm=2.))
    assert [m.type for m in shirt.modifiers]==['SOLIDIFY','BEVEL']
    call('clothing',shirt,design=dict(mode='drape',group='Pin'))
    assert shirt.modifiers[0].type=='CLOTH'
    expect_bad(lambda:call('clothing',shirt,design=dict(mode='drape',group='Pin')))
    shirt.modifiers.clear()
    bind(body,[belt])
    call('clothing',belt,design=dict(mode='guard',gap_mm=.5))
    assert belt.modifiers[-1].wrap_mode=='OUTSIDE'
    belt.modifiers.remove(belt.modifiers[-1])
    release(belt)
    print('PASS pin groups, modifier order, optional outside guard and duplicate prevention')
    bpy.ops.object.armature_add()
    rig=bpy.context.object
    for o in (body,belt):
        o.modifiers.new('rig','ARMATURE').object=rig
        g=o.vertex_groups.new(name=rig.data.bones[0].name)
        g.add(list(range(len(o.data.vertices))),1.,'REPLACE')
    bind(body,[belt])
    params=dict(parts=[belt.name],design=dict(poses=['run'],checks=[[body.name,belt.name]]))
    check=task('pose_check',body,**params)
    assert check['skipped']['run'] and Path(check['report']).exists()
    assert check['pair_names']==[[body.name,belt.name]]
    call('clothing',belt,design=dict(mode='guard',gap_mm=.5))
    result=task('rig_copy',body,**params)
    assert result['guards']==[belt.name] and result['pairs']==1
    assert belt.modifiers[-1].type=='SHRINKWRAP'
    belt.modifiers.remove(belt.modifiers[-1])
    assert result['triangles']>0 and Path(result['copy']).exists()
    with bpy.data.libraries.load(result['copy']) as (src,dst):
        assert all(n in src.objects for n in [rig.name,belt.name,body.name])
        assert not any(n.startswith('Paintdrop rest') for n in src.objects)
    assert cf.modifier(belt).is_bound and len(body.data.shape_keys.key_blocks)>2
    release(belt)
    print('PASS background rig check, partial skeleton disclosure and isolated rig export')
    for o in [*selection,body,rig]:
        bpy.data.objects.remove(o,do_unlink=True)
