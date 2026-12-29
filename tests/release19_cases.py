"""Exercise the installed 0.1.9 package in the disposable Blender profile."""
import bpy
import json
from importlib import import_module
from mathutils import Vector
import numpy as np


def test_release19(pkg):
    forms,marks,quick,flow,studio=[import_module(pkg+'.'+m) for m in ('forms','markup','quick','flow19','studio')]
    scene=bpy.context.scene
    live=import_module(pkg+'.live')
    atlas=import_module(pkg+'.sculpt.engine.atlas19')
    chip=np.zeros((24,24,4),'f')
    chip[0,0]=[.3,.1,.7,1.]
    assert atlas.expand(chip)==1 and chip[1,0,0]>.25 and chip[-1,0,0]==0
    tri=np.array([[[0,0],[0,6],[6,0]],[[0,6],[6,6],[6,0]]],float)
    cells=set()
    for i,x,y,b in atlas.batches(tri,7):
        assert np.allclose(b.sum(1),1)
        cells.update(zip(x,y))
    assert len(cells)==49
    print('PASS packed atlas UV coverage and gutter isolation')
    scene.pd_marks.clear()
    def sphere(r):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48,ring_count=24,radius=r,location=(0,0,0))
        return bpy.context.object
    face=sphere(.1)
    hair=sphere(.116)
    task=dict(task='hair_depth',head_mesh=face.name)
    v=forms.coords(hair)
    preview=quick.run(hair,dict(design=task))
    assert preview['new_head_intersections']==0 and np.array_equal(v,forms.coords(hair))
    applied=quick.run(hair,dict(design=task,since=preview['since'],confirmed=True))
    before,after=applied['median_p90_mm']
    assert after[0]<before[0] and after[0]>2
    assert np.array_equal(v,forms.field(hair.data.vertices))
    print('PASS the reversible groom compresses depth against a scalp without new contact')
    v=forms.coords(face)
    f=forms.faces(face)
    tree=forms.tree(v,f)
    def anchor(x):
        p,_,_,_=tree.find_nearest((x,-.1,0))
        return marks.anchor(face.data,face.closest_point_on_mesh(p)[3],p)
    a=anchor(.04)
    m=marks.store(scene,face,'SURFACE',[a,anchor(.06)],(0,1,0),'seam',marks.counts(face.data))
    group=face.vertex_groups.new(name='Guard')
    group.add(np.flatnonzero(v[:,0]<0.).tolist(),1.,'REPLACE')
    params=dict(task='sketch',id=m.uid,radius_mm=28,depth_mm=2,mode='fold',symmetry=True,protect='Guard')
    pre=quick.run(face,dict(design=params))
    assert pre['vertices']>0 and not face.data.shape_keys
    m.record=m.record+' '
    assert quick.run(face,dict(design=params,since=pre['since'],confirmed=True))['state']=='changed'
    assert not face.data.shape_keys
    result=quick.run(face,dict(design=params,confirmed=True))
    assert result['peak_mm']>0 and np.array_equal(v[v[:,0]<0],forms.coords(face)[v[:,0]<0])
    face.data.shape_keys.key_blocks[result['layer']].value=0
    bpy.context.view_layer.update()
    assert np.allclose(forms.coords(face),v)
    start=face.closest_point_on_mesh(Vector((.1,0,0)))
    a=marks.anchor(face.data,start[3],start[1])
    outline=marks.store(scene,face,'CONTOUR',[a,a[:3]+[[.009,0,.015]],a[:3]+[[.015,0,.03]]],
                        (0,1,0),'outline',marks.counts(face.data))
    info=quick.run(face,dict(design=dict(task='sketch',id=outline.uid,limit_mm=8),confirmed=True))
    assert 0<info['peak_mm']<8.1 and forms.coords(face)[:,0].max()>.1001
    print('PASS masked folds, stale drawing refusal, raised silhouette and editable key strength')
    shell=sphere(.1)
    shell.modifiers.new('Thickness','SOLIDIFY').thickness=.002
    bpy.context.view_layer.update()
    draw=import_module(pkg+'.draw19')
    before=draw.panel(shell)
    evaluated=draw.evaluated(shell)
    hit,point,_,i=evaluated.closest_point_on_mesh(Vector((.04,-.11,0.)))
    assert hit
    anchor=marks.anchor(evaluated.data,i,point)
    note=marks.store(scene,shell,'SURFACE',[anchor],(0,1,0),'stitch',marks.counts(evaluated.data))
    params=dict(task='sketch',mode='seam',radius_mm=36,depth_mm=2,id=note.uid,strength=.6)
    shape=quick.run(shell,dict(design=params,confirmed=True))
    assert shape['type']=='garment' and 0<shape['peak_mm']<1.3
    mod=shell.modifiers[-2]
    assert shell.modifiers[-1].type=='SOLIDIFY' and mod.type=='NODES'
    socket=mod.node_group['pd_amount']
    if getattr(mod,'properties',None) and hasattr(mod.properties,'inputs'):
        getattr(mod.properties.inputs,socket).value=0.
    else:mod[socket]=0.
    shell.update_tag()
    assert np.allclose(before,draw.panel(shell),atol=1.e-6)
    print('PASS a drawing stays upstream of both sides of a solidified garment and zero restores it')
    board=bpy.data.objects.new('Proof palette',None)
    scene.collection.objects.link(board)
    board['paintdrop_colours']=json.dumps([dict(name='Top',shadow='#341136',hex='#83398F',light='#fbd5ff')])
    assert board.name in live.dispatch(dict(action='palette'))['palette']
    params=dict(task='persona',identity=[hair.name],name='Test variant',pattern='selection',remember=True,
                board=board.name,swatch=1,faces=[p.index for p in face.data.polygons if abs(p.center.z)<.063])
    backup=forms.coords(face)
    assert quick.run(face,dict(design=params))['state']=='preview'
    assert not bpy.data.scenes.get(params['name'])
    data=quick.run(face,dict(design=params,confirmed=True))
    other=bpy.data.scenes[data['scene']]
    assert other.objects[hair.name]==hair and other.objects[face.name]==face
    assert data['garment'] not in scene.objects and data['garment'] in other.objects
    assert np.array_equal(forms.coords(face),backup)
    assert json.loads(other.objects[data['garment']]['pd_palette'])['hex']=='#83398F'
    assert 'pd_persona_defaults' in face
    print('PASS independent persona clothes, artist palette, exact shared identity and opt-in defaults')
    mask=face.vertex_groups.new(name='PD region | lips')
    mask.add(np.flatnonzero(v[:,2]>.02).tolist(),1.,'REPLACE')
    parts=[face]
    cfg=studio.prepare(dict(design=dict(production=dict(quads=550,resolution=128,target=3000))),None)
    result=flow.run(parts,None,cfg['design'])
    assert result['total']<=3000 and result['region_edges']['lips']>0
    assert result['keys']==2 and parts[0].data.uv_layers.active
    assert result['atlas']['seams'] and result['atlas']['coverage']>1000
    textures=[n.image for n in parts[0].active_material.node_tree.nodes if n.type=='TEX_IMAGE']
    assert len(textures)==2 and all(im.packed_file for im in textures)
    assert np.array_equal(forms.coords(face),backup)
    print('PASS production ring cuts, packed tangent normals and pigment, transfer keys and budget')
    mesh=bpy.data.meshes.new('Crossed')
    mesh.from_pydata([(-1,-1,0),(1,-1,0),(0,1,0),(0,0,-1),(0,0,1),(.4,.4,0)],[],[(0,1,2),(3,4,5)])
    bad=bpy.data.objects.new('Crossed',mesh)
    scene.collection.objects.link(bad)
    saved=flow.protect(face,bad,tree,f,3000,0,dict(production={}))
    assert saved['retained'] and saved['rejected_contacts']==1 and saved['source_contacts']==0
    assert saved['object']==face.name and np.array_equal(forms.coords(face),backup)
    print('PASS reject a cage with more intersecting triangles and keep its original source')
