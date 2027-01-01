"""Run with blender -b --factory-startup --python-exit-code 1 -P tests/test_topology28.py"""
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).parent))
import boot26
import bpy
from paintdrop import topology28, sculpt28

assert bpy.app.background
design = dict(center=[0,0,0], radius=2)


def sample():
    mesh = bpy.data.meshes.new('Rigged patch')
    v = [(0,0,0),(1,0,0),(1,1,0),(0,1,0)]
    mesh.from_pydata(v+[(x,y,z+.01) for x,y,z in v], [],
                     [(0,1,2),(0,2,3),(4,5,6),(4,6,7)])
    obj = bpy.data.objects.new('Patch source',mesh)
    bpy.context.scene.collection.objects.link(obj)
    uv = mesh.uv_layers.new(name='AlbedoUV')
    for l in mesh.loops:
        uv.uv[l.index].vector = v[l.vertex_index%4][:2]
    mesh.uv_layers.new(name='OtherUV')
    col = mesh.color_attributes.new('Paint','FLOAT_COLOR','CORNER')
    for l in mesh.loops:
        col.data[l.index].color = (*v[l.vertex_index%4],1.)
    g = obj.vertex_groups.new(name='Cheek')
    g.add([2],.625,'REPLACE')
    obj.shape_key_add(name='Basis')
    key = obj.shape_key_add(name='Smile')
    key.data[2].co.z = .1
    key.value = .35
    return obj


def counts():
    return len(bpy.data.objects),len(bpy.data.meshes),len(bpy.data.shape_keys)


def blocked(obj, **options):
    prior = counts()
    try:
        topology28.patch(obj,dict(design,**options),True)
    except ValueError:
        pass
    else:
        raise AssertionError('Unsafe patch was allowed')
    assert counts() == prior


source = sample()
before = counts()
preview = topology28.patch(source, design, False)
assert preview['state'] == 'ready' and counts() == before
result = topology28.patch(source, design, True)
copy = bpy.data.objects[result['copy']]
assert result['pairs'] == 1 and result['transfer'] == dict(uv_layers=2,shape_keys=2,weight_layers=1,colors=1)
assert copy.hide_render and copy.hide_get() and copy.data != source.data
assert len(source.data.polygons)==4 and sorted(len(f.vertices) for f in copy.data.polygons)==[3,3,4]
assert copy.vertex_groups['Cheek'].weight(2)==.625
assert copy.data.shape_keys != source.data.shape_keys
copy.data.shape_keys.key_blocks['Smile'].data[2].co.z += .5
assert source.data.shape_keys.key_blocks['Smile'].data[2].co.z < .11
assert all(len(f.vertices)==3 for f in copy.data.polygons if 4 in f.vertices[:])
print('PASS verified UV, color, shape keys, weights and disconnected surface',result)

blocked(source, protected=[1])
blocked(source, radius=.5)
blocked(source, max_pairs=0)
obj = sample()
obj.data.attributes.new('.sculpt_mask','FLOAT','POINT').data[1].value=.2
blocked(obj)
obj = sample()
obj.data.vertices[3].hide=True
blocked(obj)
obj = sample()
obj.data.uv_layers[1].uv[3].vector=(.1,.2)
blocked(obj)
obj = sample()
obj.data.color_attributes['Paint'].data[3].color=(1.,0.,1.,1.)
blocked(obj)
obj = sample()
next(e for e in obj.data.edges if set(e.vertices)=={0,2}).use_seam=True
blocked(obj)
obj = sample()
obj.data.shape_keys.key_blocks['Smile'].data[2].co=(-1,0,0)
blocked(obj)
print('PASS masks, hidden points, UV islands, seams and collapsed key guard')

# Repeated original corner indices are ambiguous on a strip without
# provenance. Verify every retained corner and the exact batch limit.
mesh = bpy.data.meshes.new('Strip')
v = [(x,y,0.) for x in range(8) for y in range(2)]
f = [(k,k+2,k+3) for k in range(0,14,2)] + [(k,k+3,k+1) for k in range(0,14,2)]
mesh.from_pydata(v,[],f)
uv = mesh.uv_layers.new()
for loop in mesh.loops:
    uv.uv[loop.index].vector = v[loop.vertex_index][:2]
obj = bpy.data.objects.new('Unkeyed',mesh)
bpy.context.scene.collection.objects.link(obj)
result = topology28.patch(obj, dict(center=[3.,.5,0.],radius=5,max_pairs=6),True)
assert result['pairs']==6 and len(mesh.polygons)==14
for loop in bpy.data.objects[result['copy']].data.loops:
    assert tuple(bpy.data.objects[result['copy']].data.uv_layers[0].uv[loop.index].vector) == v[loop.vertex_index][:2]
print('PASS unkeyed batch and UV mapping', result)

review = sculpt28.dispatch(dict(action='sculpt_review',object=obj.name,design={'size':112}))
request = dict(action='sculpt_patch', job=json.loads(review['note'])['job'],
               design=dict(center=[3.,.5,0.],radius=5,max_pairs=1))
before = counts()
try:
    sculpt28.dispatch(dict(request, confirmed=True))
    raise AssertionError('A confirmed patch requires an exact preview')
except ValueError as e:
    assert 'Preview' in str(e)
assert sculpt28.dispatch(request)['state'] == 'ready' and counts()==before
mesh.edges[0].use_seam=True
assert sculpt28.dispatch(dict(request, confirmed=True))['state']=='conflict'
mesh.edges[0].use_seam=False
assert sculpt28.dispatch(dict(request, confirmed=True))['state']=='applied'
assert counts()[0] == before[0] + 1 and len(mesh.polygons)==14
print('PASS review job requires preview before confirming topology copy')
