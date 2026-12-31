"""Synthetic file, isolated Blender, no user content."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import boot26
import bpy
import numpy as np
from paintdrop import scene27, core26

m = bpy.data.materials.new("Test")
m.use_nodes = True
m.use_fake_user = False
plane = bpy.data.objects.new('Test', bpy.data.meshes.new('Keep'))
bpy.context.scene.collection.objects.link(plane)
plane.data.materials.append(m)
img = bpy.data.images.new('Image', 10, 10)
img.pixels.foreach_set(np.tile(np.float32([.1,.2,.3,1]),100))
nodes = m.node_tree.nodes
for name in ('First', 'Twin', 'Different', 'Stray'):
    node = nodes.new('ShaderNodeTexImage')
    node.name = name
    node.image = img if name=='First' else img.copy()
    node.image.name = name
    node.image.pixels.foreach_set(np.tile(np.float32([.1,.2,.3,1]),100))
    if name=='Different':
        node.image.colorspace_settings.name='Non-Color'
    elif name=='Stray':
        node.image.pixels[0] = .99
for node in list(nodes):
    if node.type=='TEX_IMAGE':
        node.image.pack()
nodes.active = nodes['First']
bpy.context.scene.collection.children.link(bpy.data.collections.new('Old'))
bpy.data.meshes.new('Unused')
bpy.data.meshes.new('Untouched')
rows = scene27.inventory()
assert len([x for x in rows.values() if x['kind']=='duplicate'])==1
ids = [k for k,v in rows.items() if v['kind']=='duplicate' or v['description']=='Stray' or v['name'] in ('Old','Unused')]
s = core26.Stage()
file = Path(boot26.home.name)/'Recovery.blend'
scene27.scene_tidy(dict(remove=ids, backup=str(file)),s)
assert not file.exists() and nodes.get('Stray')
bpy.data.meshes['Unused'].use_fake_user = True
try:
    s.steps[0][0]()
except ValueError as err:
    assert 'changed' in str(err)
else:
    raise AssertionError('Stale list accepted')
assert not file.exists()
bpy.data.meshes['Unused'].use_fake_user = False
j = core26.finish(s, 'Tidy')
assert core26.dispatch(dict(action='apply', job=j['job'], confirmed=True))['state']=='applied'
assert file.exists() and not bpy.data.filepath
assert nodes['First'].image==nodes['Twin'].image and nodes['Different'].image!=nodes['First'].image
assert not nodes.get('Stray') and not bpy.data.meshes.get('Unused') and bpy.data.meshes.get('Untouched')
assert not bpy.data.collections.get('Old')
with bpy.data.libraries.load(str(file)) as (before, _):
    assert 'Old' in before.collections and 'Twin' in before.images
    assert 'Unused' in before.meshes and 'Untouched' in before.meshes
assert not bpy.data.meshes['Untouched'].use_fake_user
print('PASS stale selection refused, copy verified, only checked items removed, equal pixels with different colour space kept separate')
