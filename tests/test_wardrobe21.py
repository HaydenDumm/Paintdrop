"""Run in Blender background with factory startup, using a built extension folder as argument."""
import sys
import time
import tempfile
from pathlib import Path
import bpy
import numpy as np

sys.path.insert(0,sys.argv[-1])
from paintdrop import live, links21, wardrobe21, tools, versions21, colour21
from paintdrop import parts21
links21.register()
versions21.register()
bpy.utils.register_class(wardrobe21.PAINTDROP_OT_wardrobe_change)
work=Path(tempfile.mkdtemp())
scene=bpy.context.scene
body=bpy.data.objects['Cube']
body.name='Body'
collection=body.users_collection[0]
def clone(name):
    obj=body.copy()
    obj.data=body.data.copy()
    obj.name=name
    collection.objects.link(obj)
    return obj

def call(action,**kw):
    return live.dispatch(dict(action=action,**kw))

def commit(action,d):
    token=call(action,design=d)['since']
    return call(action,design=d,confirmed=True,since=token)

def wait(job):
    for _ in range(650):
        r=call('status',job=job)
        if r['state']!='running':
            return r
        time.sleep(.1)
    raise AssertionError('Worker timeout')

a,b=clone('A'),clone('B')
a.scale*=1.01
b.scale*=1.02
bpy.context.view_layer.update()
group=body.vertex_groups.new(name='Under')
group.add([0,1,2,3],1,'REPLACE')
m=body.modifiers.new('Skin','MASK')
m.vertex_group=group.name
m.invert_vertex_group=True
for ob in (a,b):
    d=dict(body=body.name,mask=m.name,garment=ob.name,policy='while worn')
    assert commit('skin_link',d)['state']=='applied'
assert m.show_viewport
a.hide_set(True)
links21.tick()
assert m.show_viewport
b.hide_viewport=True
links21.tick()
assert not m.show_viewport
a.hide_set(False)
links21.tick()
assert m.show_viewport
for i in range(28):
    o=clone('Test'+str(i))
    links21.link(o,body,m)
start=time.perf_counter()
for _ in range(100):
    links21.tick()
print('30 link ms',10*(time.perf_counter()-start))
for item in body.pd21_links:
    item.policy='export only'
links21.tick()
assert not m.show_viewport
assert call('quick',object='Body',design={'task':'quality'})['object']=='Body'
assert call('quality',object='Body')['object']=='Body'
out=tools._tool_run_python(dict(code='print("FIRST"+"~"*3500+"LAST")',summary='Test'))
assert 'FIRST' in out and 'LAST' in out and Path(out.split('Full output: ')[1].split(' ...')[0]).exists()
mat=bpy.data.materials.new('Fabric')
a.data.materials.clear(); a.data.materials.append(mat)
red=bpy.data.materials.new('Red')
commit('share_item',dict(source='A',name='Other A',collection=collection.name,materials=['Red']))
linked=bpy.data.objects['Other A']
assert linked.data==a.data and linked.active_material==red and a.active_material==mat
f=work/'parts.blend'
bpy.data.libraries.write(str(f),{a})
cfg=dict(names=['A'],collection=collection.name,file=str(f),protected=['Body'])
rev=call('apply_parts',design=cfg)['since']
a.data.vertices[1].co.x+=.02
assert call('apply_parts',design=cfg,since=rev,confirmed=True)['state']=='stale'
for _ in range(2):
    print(commit('apply_parts',cfg))
    assert 'A.001' not in bpy.data.objects and 'Fabric.001' not in bpy.data.materials
assert bpy.data.objects['A'].active_material==mat
images=[]
for n,c in [('source',[.4,.5,.6]),('render',[.3,.5,.7])]:
    image=bpy.data.images.new(n,16,16)
    image.pixels=list(c+[1.])*256
    images.append(image)
d=dict(reference='source',render='render',regions=[dict(name='shirt',reference=[0,0,1,1])])
delta=call('colour_match',design=d)['matches'][0]['delta_rgb']
assert np.max(np.abs(np.array(delta)-[26,0,-26]))<=2,delta
ref=bpy.data.objects.new('Reference',None)
ref.empty_display_type='IMAGE'
ref.data=images[0]
collection.objects.link(ref)
d.update(reference=ref.name,board='Palette | Reference')
assert commit('colour_match',d)['state']=='applied'
assert 'shirt' in bpy.data.objects[d['board']]['paintdrop_colours']
print('PASS numbered palette')
d=dict(garment='A',body='Body')
job=call('poke',design=d)['job']
r=wait(job)
print('POKE',str(r)[:800])
assert r['state']=='ready',r
job=call('poke',design=d)['job']
body.data.vertices[0].co.z+=.005
assert wait(job)['state']=='stale'
print('WARDROBE_TEST OK')
