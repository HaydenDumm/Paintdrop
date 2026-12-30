"""Build the comparison fixture only from a disposable StudioRig copy in background."""
import sys
import json
from pathlib import Path
import time
import bpy
import numpy as np

pkg,destination=sys.argv[-2:]
sys.path.insert(0,pkg)
from paintdrop import links21,parts21,live,wardrobe21,versions21
assert bpy.app.background and Path(bpy.data.filepath).name=='StudioRig.blend'
folder=Path(destination)
folder.mkdir(parents=True,exist_ok=True)
links21.register()
versions21.register()
bpy.utils.register_class(wardrobe21.PAINTDROP_OT_wardrobe_change)
scene=bpy.context.scene
objects=bpy.data.objects
base=bpy.data.collections.new('Wardrobe | Day')
night=bpy.data.collections.new('Wardrobe | Night')
for c in [base,night]:
    scene.collection.children.link(c)
body=objects['PD | Production Body']
rig=objects['elizabeth_rig']
initial=body.data.vertices[0].co.copy()
parts=[o for o in scene.objects if o.visible_get() and o.type in {'MESH','ARMATURE'}]
assert body in parts and objects['Cloth_gloves'] in parts
for obj in parts:
    base.objects.link(obj)
    for c in list(obj.users_collection):
        if c!=base:
            c.objects.unlink(obj)
    if not obj.name.startswith('Cloth_'):
        night.objects.link(obj)
        continue
    names=[]
    for s in obj.material_slots:
        mat=s.material.copy()
        mat.name='Night | '+obj.name
        if obj.name in ('Cloth_scarf','Cloth_jacket','Cloth_top'):
            mat.diffuse_color=(.09,.23,.46,1)
            shader=next((x for x in mat.node_tree.nodes if x.type=='BSDF_PRINCIPLED'),None) if mat.node_tree else None
            if shader:
                socket=shader.inputs['Base Color']
                if socket.is_linked:
                    old=socket.links[0].from_socket
                    mix=mat.node_tree.nodes.new('ShaderNodeMixRGB')
                    mix.inputs[0].default_value=.55
                    mix.inputs[2].default_value=(.035,.14,.45,1)
                    mat.node_tree.links.new(old,mix.inputs[1])
                    mat.node_tree.links.new(mix.outputs[0],socket)
                else:
                    socket.default_value=mat.diffuse_color
        names.append(mat.name)
    parts21.share(dict(collection=night.name,source=obj.name,name='Night '+obj.name,materials=names))
night.hide_viewport=True
night.hide_render=True
vg=body.vertex_groups.new(name='Inside boots')
ids=[v.index for v in body.data.vertices if (body.matrix_world@v.co).z<.235]
assert ids and len(ids)<len(body.data.vertices)//3
vg.add(ids,1.,'REPLACE')
m=body.modifiers.new('Boot coverage','MASK')
m.vertex_group=vg.name
m.invert_vertex_group=True
for n in ('Cloth_boots','Night Cloth_boots'):
    links21.link(objects[n],body,m,'while worn')
bpy.context.view_layer.update()
links21.tick()
assert m.show_viewport
objects['Cloth_boots'].hide_set(True)
links21.tick()
assert not m.show_viewport
objects['Cloth_boots'].hide_set(False)
links21.tick()
assert m.show_viewport
assert initial==body.data.vertices[0].co
for o in scene.objects:
    if o.type=='EMPTY' and o.empty_display_type=='IMAGE':
        o.hide_set(True)
bpy.context.window_manager.pd21_library=str(folder.parent)
scene['pd21_forward']='+Y'
scene['pd21_action']='{"spine":[8,0,6],"h_uarmR":[20,0,15]}'
path=folder/'Wardrobe.blend'
assert 'FINISHED' in bpy.ops.wm.save_as_mainfile(filepath=str(path),copy=True,compress=True)
print('DEMO SAVED',path,flush=True)
def job(action,d):
    start=time.monotonic()
    r=live.dispatch(dict(action=action,design=d))
    while r['state']=='running':
        time.sleep(.3)
        r=live.dispatch(dict(action='status',job=r['job']))
    print(action,round(time.monotonic()-start,2),str(r)[:600],flush=True)
    (folder/(action+('Night' if d.get('night') else '')+'.json')).write_text(json.dumps(r,indent=2))
    if r['state']=='ready' and action=='review_sheet':
        import shutil
        shutil.copyfile(r['result']['file'],folder/('Night.png' if d.get('night') else 'Review.png'))
cfg=dict(collection=base.name,rig=rig.name,budget=120000,forward='+Y')
job('review_sheet',dict(cfg,size=280,previous={},cameras={},action_pose={'spine':[8,0,6],'h_uarmR':[20,0,15]}))
job('export_persona',cfg)
job('poke',dict(body=body.name,garment='Cloth_boots',max_mm=15))

job('review_sheet',dict(cfg,collection=night.name,size=280,previous={},cameras={},action_pose={'spine':[8,0,6],'h_uarmR':[20,0,15]},night=True))
print('DEMO DONE')
