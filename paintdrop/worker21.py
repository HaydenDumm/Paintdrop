"""Invoked only in disposable background Blender processes."""
import importlib
import json
from pathlib import Path
import sys
import types

import bpy

folder=Path(sys.argv[-1])
request=json.loads((folder/'request.json').read_text(encoding='utf8'))
pkg=types.ModuleType('pdworker')
pkg.__path__=[str(Path(__file__).parent)]
sys.modules[pkg.__name__]=pkg
action=request['action']
design=request['design']
scene=bpy.data.scenes[request['scene']]
bpy.context.window.scene=scene
bpy.context.window.view_layer=scene.view_layers[request['layer']]
if action=='poke' and not design.get('include_masks',False):
    # Measure the underlying fit before Paintdrop's own masks hide the evidence.
    links=importlib.import_module('pdworker.links21')
    links.register()
    body=bpy.data.objects[design['body']]
    for pair in body.pd21_links:
        m=body.modifiers.get(pair.mask)
        if m and m.type=='MASK':
            m.show_viewport=False
    links.unregister()
    bpy.context.view_layer.update()
if action=='export_persona':
    links=importlib.import_module('pdworker.links21')
    links.register()
    collection=bpy.data.collections[design['collection']]
    for obj in collection.all_objects:
        for pair in obj.pd21_links:
            if pair.garment and pair.garment.name not in collection.all_objects:
                pair.policy='never'
        links.sync(obj,export=True)
    links.unregister()
    bpy.context.view_layer.update()
module='export21' if action in ('export_persona','review_sheet') else 'poke21' if action=='poke' else 'kit21'
result=importlib.import_module('pdworker.'+module).run(action,design,folder)
(folder/'result.json').write_text(json.dumps(result,allow_nan=False),encoding='utf8')
