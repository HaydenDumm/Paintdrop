"""Build an independent game study from the last completed upright reconstruction."""
import json
from pathlib import Path
import sys
import tempfile
import types

import bpy


def run(work):
    if not bpy.app.background:
        raise ValueError('Use a dedicated Blender worker')
    engine=Path(__file__).resolve().parent
    package=engine.parents[1] if engine.name=='engine' else engine.parents[3]/'paintdrop'
    if not (package/'rig20.py').is_file():
        raise ValueError('Install the complete Paintdrop extension for automatic rigging')
    module=types.ModuleType('pd_game')
    module.__path__=[str(package)]
    sys.modules[module.__name__]=module
    from pd_game import rig_review
    source=work/'reconstruction.blend'
    check=work/'recognition.json'
    if not source.is_file() or not check.is_file():
        raise ValueError('Run Reconstruct first')
    if json.loads(check.read_text(encoding='utf8'))['mode']!='humanoid':
        raise ValueError('Use custom rig joints for a non-humanoid reconstruction')
    # Only read local mesh data. Source scenes, drivers and text are unnecessary.
    with bpy.data.libraries.load(str(source),link=False) as (src,dst):
        if 'Reconstruction' not in src.objects:raise ValueError('Missing reconstructed mesh')
        dst.objects=['Reconstruction']
    body=dst.objects[0]
    if not body or body.type!='MESH':raise ValueError('Missing reconstruction surface')
    bpy.context.scene.collection.objects.link(body)
    bpy.context.view_layer.update()
    config=dict(action='rig_copy',object=body.name,parts=[],design=dict(
        forward='-Y',skeleton='auto',ik=True,stress=True,export=True,target=120000))
    # Reserve a unique output for each run. Never replace an artist's revised rig.
    path=Path(tempfile.mkdtemp(dir=work,prefix='game-'))
    rig_review.snapshot(body,dict(options=config,path=path))
    report=rig_review.process(path,config)
    print(f"Rig study {report['triangles']:,} triangles. Inspect nine poses in validation.json.")
    print('Game copy',path,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[sys.argv.index('--')+2]).resolve())
