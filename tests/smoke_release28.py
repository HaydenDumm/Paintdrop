"""Register a packaged Paintdrop in an isolated factory Blender and run the bridge."""
import base64
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import tomllib
from zipfile import ZipFile
import bpy

assert bpy.app.background
archive=Path(sys.argv[sys.argv.index('--')+1]).resolve()
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
    env=Path(folder)
    os.environ['PAINTDROP_HOME']=str(env/'home')
    root=env/'paintdrop'
    if archive.is_file():
        with ZipFile(archive) as z:
            z.extractall(root)
    else:
        root=archive
    assert tomllib.loads((root/'blender_manifest.toml').read_text(encoding='utf8'))['version']=='0.2.8'
    spec=importlib.util.spec_from_file_location('paintdrop',root/'__init__.py')
    package=importlib.util.module_from_spec(spec)
    sys.modules['paintdrop']=package
    spec.loader.exec_module(package)
    package.register()
    try:
        obj=bpy.context.object
        assert bpy.ops.paintdrop.review28.poll()
        schema=package.live.schema['input_schema']['properties']['action']['enum']
        assert 'sculpt_preview' in schema
        cmd=lambda **kwargs:package.bridge._run('paintdrop',kwargs)
        first=cmd(action='sculpt_review',object=obj.name,design={'size':96})
        output=json.loads(first['note'])
        assert base64.b64decode(first['data']).startswith(b'\x89PNG')
        assert output['state']=='awaiting_review'
        clean=json.loads(cmd(action='sculpt_review',job=output['job'],design={'verdict':'Unchanged test cube'}))
        assert clean['state']=='reviewed_unchanged'
        print('PASS package registration, panel, MCP command list, proof and no-edit review',root)
    finally:
        package.unregister()
    assert not hasattr(bpy.types,'PAINTDROP_PT_review28')
    print('PASS package unload')
