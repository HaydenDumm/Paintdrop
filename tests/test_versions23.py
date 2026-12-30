"""Run in background Blender with -- <extracted extension parent>."""
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
from zipfile import ZipFile

import bpy

assert bpy.app.background
sys.path[:0] = [sys.argv[-1], str(Path(__file__).resolve().parents[1])]
from paintdrop import versions21, wardrobe21
from version_models import store

versions21.register()
try:
    with tempfile.TemporaryDirectory(prefix='versions23-') as tmp:
        temp = Path(tmp)
        library = temp/'Comparison library'
        wm = bpy.context.window_manager
        assert wm.pd21_model == '0.2.3'
        assert tuple(versions21.MODELS) == ('0.1.6', '0.2.0', '0.2.3')
        for version, filename in versions21.MODELS.items():
            directory = library/version
            directory.mkdir(parents=True)
            if version != '0.2.3':
                (directory/filename).write_bytes(b'old')

        def models():
            return wardrobe21.dispatch(dict(action='model_versions', design=dict(library=str(library))))['models']

        assert models()['0.2.3'] is None
        assert Path(models()['0.1.6']).name == 'rigged.blend'
        assert Path(models()['0.2.0']).name == 'StudioRig.blend'
        source = temp/'checkout'
        (source/'dist').mkdir(parents=True)
        (source/'paintdrop').mkdir()
        manifest = 'version = "0.2.3"'
        (source/'paintdrop'/'blender_manifest.toml').write_text(manifest)
        with ZipFile(source/'dist'/'paintdrop-0.2.3.zip', 'x') as package:
            package.writestr('blender_manifest.toml', manifest)
        study = temp/'Temporary study.blend'
        study.write_bytes(b'first')
        store(source, library, study)
        first = Path(models()['0.2.3'])
        assert first.read_bytes() == b'first'
        study.write_bytes(b'second')
        store(source, library, study)
        latest = Path(models()['0.2.3'])
        assert latest != first and latest.read_bytes() == b'second'
        assert first.read_bytes() == b'first'
        assert all(Path(models()[v]).read_bytes() == b'old' for v in ['0.1.6', '0.2.0'])
        wm.pd21_library = str(library)
        config = temp/'comparison-library.txt'
        with patch.object(versions21, 'library_config', return_value=config), patch.object(versions21.subprocess, 'Popen') as launch:
            for version in versions21.MODELS:
                wm.pd21_model = version
                assert bpy.ops.paintdrop.compare_model() == {'FINISHED'}
                launch.assert_called_with([bpy.app.binary_path, '--disable-autoexec', models()[version]])
            wm.pd21_library = ''
            assert versions21.listing()['models'] == models()
        marker = latest.parent/'comparison.txt'
        marker.write_text('../../Temporary study.blend')
        assert models()['0.2.3'] is None
        fallback = latest.parent/'LiveStudio.blend'
        fallback.write_bytes(b'fallback')
        assert Path(models()['0.2.3']) == fallback
        assert first.read_bytes() == b'first' and latest.read_bytes() == b'second'
finally:
    versions21.unregister()
print('COMPARISON LIBRARY 0.2.3 OK')
