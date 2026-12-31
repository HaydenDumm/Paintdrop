"""First import of every 0.2.6 test. Uses the unpacked package named by PAINTDROP_PACKAGE, else puts one together from the working tree."""
import atexit
import os
from pathlib import Path
import shutil
import sys
import tempfile

import bpy

assert bpy.app.background, 'These tests never run in the Blender of an artist'
ROOT = Path(__file__).resolve().parents[1]
home = tempfile.TemporaryDirectory(prefix='pd26-', ignore_cleanup_errors=True)
atexit.register(home.cleanup)
os.environ.setdefault('PAINTDROP_HOME', home.name)
place = os.environ.get('PAINTDROP_PACKAGE')
if not place:
    place = home.name
    package = Path(place)/'paintdrop'
    shutil.copytree(ROOT/'paintdrop', package, ignore=shutil.ignore_patterns('__pycache__'))
    (package/'sculpt').mkdir()
    for file in [*(ROOT/'sculpt'/'blender_addon').glob('*.py'), ROOT/'sculpt'/'dotsculpt.py']:
        shutil.copy2(file, package/'sculpt')
    for name, inside in (('scripts', 'engine'), ('templates', 'templates')):
        shutil.copytree(ROOT/'sculpt'/'skills'/'game-ready-character'/name, package/'sculpt'/inside, ignore=lambda folder, names: [n for n in names if (Path(folder)/n).is_file() and not n.endswith(('.py', '.json'))])
sys.path.insert(0, str(place))
import paintdrop
from paintdrop import core26, wardrobe21

for cls in (core26.PAINTDROP_OT_portrait_change, wardrobe21.PAINTDROP_OT_wardrobe_change):
    bpy.utils.register_class(cls)


def empty():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    for kind in (bpy.data.meshes, bpy.data.armatures, bpy.data.materials):
        for block in list(kind):
            if not block.users:
                kind.remove(block)


empty()
