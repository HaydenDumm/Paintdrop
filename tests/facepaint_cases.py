"""Blender regression check. Run on a factory startup scene with -b --factory-startup -P."""
import importlib
from pathlib import Path
import sys
import types
from tempfile import TemporaryDirectory

import bpy

root = Path(__file__).resolve().parents[1]
package = types.ModuleType('paintdrop_facepaint_test')
package.__path__ = [str(root/'paintdrop')]
sys.modules[package.__name__] = package
fp = importlib.import_module(package.__name__+'.facepaint')
core = importlib.import_module(package.__name__+'.core26')
fp.register()
ctx = bpy.context
obj = ctx.active_object
assert obj.name == 'Cube' and obj.mode == 'OBJECT'
if not obj.active_material:
    mat = bpy.data.materials.new("Face test")
    mat.use_nodes = True
    obj.data.materials.append(mat)
obj.data.use_mirror_x = True
mesh = obj.data
initial = mesh.uv_layers.active.name
mesh.uv_layers.new(name=fp.UV)
mesh.uv_layers.active = mesh.uv_layers[initial]
mat = fp.build(ctx, obj, fp.UV)
assert not fp.stack(mat)
assert fp._slot(obj) == mat
assert len(fp._palette().colors) == 15
area = next(a for a in ctx.screen.areas if a.type == 'VIEW_3D')
region = next(r for r in area.regions if r.type == 'UI')
with ctx.temp_override(area=area, region=region):
    settings = ctx.tool_settings.image_paint
    layer = 0
    for kind, data in fp.TOOLS.items():
        assert bpy.ops.paintdrop.face_paint(action=kind) == {'FINISHED'}
        assert ctx.mode == 'PAINT_TEXTURE' and settings.mode == 'IMAGE'
        if data[2] is not None:
            layer = data[2]
        assert not fp.feeds(mat)
        assert settings.canvas == fp._nodes(mat, layer)[0].image
        assert settings.brush.blend == ('ERASE_ALPHA' if kind in ('erase','fade') else 'MIX')
        assert not mesh.use_mirror_x
        assert mesh.uv_layers.active.name == fp.UV
        assert mesh.uv_layers[initial].active_render
    assert set(fp.stack(mat)) == set(fp.LAYERS)
    assert bpy.ops.paintdrop.face_mirror() == {'FINISHED'} and mesh.use_mirror_x
    for kind in ('ink', 'blush', 'erase'):
        assert bpy.ops.paintdrop.face_paint(action=kind) == {'FINISHED'} and mesh.use_mirror_x
    mesh.use_mirror_x = False       # Blender's own header button
    assert bpy.ops.paintdrop.face_paint(action='ink') == {'FINISHED'} and core.settings(obj)['mirror'] is False
    assert settings.brush.use_pressure_size and settings.brush.use_pressure_strength and settings.brush.use_smooth_stroke
    mesh.use_mirror_x = True
    assert bpy.ops.paintdrop.face_paint(action='done') == {'FINISHED'}
    assert core.settings(obj)['mirror'] is True
    assert obj.mode == 'OBJECT' and mesh.use_mirror_x
    assert mesh.uv_layers.active.name == initial
for i in range(3):
    image = fp._nodes(mat, i)[0].image
    assert image.packed_file and image.pixels[3] == 0
    image.pixels[0:4] = (.2, .4, .6, .75)
    image.update()
with TemporaryDirectory() as folder:
    output = str(Path(folder) / "test.blend")
    bpy.ops.wm.save_as_mainfile(filepath=output, copy=True)
    bpy.ops.wm.open_mainfile(filepath=output, load_ui=False)
    mat = bpy.data.objects["Cube"].active_material
    assert core.settings('Cube')['mirror'] is True
    for i in range(3):
        image = fp._nodes(mat, i)[0].image
        assert image.packed_file and abs(image.pixels[3]-.75)<.005
fp.unregister()
print('PASS face painting, layer targeting, symmetry, UV restoration and save/reload')
