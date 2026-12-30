"""Blender -b --factory-startup --python-exit-code 1 --python tests/test_export22.py"""
import importlib
import json
from pathlib import Path
import sys
import tempfile
import types

import bpy
import numpy as np


def _module():
    pack = types.ModuleType('pd_export22_test')
    pack.__path__ = [str(Path(__file__).resolve().parents[1]/'paintdrop')]
    sys.modules[pack.__name__] = pack
    return importlib.import_module(pack.__name__+'.export22')


def _tube(name, rings, radius, low, high, around=48, closed=False):
    """A tube with a UV map; radius may be a function of 0..1."""
    r = radius if callable(radius) else lambda t: radius
    v = [(r(j/rings)*np.cos(a), r(j/rings)*np.sin(a), low+(high-low)*j/rings)
         for j in range(rings+1) for a in np.linspace(0, 2*np.pi, around, endpoint=False)]
    f, uv = [], []
    for j in range(rings):
        for i in range(around):
            k = (i+1) % around
            f.append((j*around+i, j*around+k, (j+1)*around+k, (j+1)*around+i))
            uv += [(i/around, j/rings), ((i+1)/around, j/rings), ((i+1)/around, (j+1)/rings), (i/around, (j+1)/rings)]
    if closed:
        f.append(tuple(rings*around+i for i in range(around)))
        uv += [(.5, .99)]*around
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(v, [], f)
    mesh.uv_layers.new(name='UVMap').data.foreach_set('uv', np.array(uv, 'f').ravel())
    mesh.shade_smooth()
    return bpy.data.objects.new(name, mesh)


def _picture(name, rgb, size=64, colour=True):
    im = bpy.data.images.new(name, size, size)
    im.colorspace_settings.name = 'sRGB' if colour else 'Non-Color'
    im.pixels.foreach_set(np.tile(np.array([*rgb, 1], 'f'), size*size))
    im.pack()
    return im


def _mat(name, colour=(.5, .5, .5), metal=0.):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    b.inputs['Base Color'].default_value = (*colour, 1)
    b.inputs['Metallic'].default_value = metal
    return m, b, m.node_tree


def persona():
    scene = bpy.context.scene
    col = bpy.data.collections.new('Persona')
    scene.collection.children.link(col)
    data = bpy.data.armatures.new('Rig')
    rig = bpy.data.objects.new('Rig', data)
    col.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode='EDIT')
    prev = None
    for name, z in (('hips', .8), ('spine', 1.), ('twist', 1.2), ('head', 1.5), ('jaw', 1.6)):
        b = data.edit_bones.new(name)
        b.head, b.tail, b.parent = (0, 0, z), (0, 0, z+.1), prev
        prev = b
    bpy.ops.object.mode_set(mode='OBJECT')
    rig.location = 2, 0, 0
    parts = {}
    parts['Body'] = _tube('Body', 90, lambda t: .16-.1*t, .2, 1.5, 96)
    parts['Head'] = _tube('Head', 24, lambda t: .06+.05*np.sin(3*t), 1.5, 1.75, 96, True)
    parts['Shirt'] = _tube('Shirt', 60, .17, .8, 1.2, 96)
    parts['Buckle'] = _tube('Buckle', 4, .02, .9, .92, 12)
    parts['Button'] = _tube('Button', 4, .01, 1., 1.01, 12)
    for o in parts.values():
        col.objects.link(o)
        o.parent = rig
        o.modifiers.new('Armature', 'ARMATURE').object = rig
        z = np.array([v.co.z for v in o.data.vertices])
        for k, name in enumerate(('hips', 'spine', 'twist', 'head', 'jaw')):
            g = o.vertex_groups.new(name=name)
            for i, h in enumerate(z):
                g.add([i], float(np.exp(-abs(h-(.8+.2*k))*4))*3+.01, 'REPLACE')
    body, head, shirt = parts['Body'], parts['Head'], parts['Shirt']
    show = body.vertex_groups.new(name='show')
    show.add([v.index for v in body.data.vertices if not .85 < v.co.z < 1.15], 1, 'REPLACE')
    m = body.modifiers.new('Under shirt', 'MASK')
    m.vertex_group = 'show'
    m.show_viewport = False
    shirt.modifiers.new('Thickness', 'SOLIDIFY').thickness = .01
    # The skin takes its colour from the points through a node: it needs a bake.
    c = body.data.color_attributes.new('Skin tone', 'FLOAT_COLOR', 'POINT')
    c.data.foreach_set('color', np.tile(np.array([.6, .25, .1, 1], 'f'), len(body.data.vertices)))
    mat, b, tree = _mat('Skin', metal=0)
    n = tree.nodes.new('ShaderNodeVertexColor')
    n.layer_name = 'Skin tone'
    tree.links.new(n.outputs[0], b.inputs['Base Color'])
    body.data.materials.append(mat)
    # Misleading picture names: only the links count.
    mat, b, tree = _mat('Linen')
    nodes = {k: tree.nodes.new('ShaderNodeTexImage') for k in 'cno'}
    nodes['o'].image = _picture('normal colour', (.9, .3, .7), colour=False)
    nodes['n'].image = _picture('linen orm', (.5, .5, 1), colour=False)
    nodes['c'].image = _picture('metal', (.2, .4, .8), 256)
    bump, sep = tree.nodes.new('ShaderNodeNormalMap'), tree.nodes.new('ShaderNodeSeparateColor')
    for a, z in ((nodes['c'].outputs[0], b.inputs['Base Color']), (nodes['n'].outputs[0], bump.inputs['Color']),
                 (bump.outputs[0], b.inputs['Normal']), (nodes['o'].outputs[0], sep.inputs[0]),
                 (sep.outputs[1], b.inputs['Roughness']), (sep.outputs[2], b.inputs['Metallic'])):
        tree.links.new(a, z)
    shirt.data.materials.append(mat)
    mat, b, tree = _mat('Face')
    n = tree.nodes.new('ShaderNodeTexImage')
    n.image = _picture('face', (.8, .6, .5), 128)
    tree.links.new(n.outputs[0], b.inputs['Base Color'])
    head.data.materials.append(mat)
    parts['Buckle'].data.materials.append(_mat('Gold', (.64, .36, .09), 1)[0])
    # Point colours changed by a node, and a UV map without any area.
    button = parts['Button'].data
    c = button.color_attributes.new('Tone', 'FLOAT_COLOR', 'POINT')
    c.data.foreach_set('color', np.tile(np.array([.5, .4, .2, 1], 'f'), len(button.vertices)))
    button.uv_layers[0].data.foreach_set('uv', np.zeros(len(button.loops)*2, 'f'))
    mat, b, tree = _mat('Horn')
    n, gamma = tree.nodes.new('ShaderNodeVertexColor'), tree.nodes.new('ShaderNodeGamma')
    n.layer_name, gamma.inputs[1].default_value = 'Tone', 2
    tree.links.new(n.outputs[0], gamma.inputs[0])
    tree.links.new(gamma.outputs[0], b.inputs['Base Color'])
    button.materials.append(mat)
    head.shape_key_add(name='Basis')
    for name in ('blink', 'open'):
        k = head.shape_key_add(name=name)
        k.data[5].co.x += .01
        k.value = .5
    return rig


def _state():
    return json.dumps([[o.name, o.data.name if o.data else '', [(m.name, m.show_viewport) for m in o.modifiers],
                        len(o.data.vertices) if o.type == 'MESH' else 0, [g.name for g in o.vertex_groups]]
                       for o in bpy.data.objects] + [[len(getattr(bpy.data, k)) for k in
                       ('scenes', 'objects', 'meshes', 'materials', 'images', 'armatures')]])


def _pixel(path):
    im = bpy.data.images.load(str(path))
    im.colorspace_settings.name = 'Non-Color'
    p = np.array(im.pixels[:]).reshape(-1, 4)
    size = tuple(im.size)
    bpy.data.images.remove(im)
    return p[len(p)//2+size[0]//2], size


def _rejects(call, text):
    try:
        call()
    except ValueError as exc:
        assert text in str(exc), exc
        return
    raise AssertionError('Accepted: '+text)


def suite():
    x = _module()
    points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)]
    solid = [(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)]
    for faces, result in ((solid[:3], [1, 0]), (solid+[(1, 2, 4)], [0, 1])):
        mesh = bpy.data.meshes.new('patch')
        mesh.from_pydata(points, [], faces)
        assert x._patch(mesh, None, .001) == result and len(mesh.polygons) == 4
        assert not len(x._border(mesh)[0])
        bpy.data.meshes.remove(mesh)
    persona()
    before = _state()
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        bones = [dict(name='hips', parent=None, pos=[0, .8, 0]), dict(name='spine', parent='hips', pos=[0, 1, 0]),
                 dict(name='head', parent='spine', pos=[0, 1.5, 0])]
        (folder/'skeleton.json').write_text(json.dumps(dict(bones=bones)))
        base = dict(collection='Persona', rig='Rig', key='test', budget=14000, skin=['Body'],
                    names={'Head': 'Face', 'Shirt': 'Cloth_shirt'}, sizes=dict(paint=128, normal=64, mask=64),
                    skeleton=str(folder/'skeleton.json'))
        game, safe = folder/'game', folder/'safe'
        game.mkdir()
        (game/'test.glb').write_bytes(b'old')
        for kind in ('toon', 'glb'):
            design = dict(base, out=str(folder/kind), format=kind)
            if kind == 'toon':
                design['install'] = dict(to=str(game), backup=str(safe))
            r = x.run('game_export', design)
            json.dumps(r)
            print(kind, r['triangles_before'], '->', r['triangles'], r['nodes'], r['borders'], r['seconds'], r['warnings'])
            assert r['ok'], (r['checks'], r['warnings'])
            assert _state() == before, 'The scene of the artist changed'
            assert set(r['nodes']) == {'Body', 'Face', 'Cloth_shirt', 'Jewel_metal'}
            assert .8*14000 < r['triangles'] <= 14000 and r['keys'] == {'Face': 2}
            assert r['masks'] == {'Body': ['Under shirt']} and r['baked'] == ['Body', 'Button']
            assert r['borders']['Body']['seam_points'] == 96 and r['borders']['Body']['seam_mm'] < .01
            assert r['bones']['folded'] == ['twist', 'jaw'] and r['bones']['exported'] == 3
            doc, rest = x._read(Path(r['file']))
            names = {n.get('name') for n in doc['nodes']}
            assert {'hips', 'spine', 'head', 'test_rig'} <= names and not names & {'twist', 'jaw'}
            head = next(n for n in doc['nodes'] if n.get('name') == 'head')
            spine = next(n for n in doc['nodes'] if n.get('name') == 'spine')
            assert doc['nodes'].index(head) in spine['children'] and abs(head['translation'][1]-.5) < 1e-4
            assert bool(doc.get('materials')) == (kind == 'glb')
            if kind == 'glb':
                assert len(doc['images']) == 9 and sum('occlusionTexture' in m for m in doc['materials']) == 3
            out = folder/kind
            paint, size = _pixel(out/'test_cloth_shirt_paint.png')
            assert size == (128, 128) and np.allclose(paint[:3], (.2, .4, .8), atol=.01)
            assert np.allclose(_pixel(out/'test_cloth_shirt_normal.png')[0][:3], (.5, .5, 1), atol=.01)
            mask = _pixel(out/'test_cloth_shirt_mask.png')[0]
            assert np.allclose(mask, (0, 0, .7, .935) if kind == 'toon' else (.9, .3, .7, 1), atol=.01), mask
            assert np.allclose(_pixel(out/'test_body_paint.png')[0][:3], x._srgb([.6, .25, .1]), atol=.02)
            jewel = next(m for m in doc['meshes'] if m['name'] == 'Jewel_metal')
            colours = np.concatenate([x._array(doc, rest, p['attributes']['COLOR_0']) for p in jewel['primitives']])
            want = np.array([(.8, .6, .3, 1), (.5, .4, .2, 0)] if kind == 'toon' else
                            [(.64, .36, .09, 1), (.25, .16, .04, 0)])
            away = np.abs(colours[:, None]-want[None]).max(2)
            assert away.min(1).max() < .02 and away.min(0).max() < .02, np.unique(colours.round(2), axis=0)
        assert (game/'test.glb').stat().st_size > 1000
        assert [p.read_bytes() for p in safe.rglob('test.glb')] == [b'old']
        bad = dict(base, out=str(folder/'bad'))
        (folder/'file').write_text('x')
        _rejects(lambda: x.run('game_export', dict(bad, install=dict(to=str(game)))), 'Give install')
        size = (game/'test.glb').stat().st_size
        _rejects(lambda: x.run('game_export', dict(bad, install=dict(to=str(game), backup=str(folder/'file'/'b')))),
                 'Nothing installed')
        assert (game/'test.glb').stat().st_size == size
        _rejects(lambda: x.run('game_export', dict(bad, budget=3000)), 'Kept parts alone')
        _rejects(lambda: x.run('game_export', dict(bad, keep=['Nobody'])), 'unknown part')
        assert _state() == before
    print('PASS export22')


if __name__ == '__main__':
    suite()
