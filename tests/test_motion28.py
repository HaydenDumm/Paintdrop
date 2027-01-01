"""Headless motion montage with synthetic keys and a weighted garment."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import boot26
import bpy
import json
import numpy as np
import shapes24
import shapes26
from paintdrop import forms, motion28, proof28


out = Path(boot26.home.name)/'motion.png'


def image():
    im = bpy.data.images.load(str(out), check_existing=False)
    try:
        w, h = im.size
        rgb = np.empty((h, w, 4), 'f')
        im.pixels.foreach_get(rgb.ravel())
        return rgb[::-1, :, :3]
    finally:
        bpy.data.images.remove(im)


def portrait():
    objects = shapes26.head('Review', drop=.01)
    head = objects['head']
    eyes = objects['eyes']
    rig = objects['rig']
    smile = head.data.shape_keys.key_blocks['smile']
    smile.value = .2
    expression = smile.value
    co = forms.field(head.data.vertices)
    after = co.copy()
    after[:, 1] -= .007*np.exp(-((co[:, 2]-1.55)**2+co[:, 0]**2)/.0002)
    mode = bpy.context.mode
    active = bpy.context.active_object
    matrices = [np.asarray(b.matrix_basis) for b in rig.pose.bones]
    options = dict(motion_view='three_quarter', material=False, size=144, poses=['turn'],
                   expressions=['blink', 'smile', 'open'], include=[o.name for o in eyes])
    guard = motion28.stamp(head, options)
    result = motion28.render(head, co, None, options, out)
    assert result['rows'] == ['rest', 'key:blink', 'key:smile', 'key:open', 'pose:turn']
    assert result['views'] == ['before_clay'] and result['cached_tiles'] == 0
    original = image()
    assert original.shape == (720, 144, 3)
    for index in range(1, 5):
        assert np.max(np.abs(original[index*144:(index+1)*144]-original[:144])) > .05
    result = motion28.render(head, co, after, options, out)
    assert result['cached_tiles'] == 5
    assert result['width'] == 432 and result['height'] == 720
    assert result['views'] == ['before_clay', 'after_clay', 'drift']
    assert all(d['max_depth_local'] > 0 for d in result['drift'].values())
    assert np.array_equal(original, image()[:, :144])
    json.dumps(result, allow_nan=False)
    if '--keep-motion' in sys.argv:
        Path(sys.argv[sys.argv.index('--keep-motion')+1]).write_bytes(out.read_bytes())
    assert np.array_equal(co, forms.field(head.data.vertices))
    assert guard == motion28.stamp(head, options)
    assert smile.value == expression and mode == bpy.context.mode
    assert active == bpy.context.active_object
    assert all(np.array_equal(m, np.asarray(b.matrix_basis)) for m, b in zip(matrices, rig.pose.bones))
    for bad in [dict(motion_view='invalid'), dict(expressions=[], poses=[]),
                dict(poses=['turn', 'run']), dict(poses=['arms'], expressions=[]),
                dict(expressions=['bad key']), dict(size=80)]:
        try:
            motion28.render(head, co, None, dict(options, **bad), out)
        except ValueError:
            pass
        else:
            raise AssertionError(bad)
    eyes[0].shape_key_add(name='Basis')
    blink = eyes[0].shape_key_add(name='blink')
    stamp = motion28.stamp(head, options)
    blink.data[4].co.x += .001
    assert stamp != motion28.stamp(head, options)
    print('PASS three isolated expressions, turn, motion cache, context guard and artist state')


def garment():
    body, vest, rig = shapes24.figure()
    co = forms.field(body.data.vertices)
    options = dict(motion_view='front', size=160, poses=['twist'], include=[vest.name])
    guard = motion28.stamp(body, options)
    posed = motion28.render(body, co, None, options, out)
    assert posed['views'] == ['before_material']
    original = image()
    assert not np.array_equal(original[:160], original[160:])
    assert all(np.array_equal(np.asarray(b.matrix_basis), np.eye(4)) for b in rig.pose.bones)
    vest.vertex_groups['spine'].add(list(range(len(vest.data.vertices))), 0., 'REPLACE')
    assert guard != motion28.stamp(body, options)
    motion28.render(body, co, None, options, out)
    result = image()
    assert np.array_equal(original[:160], result[:160])
    assert not np.array_equal(original[160:], result[160:])
    wire = motion28.render(body, co, co.copy(), dict(options, wire=True, crop=[.2, .1, .8, .6]), out)
    assert wire['views'] == ['before_wire', 'after_wire', 'drift']
    assert all(d['max_depth_local'] == 0 for d in wire['drift'].values())
    print('PASS garment pose, skin-weight dependency and unchanged drift')


portrait()
garment()
proof28.clear()
