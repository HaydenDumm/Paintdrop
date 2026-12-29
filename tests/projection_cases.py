"""Regression cases for multiview paint, executed inside isolated Blender."""
import tempfile
from importlib import import_module
from pathlib import Path

import bpy
import numpy as np


def _write(path, rgba):
    h, w = rgba.shape[:2]
    img = bpy.data.images.new(path.name, w, h, alpha=True)
    try:
        img.file_format = 'PNG'
        img.filepath_raw = str(path)
        img.pixels.foreach_set(rgba.ravel())
        img.save()
    finally:
        bpy.data.images.remove(img)


def _mesh():
    # Red and blue sides with separate UV islands. The last two faces
    # represent a different material occluding the middle of the front.
    v = np.array([(x, y, z) for y in (-1, 1)
                  for x, z in ((0, 0), (1, 0), (1, 1), (0, 1))]
                 + [(.4, -1.1, 0), (.6, -1.1, 0), (.6, -1.1, 1), (.4, -1.1, 1)], 'f')
    f = np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]], 'i')
    uv = v[f][:, :, [0, 2]].copy()
    uv[:, :, 0] *= .45
    uv[2:, :, 0] += .55
    return dict(v=v, f=f, all_f=np.vstack((f, [[8, 9, 10], [8, 10, 11]])), uv=uv)


def test_projection(pkg):
    project = import_module(pkg+'.projection' if pkg else 'projection').project
    data = _mesh()
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)/'sheet.png'
        sheet = np.ones((96, 192, 4), 'f')
        sheet[:, :96, :3] = (.9, .14, .1)
        sheet[48:, :96, :3] = (.15, .9, .1)
        sheet[:, 96:144, :3] = (.1, .2, .95)
        sheet[:, 144:, :3] = (.1, .8, .9)
        sheet[68:86, 12:27, 3] = 0
        sheet[:, 38:58, :3] = (.03, .1, .97)  # Hidden object's contrasting edge.
        _write(path, sheet)
        views = [dict(reference=str(path), view='front', crop=[0, 0, .5, 1]),
                 dict(reference=str(path), view='back', crop=[.5, 0, 1, 1])]
        opts = dict(views=views, strength=1.)
        image = np.full((60, 200, 4), .3, 'f')
        image[:, :, 3] = 1
        mask = np.ones(image.shape[:2], bool)
        mask[:, 90:110] = False
        mask[33:37, 68:78] = False
        area = mask.copy()
        area[:, 90:92] = True
        original = image.copy()
        result = project(data, opts, image, mask, area)
        assert result['projected_texels'] > 8000, result
        assert result['projection_error_255'][0] > result['projection_error_255'][1], result
        assert image[12, 12, 0] > .8 and image[48, 72, 1] > .8
        assert image[12, 180, 1] < .3 and image[12, 124, 1] > .7
        assert np.array_equal(image[:, :, 3], original[:, :, 3])
        assert np.array_equal(image[~area], original[~area])
        assert np.array_equal(image[:, 39:51], original[:, 39:51])  # Hidden by other slot.
        assert np.array_equal(image[48, 19], original[48, 19])  # Alpha exclusion.
        assert np.allclose(image[:, 89], image[:, 91])  # Limited gutter.
        print('PASS multiview orientation, depth, alpha masks and protected UV islands')
        # Upsample past the reference resolution. A neighboring opaque
        # occluder must not leak blue into red at the visible edge.
        large = np.ones((60, 1000, 4), 'f')
        project(data, dict(opts, views=views[:1]), large, np.ones(large.shape[:2], bool))
        # Pixel 177 in a 450-wide island maps to x=37.37 in a 96-wide view,
        # between the last valid column and the first occluded column.
        assert large[12, 177, 0] > .8 and large[12, 177, 2] <= large[12, 177, 1], large[12, 177]
        assert np.array_equal(large[12, 180], [1, 1, 1, 1])
        print('PASS upsampled occlusion does not mix colors from hidden layers')
        # A swatch selects a material on an otherwise fully opaque reference.
        swatch = original.copy()
        result = project(data, dict(opts, swatch_rgb=[230, 36, 26]), swatch, mask)
        assert result['view_hits']['back'] == 0 and swatch[12, 12, 0] > .8
        assert np.array_equal(swatch[48, 72], original[48, 72])
        assert np.array_equal(swatch[:, 110:], original[:, 110:])
        print('PASS calibrated view excludes unrelated colors without erasing original pixels')
        # Interchanging triangle order and view order must not change stacked UVs.
        stack = _mesh()
        stack['uv'][2:, :, 0] -= .55
        a, b = original.copy(), original.copy()
        project(stack, opts, a, mask)
        stack['f'], stack['uv'] = stack['f'][::-1], stack['uv'][::-1]
        project(stack, dict(views=views[::-1], strength=1.), b, mask)
        assert np.allclose(a, b, atol=1e-5), np.max(np.abs(a-b))
        assert a[16, 14, 0] > .35 and a[16, 14, 2] > .35
        print('PASS stacked UV transfer is independent of triangle and camera order')
        side = _mesh()
        side['v'][:, :2] = np.column_stack((-side['v'][:, 1], side['v'][:, 0]))
        sideviews = [dict(views[0], view='right'), dict(views[1], view='left')]
        rotated = original.copy()
        project(side, dict(views=sideviews, strength=1.), rotated, mask, area)
        assert np.allclose(rotated, image, atol=1e-5)
        assert not project(data, {}, image, mask)
        for invalid in ([views[0], views[0]], [dict(views[0], crop=[0, 0, .0001, 1])]):
            try:
                project(data, dict(views=invalid), image, mask)
            except ValueError:
                continue
            raise AssertionError('Invalid views accepted')
        print('PASS side views match rotated front/back and invalid crops fail cleanly')
        # At an oblique partial-alpha cutoff, coverage must scale the result
        # continuously instead of abruptly switching to a fully opaque texel.
        square = dict(v=data['v'][:4], f=data['f'][:2], all_f=data['f'][:2],
                      uv=data['v'][data['f'][:2]][:, :, [0, 2]])
        art = np.full((128, 128, 4), .5, 'f')
        art[:, :, :3] = [.8, .4, .2]
        _write(path, art)
        target = np.zeros_like(art)
        target[:, :, 3] = 1
        view = dict(reference=str(path), view='front', crop=[0, 0, 1, 1])
        flags = np.ones(target.shape[:2], bool)
        project(square, dict(views=[view], strength=1), target, flags)
        assert np.allclose(target[30, 20, :3], [.4, .2, .1], atol=.01), target[30, 20]
        print('PASS half-alpha artwork gives proportional transfer')
        # Already finished jeans. An unrelated brown accessory, and a pocket
        # line shifted away from the painted one, must not stamp over the UVs.
        blue = np.array([59., 53., 76.], 'f')/255
        target[:, :, :3] = blue - .035
        target[:, 76, :3] -= .095
        untouched = target.copy()
        art[:, :, 3] = 1
        art[:, :, :3] = blue
        art[:30, :, :3] = [.27, .21, .16]
        art[:, 92, :3] -= .07
        _write(path, art)
        project(square, dict(views=[view], strength=.7, fabric='denim',
                             swatch_rgb=[59, 53, 76]), target, flags)
        assert np.array_equal(target[:20], untouched[:20])
        assert target[60, 28, 0] - untouched[60, 28, 0] > .01
        assert target[60, 75, 0] - target[60, 76, 0] > .08
        assert abs(target[60, 91, 0]-target[60, 92, 0]) < .01
        print('PASS fabric retouch changes tones without doubling seams or painting accessories')
