"""Headless Sculpt Review measurements with generated geometry only."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import boot26
import json
import bpy
import numpy as np
import shapes24
import shapes26
from paintdrop import audit28, forms


def check(obj, v, candidate=None, **design):
    result = audit28.audit(obj, v, candidate, design)
    json.dumps(result, allow_nan=False)
    return result


def static():
    # One intentionally open triangle. Keeping it open is not a regression.
    v = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    mesh = shapes26.solid('Leshra', v, [[0, 1, 2]])
    row = check(mesh, v, v.copy(), character='Leshra')
    assert audit28.stamp(mesh, {}) == ''
    assert row['anatomy'] == 'nonhuman' and 'Mask' in row['inspect']
    assert row['topology']['boundary_edges'] == 3 and not row['blockers']
    assert check(mesh, v, v[[0, 2, 1]])['deformation']['reversed'] == 1
    assert check(mesh, v, v[[0, 0, 2]])['blockers']
    assert check(mesh, v, v[:-1])['blockers']
    assert check(mesh, v, np.full_like(v, np.inf))['blockers']
    bad = v[[0, 0, 1]]
    row = check(mesh, bad, bad)
    assert not row['blockers'] and row['deformation']['degenerate_before'] == 1
    assert check(mesh, v, poses=['arms'])['warnings']
    for design in ({'against': 'not a list'}, {'poses': ['unknown']},
                   {'expressions': ['blink']*10}):
        try:
            check(mesh, v, **design)
        except ValueError:
            pass
        else:
            raise AssertionError(design)
    # A valid neutral edit may invert a face on just one expression.
    mesh.shape_key_add(name='Basis')
    expression = mesh.shape_key_add(name='Smile')
    expression.data[2].co.y = .05
    tweak = v.copy()
    tweak[2, 1] = .9
    row = check(mesh, v, tweak)
    assert row['blockers'] and row['expressions']['Smile']['reversed'] == 1
    old_stamp = audit28.stamp(mesh, {})
    expression.slider_max = .5
    assert audit28.stamp(mesh, {}) != old_stamp
    assert not check(mesh, v, tweak)['blockers']
    expression.slider_max = 1.
    initial = audit28.stamp(mesh, {})
    mask = mesh.vertex_groups.new(name='Mask')
    expression.vertex_group = mask.name
    assert audit28.stamp(mesh, {}) != initial
    masked = check(mesh, v, tweak)['expressions']['Smile']
    assert not masked['moving'] and not masked['reversed']
    masked_stamp = audit28.stamp(mesh, {})
    mask.add([2], 1., 'REPLACE')
    assert audit28.stamp(mesh, {}) != masked_stamp
    assert check(mesh, v, tweak)['expressions']['Smile']['reversed'] == 1
    print('PASS source topology, preservation, expression-only hazard, malformed requests')


def hinge():
    # Fold two triangles around a shared edge. Both rotate less than 90 degrees
    # and all edge lengths remain constant, so strain and normal checks pass.
    xyz = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., -1., 0.]])
    mesh = shapes26.solid('Fold', xyz, [[0, 1, 2], [1, 0, 3]])
    moved = xyz.copy()
    moved[2:, 1] *= np.cos(np.deg2rad(70))
    moved[2:, 2] = np.sin(np.deg2rad(70))
    row = check(mesh, xyz, moved)
    assert not row['blockers'] and row['warnings']
    stats = row['deformation']
    assert stats['new_creases'] == 1 and stats['crease_at'] == [.5, 0, 0]
    assert stats['after_deg'] == 140 and stats['angle_deg'] == 0
    assert not stats['stretched'] and not stats['compressed']
    assert check(mesh, moved)['deformation']['sharp_edges'] == 1
    assert check(mesh, moved, moved)['deformation']['new_creases'] == 0
    print('PASS constant-length hinge and local edit anchor')


def expressions():
    objects = shapes26.head('Elizabeth')
    head, rig = objects['head'], objects['rig']
    smile = head.data.shape_keys.key_blocks['smile']
    smile.value = .35
    original = smile.value
    co = forms.field(head.data.vertices)
    inputs = [o.name for o in bpy.data.objects]
    active = bpy.context.active_object
    uv = forms.field(head.data.uv_layers[0].data, 'uv', 2)
    matrices = [np.asarray(b.matrix_basis) for b in rig.pose.bones]
    result = check(head, co, co.copy(), poses=['turn'], character='Elizabeth')
    assert result['anatomy'] == 'human'
    assert set(result['expressions']) == {'smile', 'open', 'blink'}
    assert all(row['moving'] and not row['reversed'] for row in result['expressions'].values())
    assert not result['blockers'] and result['unbound'] == 0
    assert result['poses']['turn']['before'] == result['poses']['turn']['after']
    assert smile.value == original and np.array_equal(co, forms.field(head.data.vertices))
    assert np.array_equal(uv, forms.field(head.data.uv_layers[0].data, 'uv', 2))
    assert all(np.array_equal(m, np.asarray(b.matrix_basis)) for m, b in zip(matrices, rig.pose.bones))
    assert inputs == [o.name for o in bpy.data.objects] and active == bpy.context.active_object
    print('PASS rig, mix, UVs, selection and scene unchanged, three expression probes')


def garment():
    body, vest, rig = shapes24.figure()
    co = forms.field(body.data.vertices)
    after = co.copy()
    after[:, 0] *= 1.12
    row = check(body, co, after, poses=['twist', 'crouch', 'arms'], against=[vest.name])
    assert not row['blockers']
    assert row['topology']['interior_poles'] == 0 and row['topology']['quads_pct'] == 100
    assert row['contacts']['Vest']['before'] == 0 and row['contacts']['Vest']['after'] > 0
    assert row['poses']['twist']['contacts']['Vest']['after'] > 0
    assert row['poses']['arms']['skipped'] and row['poses']['crouch']['missing']
    assert any('Inspect new contact' in w for w in row['warnings'])
    # Armature was never posed or written, even when remapping a bone explicitly.
    probe = check(body, co, poses=['turn'], bones={'head': 'spine'})
    assert 'before' in probe['poses']['turn']
    for b in rig.pose.bones:
        assert np.array_equal(np.asarray(b.matrix_basis), np.eye(4))
    assert np.array_equal(forms.field(body.data.vertices), co)
    options = {'poses': ['twist'], 'against': [vest.name]}
    original = audit28.stamp(body, options)
    assert audit28.stamp(body, options) == original
    vest.vertex_groups['spine'].add([0], .01, 'REPLACE')
    assert audit28.stamp(body, options) != original
    vest.shape_key_add(name='Basis')
    key = vest.shape_key_add(name='Stretch')
    key.data[0].co.z += .1
    original = audit28.stamp(body, options)
    key.value = .8
    assert audit28.stamp(body, options) != original
    print('PASS rest and moving garment contacts, explicit bone aliases, missing poses')


static()
hinge()
expressions()
garment()
