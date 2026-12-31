"""Sync of a shared face between two personas and the clearance report, on generated heads."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import boot26
import functools
import json
import bpy
import numpy as np
import shapes26
from paintdrop import core26, sync26

print = functools.partial(print, flush=True)


def own(o, block=None):
    return core26.read(core26.block_of(o, block)).astype(float)


def deltas(o):
    return {k.name: own(o, k.name)-own(o) for k in o.data.shape_keys.key_blocks[1:]}


def push(o, centre, amount, radius):
    """A stroke of the artist, straight on the mesh as a brush does it: all expressions follow."""
    a = own(o)
    w = np.exp(-((a-centre)**2).sum(1)/(2*radius**2))[:, None]*np.array(amount)
    for k in o.data.shape_keys.key_blocks:
        k.data.foreach_set('co', (core26.read(k.data)+w).astype('f').ravel())
    o.data.vertices.foreach_set('co', own(o).astype('f').ravel())


def run(op, d):
    s = core26.Stage()
    r = core26.finish(s, op, sync26.OPS[op](d, s))
    assert len(json.dumps({k: v for k, v in r.items() if k!='moves'}))<1400
    return r


def do(r, action='apply'):
    out = core26.dispatch(dict(job=r['job'], action=action, confirmed=True))
    assert out['state'] in ('applied', 'reverted'), out
    return out


def nose_of(o):
    s = core26.Stage()
    return sync26.marks(own(o), [sync26.centre(s, e, o) for e in sync26.parts(o, 'eye')])['nose']


def height(o, points):
    """How far the surface of `o` lies in front of its smooth self at these places: own space, seen from the front."""
    from mathutils.bvhtree import BVHTree
    t = BVHTree.FromPolygons(own(o).tolist(), core26.triangles(o).tolist())
    return np.array([t.ray_cast((p[0], -1, p[2]), (0, 1, 0))[0][1] for p in points])


for dense, title in ((1., 'same mesh'), (1.4, 'unequal topology')):
    boot26.empty()
    a = shapes26.head('A')
    b = shapes26.head('B', rig_at=(2.45, .3, 0), drop=.018, dense=dense)
    A, B = a['head'], b['head']
    uv = [core26.read(l.data, 'uv', 2).copy() for l in B.data.uv_layers]
    # a narrow scar through one brow of B
    c = own(B)
    line = np.exp(-((c[:, 0]-.030-.25*(c[:, 2]-1.625))/.0014)**4)*(abs(c[:, 2]-1.625)<.009)*(c[:, 1]<0)
    for k in B.data.shape_keys.key_blocks:
        k.data.foreach_set('co', (core26.read(k.data)+line[:, None]*[0, .0009, 0]).astype('f').ravel())
    B.data.vertices.foreach_set('co', own(B).astype('f').ravel())
    scar = np.flatnonzero(line>.6)
    before, shape = own(B), deltas(B)
    tip = nose_of(A)
    assert np.linalg.norm(tip-nose_of(B))<.004, (tip, nose_of(B))
    gx, gz = np.meshgrid(np.linspace(-.012, .012, 9), np.linspace(-.012, .012, 9))
    grid = np.stack([gx.ravel()+tip[0], gx.ravel()*0, gz.ravel()+tip[2]], 1)
    facets = abs(height(A, grid)-height(B, grid)).max()*1000     # what the two meshes differ by before anybody edits
    push(A, tip, [0, -.0015, 0], .008)
    missing = abs(height(A, grid)-height(B, grid))*1000
    pose = np.array(b['rig'].pose.bones['head'].matrix)
    r = run('sync', dict(source=A.name, target=B.name))
    assert np.allclose(own(B), before), 'A preview changed the scene'
    do(r)
    after = own(B)
    left = abs(height(A, grid)-height(B, grid))*1000
    print(title, 'facets', facets.round(3), 'to carry mean', missing.mean().round(3), 'match', r['match'], 'nose left over mm max', left.max().round(3), 'mean', left.mean().round(3), 'scar moved mm', np.linalg.norm(after-before, axis=1)[scar].max().round(7)*1000, r['features'], r.get('kept_detail'), r.get('noise_mm'), r.get('uncertain_untouched'))
    assert left.max()<.02 if dense==1 else left.mean()<.6*missing.mean(), left.mean()
    assert len(scar)>3 and np.linalg.norm((after-before)[scar], axis=1).max()<(5e-5 if dense==1 else 2.5e-4), 'The scar was changed'
    assert max(abs(v-shape[k]).max() for k, v in deltas(B).items())<1e-6
    assert all(np.array_equal(u, core26.read(l.data, 'uv', 2)) for u, l in zip(uv, B.data.uv_layers))
    assert np.array_equal(pose, np.array(b['rig'].pose.bones['head'].matrix)) and tuple(np.round(b['rig'].location, 5))==(2.45, .3, 0)
    print('PASS', title, 'nose carried over, scar, expressions, UVs and pose kept')
    r2 = run('sync', dict(source=A.name, target=B.name))
    again = max([v['max_mm'] for v in r2.get('moves', {}).values()] or [0])
    print(title, 'second sync moves mm', again)
    assert again<(.01 if dense==1 else .6)      # known weakness: by surface it still settles a little
    # an own nose of the persona survives a later change of the chin
    push(B, nose_of(B)+[.004, 0, .004], [0, -.0008, 0], .004)
    mine = own(B)
    s = core26.Stage()
    chin = sync26.marks(own(A), [sync26.centre(s, e, A) for e in sync26.parts(A, 'eye')])['chin']
    push(A, chin, [0, -.001, 0], .008)
    r3 = run('sync', dict(source=A.name, target=B.name))
    do(r3)
    near = np.linalg.norm(mine-nose_of(B), axis=1)<.010
    moved = np.linalg.norm(own(B)-mine, axis=1)*1000
    print(title, 'own nose changed mm', moved[near].max().round(4), 'chin moved mm', moved.max().round(3))
    assert moved[near].max()<(.12 if dense==1 else .35) and (.7 if dense==1 else .4)<moved.max()<1.3     # known weakness: by surface about half arrives
    assert ('warning' in r3)==(dense!=1)
    do(r3, 'rollback')
    assert abs(own(B)-mine).max()<1e-6
    print('PASS', title, 'a personal nose survives another sync, and one sync is taken back alone')

# locks
core26.settings(B, dict(locks=['nose']))
push(A, nose_of(A), [0, -.002, 0], .007)
n = own(B)
r = run('sync', dict(source=A.name, target=B.name, features=['nose', 'chin']))
assert r['features']['nose']=='locked'
s = core26.Stage()
m = sync26.marks(n, [sync26.centre(s, e, B) for e in sync26.parts(B, 'eye')])
do(r)
assert np.allclose(own(B)[sync26.regions(m)==core26.REGIONS.index('nose')], n[sync26.regions(m)==core26.REGIONS.index('nose')])
print('PASS a locked nose stays')

# eyes that share one mesh: only the object of the target moves
boot26.empty()
a, b = shapes26.head('A'), shapes26.head('B', rig_at=(2.45, 0, 0), drop=.018)
for x, y in zip(a['eyes'], b['eyes']):
    y.data = x.data
for x in a['eyes']:
    x.location.y -= .001
bpy.context.view_layer.update()
at = [e.matrix_world.translation.copy() for e in b['eyes']]
r = run('sync', dict(source=a['head'].name, target=b['head'].name))
do(r)
bpy.context.view_layer.update()
step = [round((e.matrix_world.translation-p).y*1000, 2) for e, p in zip(b['eyes'], at)]
assert step==[-1., -1.] and 'shared' in r['eyes']['how'], (step, r['eyes'])
assert abs(a['eyes'][0].location.y+.001)<1e-6
do(r, 'rollback')
print('PASS eyes with one shared mesh follow by their object')

# clearance: the studs of the fixture hang 0.6 mm beside the lobe, so push each 1 mm into it
v = own(b['earrings'])
from mathutils.bvhtree import BVHTree
skin = BVHTree.FromPolygons(own(b['head']).tolist(), core26.triangles(b['head']).tolist())
for one in (v[:, 0]<0, v[:, 0]>0):
    hit = min((skin.find_nearest(p.tolist()) for p in v[one]), key=lambda h: h[3])
    v[one] -= np.array(hit[1])*(hit[3]+.001)
b['earrings'].data.vertices.foreach_set('co', v.astype('f').ravel()); b['earrings'].data.update()
r = run('clearance', dict(head=b['head'].name, against=[b['earrings'].name, *[e.name for e in b['eyes']]]))
print(r['clipping'], r['intended'])
assert r['state']=='checked' and b['earrings'].name in r['intended'] and b['earrings'].name not in r['clipping']
v = own(b['earrings']); v[:len(v)//2, 0] += .012
b['earrings'].data.vertices.foreach_set('co', v.astype('f').ravel()); b['earrings'].data.update()
r = run('clearance', dict(head=b['head'].name, against=[b['earrings'].name]))
print(r['clipping'], r['intended'])
assert r['clipping'][b['earrings'].name]['deepest_mm']>5
print('PASS clearance tells a contact at the lobe from an earring in the head')
for bad in (dict(source='x', target='y'), dict(source=a['head'].name, target=a['head'].name), dict(source=a['head'].name, target=b['head'].name, features=['wings'])):
    try:
        run('sync', bad)
    except ValueError:
        continue
    raise AssertionError(bad)
print('PASS plain errors')
