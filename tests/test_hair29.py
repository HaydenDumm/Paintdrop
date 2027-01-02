"""Run with tests/run_portrait26.py hair29 in an isolated Blender."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import boot26
import json
import bpy
import numpy as np
import shapes26
from paintdrop import core26, game27, hair26, strand26, studio26, tips29


def connected(mesh):
    v, f = mesh['verts'], mesh['faces']
    assert np.isfinite(v).all() and len(f)+2 == len(v)
    assert mesh['uvs'].shape == (len(f)*4, 2)
    assert np.isfinite(mesh['uvs']).all() and mesh['uvs'].min() >= -1e-7 and mesh['uvs'].max() <= 1.000001
    assert len(mesh['along']) == len(v)
    links = {(a, b) for a, b in zip(f.ravel(), np.roll(f, -1, axis=1).ravel())}
    assert len(links) == len(f)*4 and all((b, a) in links for a,b in links)
    # A sealed surface can still hide a disconnected component.
    seen = {0}
    for _ in range(len(v)):
        near = {b for a,b in links if a in seen}
        if near <= seen:
            break
        seen |= near
    assert len(seen) == len(v)
    a, b, c = v[mesh['tris']].transpose(1,0,2)
    assert np.min(np.linalg.norm(np.cross(b-a, c-a), axis=1)) > 1e-15
    assert (a*np.cross(b,c)).sum() > 0


t = np.linspace(0., 1., 20)
x = np.c_[.01*t**2, .004*np.sin(t*5.), -.23*t]
locks = []
for sides in (6, 8, 10, 12):
    for rows in (8, 10, 19):
        for forks in (1, 2):
            for sweep in (-.7, .7):
                s = hair26.options('layered mass', dict(points=rows, sides=sides, forks=forks, sweep=sweep))
                l = strand26.Lock(x[0], [0,-1,0], x, settings=s)
                made = strand26.build(l)
                assert len(made['tris']) == 2*(sides*rows-2) + tips29.extra(s, rows, sides)
                connected(made)
                locks.append(l)
print('PASS 48 closed, connected, consistently wound quad builds including mirrored tips and simple LOD')

for budget in (2000, 4471, 8200, 12500, 16000, 30000):
    copies = [strand26.Lock.from_dict(l.to_dict()) for l in locks]
    full = game27.reduce_locks(copies, budget)
    out = strand26.bake(copies)
    assert out['tris'] <= budget and full >= out['tris']
    assert np.allclose(out['weights'].sum(1), 1.)
print('PASS mixed guide triangle budgets, UV and skinning')

from paintdrop import hair29, check27, hair27
hair26.register()
head = shapes26.head('Crown', drop=.02)['head']
bpy.context.view_layer.update()


def plan(*steps):
    stage, reports = studio26.run(dict(head=head.name, steps=list(steps)))
    job = core26.finish(stage, 'Hair 29')['job']
    return core26._jobs[job], reports


def apply(job):
    result = core26.apply(job)
    assert result['state']=='applied', result
    bpy.context.view_layer.update()


def undo(job):
    result = core26.rollback(job)
    assert result['state']=='reverted', result
    bpy.context.view_layer.update()


def stroke_uv(mesh):
    faces = mesh['faces']
    uvs = mesh['uvs'].reshape(-1,4,2)
    by_edge = {}
    for face, uv in zip(faces, uvs):
        if np.ptp(uv[:, 1])<1e-9:
            continue
        for i, j in enumerate((1,2,3,0)):
            a, b = int(face[i]), int(face[j])
            if uv[i, 1]!=uv[j, 1]:
                continue
            if (b,a) in by_edge:
                assert np.allclose(by_edge[b,a], uv[[j,i]]), (by_edge[b,a], uv[[j,i]])
            by_edge[a,b] = uv[[i,j]]


for l in locks:
    stroke_uv(strand26.build(l))
print('PASS every horizontal stroke matches across parent and emerging tips')

palette = ['#281941', '#674589', '#d9adf9']
job, reports = plan(dict(op='hair_crown', count=16), dict(op='hair_paint', palette=palette),
                    dict(op='hair_check'))
assert not hair26.names(head) and not bpy.data.materials.get(reports[1]['material'])
print('PASS crown report', reports[0], reports[2])
assert reports[2]['covered_percent']>95 and reports[2]['deepest_mm']<.05
assert not reports[0]['crossings']
assert all(row['behind'] and not row['cut_mm'] for row in reports[2]['ears'].values())
apply(job)
scalp = hair26.live_scalp(head)
hair = hair26.live_hair(head)
assert len(hair.rows)==25 and reports[0]['triangles']<9000
mat = bpy.data.materials[reports[1]['material']]
assert mat.node_tree.nodes['Shine'] and mat.node_tree.nodes['Iridescence']
assert reports[1]['strips']==7
assert len({tuple(n.location) for n in mat.node_tree.nodes})==len(mat.node_tree.nodes)
print('PASS 25 guides share seven packed washes and editable material controls')
assert bpy.data.images.get(mat.name).packed_file
for name in hair.rows:
    lock = hair.lock(name)
    assert np.linalg.norm(lock.root-lock.x[0])<.00002
    assert scalp.tree.find_nearest(lock.root)[3]<.00004
    assert bpy.data.objects[name].active_material==mat
print('PASS crown roots, staged brush atlas and shine, single preview and application')

# Optional visual fixture, never reads an artist file.
import os
if os.getenv('PD29_PREVIEW'):
    from mathutils import Vector
    scene = bpy.context.scene
    camera = bpy.data.objects.new('Check', bpy.data.cameras.new('Check'))
    scene.collection.objects.link(camera)
    camera.data.type = 'ORTHO'
    camera.data.ortho_scale = scalp.radius*3.6
    scene.camera = camera
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 4
    scene.cycles.max_bounces = 2
    scene.render.resolution_percentage = 100
    scene.render.resolution_x = scene.render.resolution_y = 512
    scene.world = bpy.data.worlds.new('Backdrop')
    scene.world.color = (.16, .16, .18)
    for tag,axis in [('front',scalp.face), ('side',scalp.right), ('back',-scalp.face)]:
        camera.location = Vector(scalp.centre+axis*scalp.radius*4-.21*scalp.radius*scalp.up)
        camera.rotation_euler = Vector(-axis).to_track_quat('-Z','Y').to_euler()
        scene.render.filepath = os.path.join(os.getenv('PD29_PREVIEW'), 'crown29_'+tag+'.png')
        bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(camera, do_unlink=True)

try:
    plan(dict(op='hair_crown'))
    raise AssertionError('Duplicate crown accepted')
except ValueError as exc:
    assert 'already' in str(exc)

name = next(iter(hair.rows))
frozen, _ = plan(dict(op='hair_freeze', locks=[1]))
apply(frozen)
was = bpy.data.objects[name][hair26.KEY]
roots = {n: hair.lock(n).root for n in hair.rows}
layers, changes = plan(dict(op='hair_layers', forks=2, locks=[1, 2, 3]))
apply(layers)
assert changes[0]['skipped']==1 and changes[0]['locks']==[2,3], changes
assert bpy.data.objects[name][hair26.KEY] == was
updated = hair26.live_hair(head)
for n in roots:
    assert np.allclose(updated.lock(n).root, roots[n])
undo(layers)
undo(frozen)
print('PASS selective retouch, preserved roots and frozen locks, rollback')

# A registered synthetic front sheet with the current silhouette dilated.
from mathutils import Matrix
img = bpy.data.images.new('Sheet', 256, 256)
e = bpy.data.objects.new('Aligned', None)
e.empty_display_type, e.empty_display_size, e.data = 'IMAGE', scalp.radius*3.6, img
bpy.context.scene.collection.objects.link(e)
m = np.eye(4)
m[:3,0],m[:3,1],m[:3,2],m[:3,3] = scalp.right, scalp.up, scalp.face, scalp.centre-scalp.face*.3
e.matrix_world = Matrix(m)
bpy.context.view_layer.update()
view = hair27.View(scalp, e.name)
geom = check27.geometry(hair, {n:hair.lock(n) for n in hair.rows})
mask = check27.render(scalp, geom, view, 1)[0]>0
sheet = np.zeros((256,256,4), 'f')
for i in range(6):
    mask |= np.roll(mask,1,0)|np.roll(mask,-1,0)|np.roll(mask,1,1)|np.roll(mask,-1,1)
sheet[mask] = (.38,.21,.59,1.)
img.pixels.foreach_set(sheet[::-1].copy().ravel())
fit, reports = plan(dict(op='hair_layers', pictures=['Aligned'], flatten=0, tuck=0))
print('PASS fitting', reports)
assert reports[0]['after']['front']>reports[0]['before']['front']
apply(fit)
undo(fit)
print('PASS measured silhouette fit and rollback')

path = Path(boot26.home.name)/'forks.glb'
export, reports = plan(dict(op='hair_game', file=str(path), budget=5500, bone_budget=8))
apply(export)
assert path.is_file() and reports[0]['triangles']<=5500 and reports[0]['swing_bones']<=8
undo(export)
assert not path.exists()
print('PASS real GLB export of layered, painted crown and rollback',reports[0]['triangles'])
undo(job)
assert not hair26.names(head)
assert not bpy.data.materials.get('Brush silk | '+head.name)

# 0.2.7 files lack fork parameters. Do not mutate them while inspecting.
legacy, _ = plan(dict(op='hair_place', preset='bangs', at=[-.5,.14]))
apply(legacy)
source = bpy.data.objects[hair26.names(head)[0]]
row = hair26.row_of(source)
for field in ('forks','split','sweep','rounded'):
    row['lock']['settings'].pop(field)
source[hair26.KEY] = json.dumps(row)
before = source[hair26.KEY]
twin, _ = plan(dict(op='hair_mirror',locks=[1],variation=0.))
assert source[hair26.KEY]==before
apply(twin)
assert len(hair26.names(head))==2
assert all(hair26.live_hair(head).lock(n).settings['forks']==0 for n in hair26.names(head))
undo(twin)
print('PASS old guide mirror and preview with no tip settings')

from paintdrop import panel26, panel27
panel26.register()
panel27.register()
bpy.context.view_layer.objects.active = head
bpy.context.window_manager.pd26_hair_head = head.name
assert bpy.ops.paintdrop.layer29(operation='hair_layers',forks=2,fit=0.)=={'FINISHED'}
assert hair26.row_of(source)['lock']['settings']['forks']==2
assert bpy.ops.paintdrop.layer29(operation='hair_paint')=={'FINISHED'}
atlas = source.active_material
assert bpy.data.images[atlas.name].packed_file
# Keep texture edits made after a preview was prepared.
pending, _ = plan(dict(op='hair_paint', palette=palette))
image = bpy.data.images[atlas.name]
image.pixels[0] = .77
try:
    apply(pending)
    raise AssertionError('Lost paint from a later brush stroke')
except ValueError as exc:
    assert 'painted' in str(exc)
assert abs(image.pixels[0]-.77)<.01
print('PASS panel operator, packed wash and stale brushwork refusal')

other = shapes26.head('Second', drop=.02)['head']
bpy.context.view_layer.update()
bpy.context.window_manager.pd26_hair_head = other.name
bpy.ops.object.select_all(action='DESELECT')
bpy.context.view_layer.objects.active = other
assert bpy.ops.paintdrop.layer29(operation='hair_crown', fit=0.)=={'FINISHED'}
other_names = hair26.names(other)
assert len(other_names)==24
source.select_set(True)
bpy.data.objects[other_names[0]].select_set(True)
was = source[hair26.KEY]
try:
    assert bpy.ops.paintdrop.layer29(operation='hair_layers')=={'CANCELLED'}
except RuntimeError as exc:
    assert 'just one head' in str(exc)
assert source[hair26.KEY]==was
bpy.ops.object.select_all(action='DESELECT')
other.select_set(True)
bpy.ops.object.mode_set(mode='EDIT')
assert not bpy.ops.paintdrop.layer29.poll()
bpy.ops.object.mode_set(mode='OBJECT')
panel27.unregister()
panel26.unregister()
hair26.unregister()
print('PASS multiple-head refusal and Object Mode guard')
