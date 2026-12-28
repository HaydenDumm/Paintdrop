"""Isolate the refit from all upstream changes on the very same decimated mesh.
blender -b --factory-startup --python-exit-code 1 --python tests/refit_benchmark.py -- /path/to/work results.json
The input work folder needs pre-refit low.blend, tidy.npy and high.npz from Prep.
"""
import json
from pathlib import Path
import sys
import bpy
from mathutils.bvhtree import BVHTree
import numpy as np

work, output = map(Path, sys.argv[-2:])
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/game-ready-character/scripts'))
from refit import fit_mesh, faces, dot


def normals(x, f):
    fn = faces(x, f)
    a = np.stack([np.bincount(f.ravel(), np.repeat(fn[:, i], 3), len(x)) for i in range(3)], 1)
    return a / (np.linalg.norm(a, axis=1)[:, None] + 1e-20)


def score(me, test):
    x = np.empty(len(me.vertices) * 3, np.float32)
    f = np.empty(len(me.loops), np.int32)
    me.vertices.foreach_get('co', x)
    me.loops.foreach_get('vertex_index', f)
    x, f = x.reshape(-1, 3), f.reshape(-1, 3)
    tree = BVHTree.FromPolygons(x.tolist(), f.tolist(), all_triangles=True)
    d = np.array([tree.find_nearest(p)[3] for p in test.tolist()]) * 1000
    return dict(triangles=len(f), mean_mm=float(d.mean()), p95_mm=float(np.percentile(d, 95)),
                p99_mm=float(np.percentile(d, 99)), max_mm=float(d.max())), faces(x, f)


bpy.ops.wm.open_mainfile(filepath=str((work / 'low.blend').resolve()), use_scripts=False)
mesh = bpy.data.objects['low'].data
points = np.load(work / 'tidy.npy').astype(float)
high = np.load(work / 'high.npz', allow_pickle=True)
# Exclude every point drawn for fitting, even those discarded by the normal test.
held = np.ones(len(points), bool)
held[np.random.default_rng(827).choice(len(points), min(480000, len(points)), replace=False)] = False
if not held.any():
    raise RuntimeError('This benchmark needs a dense sculpt with more than 480,000 vertices.')
test = points[np.random.default_rng(302).permutation(np.flatnonzero(held))[:100000]]
before, a = score(mesh, test)
n, mean, high_move = fit_mesh(mesh, points, high['G'], high['part'], normals)
after, b = score(mesh, test)
flips = int((dot(a, b) < 0).sum())
data = dict(held_out=len(test), matched=n, before=before, after=after, flips=flips,
            mean_movement_mm=float(mean), max_movement_mm=float(high_move))
print(json.dumps(data, indent=2))
with output.open('x', encoding='utf-8') as stream:
    json.dump(data, stream, indent=2)
if flips or before['triangles'] != after['triangles'] or after['mean_mm'] >= before['mean_mm']:
    raise AssertionError('Refit regression')
