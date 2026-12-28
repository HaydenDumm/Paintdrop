"""Measure bend sections and rear continuity of a DotSculpt rig with a body layer.

Run python tests/test_pose_quality.py path/to/rig.blend [path/to/materials.json].
A missing ray is a failed measurement, not a zero-width joint.
"""
from pathlib import Path
import json
import math
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
import dotsculpt


def evaluate(path, material=None):
    import bpy
    from mathutils.bvhtree import BVHTree
    import numpy as np
    sys.path.insert(0, dotsculpt.ENGINE)
    from poses import pose, surfaces, POSES

    bpy.ops.wm.open_mainfile(filepath=path, load_ui=False, use_scripts=False)
    arm = next(o for o in bpy.context.scene.objects if o.type=='ARMATURE' and 'hips' in o.pose.bones)
    objects = [o for o in bpy.context.scene.objects if o.type=='MESH' and o.find_armature()==arm]
    labels = json.loads(arm['dot_layers']) if 'dot_layers' in arm else json.loads(Path(material).read_text())['parts']
    bones = arm.pose.bones

    def skin(turns):
        pose(arm, turns)
        X, T = surfaces(objects, labels)['body']
        return BVHTree.FromPolygons(X.tolist(), T.tolist(), all_triangles=True)

    def unit(x):
        return x/np.linalg.norm(x)

    def section(tree, name):
        # Shoot 128 spokes in the bisector plane. A star-shaped cross-section
        # gives the area of their radial polygon without including nearby limbs.
        b = bones[name]
        centre = np.asarray(b.head, float)
        axis = unit(unit(np.asarray(b.vector))+unit(np.asarray(b.parent.vector)))
        w = unit(np.cross(axis,[1.,0.,0.]))
        v = np.cross(axis, w)
        a = np.arange(128)[:,None]*2*math.pi/128
        spokes = np.sin(a)*w+np.cos(a)*v
        distance = np.asarray([tree.ray_cast(centre.tolist(), d.tolist(), b.length*.45)[3]
                               for d in spokes], float)
        if not np.isfinite(distance).all():
            raise AssertionError(f'{name} open or centre outside the body. Missing {np.isnan(distance).sum()} spokes.')
        return float(.5*np.sin(2*math.pi/128)*(distance @ np.roll(distance, 1)))

    def seat(tree):
        # Project three rear rays at each of twelve hip levels. Compare the
        # centre with its immediate neighbours in rest and both running poses.
        mid = np.asarray(bones['hips'].head)
        radius = abs(bones['thighL'].head.x-bones['thighR'].head.x)*.5
        depths = []
        for dz in np.linspace(-.35,.45,12):
            row = [tree.ray_cast((mid+[dx*radius,.6,dz*radius]).tolist(),(0.,-1.,0.))[3]
                   for dx in [-.4,0.,.4]]
            depths.append((row[1]-(row[0]+row[2])*.5)*1000 if None not in row else np.nan)
        return np.array(depths)

    rest = skin({})
    rest_gap = seat(rest)
    assert np.isfinite(rest_gap).all(), 'Incomplete seat in rest mesh'
    bends = {'farmL': ('X', -90), 'farmR': ('X', -90),
             'shinL': ('X', 90), 'shinR': ('X', 90)}
    original = {name: section(rest, name) for name in bends}
    bent = skin(bends)
    ratios = {name: round(section(bent,name)/original[name],4) for name in bends}
    print('Joint area retained at 90 degrees:', ratios, flush=True)
    gaps = {}
    for name in ['run_left', 'run_right']:
        d = seat(skin(POSES[name]))
        assert np.isfinite(d).all(), f'New gap in {name}'
        gaps[name] = round(float(np.max(d-rest_gap)),2)
    print('Max additional centre recess in mm:', gaps, flush=True)
    assert min(ratios.values())>=.8, ratios
    assert max(gaps.values())<=15., gaps


if __name__=='__main__':
    if 'bpy' in sys.modules:
        evaluate(*sys.argv[sys.argv.index('--')+1:])
    else:
        subprocess.run([dotsculpt.blender(), '-b', '--factory-startup', '--python-exit-code', '1',
                        '--python', str(Path(__file__).resolve()), '--', *sys.argv[1:]], check=True,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
