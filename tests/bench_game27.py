"""Optional Blender background benchmark. Run with --factory-startup -b -P tests/bench_game27.py."""
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).parent))
import boot26
import bpy
import numpy as np
from bench_paint27 import H   # Builds and paints 220 locks on a generated head.
from paintdrop import core26, hair26, studio26

path = Path(boot26.home.name)/'game.glb'
start = perf_counter()
stage, reports = studio26.run(dict(op='hair_game', head=H.name, file=str(path)))
r, preview = reports[0], perf_counter()-start
assert r['locks']==220 and r['before']>26000>=r['triangles'], r
assert 0<r['swing_bones']<=64 and r['chains']+r['shared_chains']==220, r
job = core26._jobs[core26.finish(stage, 'Full export')['job']]
assert core26.apply(job)['state']=='applied'
saved = perf_counter()-start
assert bpy.ops.import_scene.gltf(filepath=str(path))=={'FINISHED'}
o, = [o for o in bpy.context.selected_objects if o.type=='MESH']
rig = hair26.rig_of(o)
assert len(core26.triangles(o))==r['triangles']
assert len(rig.data.bones)==r['swing_bones']+1 and 'head' in rig.data.bones
assert len(o.data.materials)==1 and len(o.data.uv_layers)==1
weights = np.zeros(len(o.vertex_groups))
for v in o.data.vertices:
    assert abs(sum(g.weight for g in v.groups)-1)<.001
    for g in v.groups:
        weights[g.group] += g.weight
assert weights.min()>0
print('PASS 220 locks into a game', r, flush=True)
print('PASS %.3fs preview, %.3fs through save, %.3fs through reimport and checks, %.2f MB'%(
    preview, saved, perf_counter()-start, path.stat().st_size/1e6), flush=True)
