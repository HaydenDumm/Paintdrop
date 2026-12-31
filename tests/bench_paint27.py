"""Run under factory-startup Blender, never on an artist's file."""
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0, str(Path(__file__).parent))
import boot26
import bpy
import numpy as np
import shapes26
from paintdrop import hair26, hair27, core26, strand26
from mathutils import Matrix

H = shapes26.head('Sample')['head']
s = core26.Stage()
hair = hair26.studio(dict(head=H.name), s)
scalp = hair.scalp
for i in range(220):
    p, n = scalp.at((i%22-10.5)/12, .08+.08*(i//22))
    lock = strand26.place(scalp.solid, p, n, hair26.options('side lock'), -scalp.up, scalp.flow(p, n))
    name, number = hair.new_name()
    hair.keep(name, lock, n=number, preset='side lock', keep_clear=[], material=None, cover=i<10)
hair.commit(s)
for do, undo in s.steps:
    do()
img = bpy.data.images.new('Reference', 512, 512)
x,y = np.meshgrid(*[np.linspace(-1, 1, 512)]*2)
a = np.ones((512, 512, 4), np.float32)
a[..., :3] = .5
a[x*x+y*y<.93, :3] = (.29,.15,.1)
a[...,0] += .045*np.sin(x*95+y*12)
a[x*x+(y+.45)**2<.05, :3] = (.9,.7,.58)
img.pixels.foreach_set(a.ravel())
refs = []
for vec in [scalp.face, -scalp.face, scalp.right, -scalp.right]:
    e = bpy.data.objects.new('Drawing', None)
    e.empty_display_type, e.empty_display_size, e.data = 'IMAGE', .36, img
    bpy.context.scene.collection.objects.link(e)
    m = np.eye(4)
    m[:3,0], m[:3,1], m[:3,2], m[:3,3] = np.cross(scalp.up,vec), scalp.up, vec, scalp.centre-vec*.3
    e.matrix_world = Matrix(m)
    refs.append(e.name)
bpy.context.view_layer.update()
for run in range(2):
    start = perf_counter()
    s = core26.Stage()
    report = hair27.paint_step(dict(head=H.name, pictures=refs), s)
    elapsed = perf_counter()-start
    assert report['own_brushwork']>=180, 'The face swatch swallowed the brown hair'
    assert report['strips']==60 and report['calm_rows']>=10, report
    for do, undo in s.steps:
        do()
    bpy.context.view_layer.update()
    print('PASS paint', run, report, 'prepare %.3fs, including apply %.3fs'%(elapsed, perf_counter()-start), flush=True)

from paintdrop import check27
start = perf_counter()
check = check27.hair_check(dict(head=H.name, pictures=refs, hair=['#4a261a']), core26.Stage())
print('PASS 220 locks, all views %.3fs'%(perf_counter()-start),check['overlap_percent'],flush=True)
