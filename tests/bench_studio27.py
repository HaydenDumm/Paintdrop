"""Rebuild a full set of live lock meshes and move a single slider on a synthetic head."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
if __name__=='__main__':
    import boot26
import time
import bpy
import numpy as np
import shapes26
from paintdrop import core26, hair26, strand26


def populate(head):
    hair = hair26.Hair(core26.Stage(), head)
    s = hair.scalp
    for u in np.linspace(-.95, .95, 20):
        for v in np.linspace(.01, .99, 11):
            if len(hair.rows)>=220:
                break
            p, n = s.at(u, v)
            preset = 'side lock' if abs(u)>.6 else 'bangs' if v<.3 else 'back sheet'
            lock = strand26.place(s.solid, p, n, hair26.options(preset), -s.up, s.flow(p, n))
            name, number = hair.new_name()
            hair.keep(name, lock, n=number, preset=preset, keep_clear=[], material=None)
    hair26.save(hair)
    bpy.context.view_layer.update()
    return hair


if __name__=='__main__':
    hair26.register()
    head = shapes26.head('Bench')['head']
    hair = populate(head)
    name = next(iter(hair.rows))
    hair26.show(name)
    o = bpy.data.objects[name]
    rebuild = []
    for _ in range(3):
        start = time.perf_counter()
        h = hair26.Hair(core26.Stage(), head)
        h.was = dict.fromkeys(h.rows)
        hair26.save(h)
        bpy.context.view_layer.update()
        rebuild.append(time.perf_counter()-start)
    print('PASS 220 locks rebuild incl update (s)', np.round(rebuild, 4), flush=True)
    for key in ('width', 'length'):
        base = getattr(o.pd26_hair, key)
        elapsed = []
        for i in range(11):
            start = time.perf_counter()
            setattr(o.pd26_hair, key, base*(1.01 if i%2 else .99))
            bpy.context.view_layer.update()
            elapsed.append(1000*(time.perf_counter()-start))
        print('PASS', key, 'slider (ms), first after rebuild %.2f, warm median %.2f, warm max %.2f'%(
            elapsed[0], np.median(elapsed[1:]), max(elapsed[1:])), flush=True)
    # Distinguish the first edit after a rebuild from opening an existing file
# with no live scalp cached. Keep the two timings visible independently.
hair26._shapes.clear()
start = time.perf_counter()
o.pd26_hair.width *= .97
bpy.context.view_layer.update()
print('PASS width after discarding live scalp (ms) %.2f'%(1000*(time.perf_counter()-start)), flush=True)
hair26.unregister()
