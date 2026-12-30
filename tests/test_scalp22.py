"""Run with blender -b --factory-startup --python-exit-code 1 -P tests/test_scalp22.py."""
import importlib
import json
import math
from pathlib import Path
import sys
import types

import bpy
import numpy as np


def suite():
    module = types.ModuleType('pd_scalp_test')
    module.__path__ = [str(Path(__file__).resolve().parents[1]/'paintdrop')]
    sys.modules[module.__name__] = module
    tool = importlib.import_module(module.__name__+'.scalp22')

    def make(name, v, f, at=(0, 0, 0)):
        me = bpy.data.meshes.new(name)
        me.from_pydata([tuple(p) for p in v], [], f)
        me.update()
        o = bpy.data.objects.new(name, me)
        o.location = at
        bpy.context.scene.collection.objects.link(o)
        bpy.context.view_layer.update()
        return o

    def skull(d):
        return np.array([.075, .09, .12])*d/np.linalg.norm(d)

    n, m = 40, 30
    v, f = [], []
    for i in range(m+1):
        for j in range(n):
            a, b = math.pi*(.0005+.999*i/m), math.tau*j/n
            v.append(skull(np.array([math.sin(a)*math.sin(b), math.sin(a)*math.cos(b), math.cos(a)])))
    f = [(i*n+j, (i+1)*n+j, (i+1)*n+(j+1) % n, i*n+(j+1) % n) for i in range(m) for j in range(n)]
    offset = (1.3, .4, 1.5)
    head = make('Head', v, f, offset)
    head.vertex_groups.new(name='head').add(range(len(v)), 1., 'REPLACE')
    head.shape_key_add(name='Basis')
    rig = bpy.data.objects.new('Rig', bpy.data.armatures.new('Rig'))
    bpy.context.scene.collection.objects.link(rig)
    head.parent = rig
    head.modifiers.new('Armature', 'ARMATURE').object = rig

    def strands(gaps, root=0.):
        """Fringe locks along the forehead, six-sided rings and a point."""
        V, F = [], []
        for k, g in enumerate(gaps):
            turn, base, rows = (k-(len(gaps)-1)/2)*.28, len(V), 9
            for i in range(rows+1):
                t = i/rows
                p = .30+1.05*t
                d = np.array([math.sin(p)*math.sin(turn), math.sin(p)*math.cos(turn), math.cos(p)])
                c = skull(d)
                nn = d/np.linalg.norm(d)
                c = c+nn*(root+(g-root)*min(1, t*3)+.003)
                side = np.array([math.cos(turn), -math.sin(turn), 0.])
                if i == rows:
                    V.append(c)
                    break
                w = .011*(1-.8*t)
                for s in range(6):
                    a = math.tau*s/6
                    V.append(c+side*w*math.cos(a)+nn*.003*math.sin(a))
            for i in range(rows-1):
                for s in range(6):
                    q = base+i*6
                    F.append((q+s, q+(s+1) % 6, q+6+(s+1) % 6, q+6+s))
            q = base+(rows-1)*6
            F += [(q+s, q+(s+1) % 6, q+6) for s in range(6)]+[tuple(range(base+5, base-1, -1))]
        return V, F

    def fit(hair, mode, **more):
        r = tool.run('hair_fit', dict(head='Head', hair=hair.name, forward='+Y', mode=mode, **more))
        json.dumps(r, allow_nan=False)
        return r

    # 1. A floating fringe comes down, layers keep their order, edges stay smooth.
    gaps = [.018, .024, .019, .025, .018, .023, .019]
    hair = make('Fringe', *strands(gaps), offset)
    hair.shape_key_add(name='Basis')
    hair.shape_key_add(name='wind').data[0].co.z += .01
    old = tool.world(hair)
    pin_at = old[3*(9*6+1)+4*6+1]
    pin = make('Pin', [pin_at-offset+np.array(p)*.004 for p in ((-1, .3, 0), (1, .3, 0), (0, .3, 1), (0, .3, -1), (0, .6, 0),
               (.5, .3, .5), (-.5, .3, .5), (.5, .3, -.5), (-.5, .3, -.5))], [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4)], offset)
    r = fit(hair, 'fringe', follow=['Pin'])
    print('fringe', r)
    assert r['fringe_mm']['before']['median'] > 15 and r['fringe_mm']['after']['median'] < 8
    assert r['changed'] == 7 and r['jagged_deg']['after'] < r['jagged_deg']['before']+4
    new = tool.world(hair)
    H = tool.Head(dict(head='Head', forward='+Y'))
    size = 9*6+1
    sd = H.near(new)[2].reshape(7, size)
    assert sd[:, 6:].min() > -.0005, sd.min()
    mid = sd[:, 24:36].mean(1)
    assert min(mid[1], mid[3]) > max(mid[0], mid[2], mid[4]), mid
    keys = hair.data.shape_keys.key_blocks
    assert abs((keys['wind'].data[0].co-keys['Basis'].data[0].co).z-.01) < 1e-6
    assert r['follow'][0]['moved_mm'] > 5 and abs(r['follow'][0]['gap_mm']) < 4
    # 2. A second pass leaves it alone.
    assert fit(hair, 'fringe')['max_move_mm'] < 1.5

    # 3. Roots in the air come down, tips stay.
    loose = make('Loose', *strands([.012, .012, .012], .012), offset)
    old = tool.world(loose)
    r = fit(loose, 'roots')
    print('roots', r)
    new = tool.world(loose)
    assert r['floating'] == {'before': 3, 'after': 0}
    assert H.near(new.reshape(3, size, 3)[:, :6].reshape(-1, 3))[2].min() < .0005
    assert np.linalg.norm(new-old, axis=1).reshape(3, size)[:, -1].max() < .001

    # 4. Hair in the face and through a part comes out again.
    deep = make('Deep', *strands([-.006, .004, .004]), offset)
    r = fit(deep, 'clear')
    print('clear', r)
    assert r['changed'] >= 1 and H.near(tool.world(deep))[2].reshape(3, size)[0, 24:].min() > -.0008

    # 5. New hair: every root ring inside the skin, nothing afloat, closed locks.
    guides = [{'points': [[u, .9], [u*1.1, .75], [u*1.2, .6]], 'width_mm': 18, 'depth_mm': 5, 'lift_mm': 2} for u in (-.2, 0, .2)]
    for spec, count in ((dict(guides=guides, triangles=600), 3), (dict(parting=[[0, .95], [0, 1.], [1, .9]], locks=40, triangles=6000), None)):
        r = tool.run('hair_root', dict(head='Head', forward='+Y', name='Grown', **spec))
        print('root', r)
        json.dumps(r, allow_nan=False)
        o = bpy.data.objects[r['created'][0]]
        assert r['triangles'] <= spec['triangles'] and (count is None or r['locks'] == count)
        assert -1.2 < r['root_mm']['lowest'] <= r['root_mm']['highest'] < -.2 and r['under_skin'] == 0
        assert o.parent == rig and o.modifiers[0].object == rig and o.vertex_groups[0].name == 'head'
        edges = {}
        for p in o.data.polygons:
            for e in p.edge_keys:
                edges[e] = edges.get(e, 0)+1
        assert set(edges.values()) == {2}
        p = o.data.polygons[2]
        w = tool.world(o)
        c = w[:r['rows']*r['sides']+1].mean(0)
        out = sum((np.dot(np.array(q.normal), w[list(q.vertices)].mean(0)-c) > 0) for q in list(o.data.polygons)[:40])
        assert out > 24, out
        assert len(o.data.uv_layers) == 1 and all(-1e-5 <= x <= 1.00001 for l in o.data.uv_layers[0].data for x in l.uv)
    for bad, text in ((dict(head='No'), 'head mesh'), (dict(head='Head', mode='x', hair='Grown'), 'fringe, roots or clear'), (dict(head='Head'), 'hair mesh')):
        try:
            tool.run('hair_fit', bad)
        except ValueError as e:
            assert text in str(e)
        else:
            raise AssertionError(text)
    print('PASS scalp22')


suite()
