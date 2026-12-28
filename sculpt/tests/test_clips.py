"""Run with Python, optionally add a rigged demo directory for integration checks."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
import dotsculpt as ds


def inside():
    import numpy as np
    sys.path.insert(0, ds.ENGINE)
    from clips import summary, lift_small
    from poses import POSES
    from sizes import compare
    from contacts import Surface, measure

    def box(w, h, z0, z1):
        x = np.array([[a*w,b*h,c] for c in (z0, z1)
                      for a,b in [(-1,-1),(1,-1),(1,1),(-1,1)]])
        t = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],
                      [0,1,5],[0,5,4],[1,2,6],[1,6,5],
                      [2,3,7],[2,7,6],[3,0,4],[3,4,7]])
        return x, t

    belt = box(.08, .06, -.010, .010)
    inside = box(.02, .02, .005, .030)
    clear = box(.02, .02, .011, .036)
    def check(block, **kw):
        return measure(Surface('belt', *belt), Surface('buckle', *block), **kw)[0]
    m = check(inside)
    assert m['status']=='clips' and abs(m['depth_mm']-5)<.5, m
    assert check(clear) is None
    assert check(inside, allowed=True)['status']=='touches'
    assert check(inside, allowance=5.)['status']=='touches'
    print('PASS    5 mm penetration, 1 mm clearance, allowed contacts')

    doc = dict(height=2., parts=[dict(name='strap', group='belt'),
                                  dict(name='tab', group='buckle', on='strap', thick=3.)])
    crossing = dict(belt=belt,buckle=inside)
    report = summary({'rest': crossing, 'raised': crossing}, doc)
    assert report['groups_at_rest']['belt']=='touches'
    assert not report['poses']['raised']
    doc['parts'][1]['thick'] = 1.
    assert summary({'rest': crossing}, doc)['pairs_to_check']==1
    doc['touch'] = [['strap','tab']]
    assert not summary({'rest': crossing}, doc)['pairs_to_check']
    doc.pop('touch')
    report = summary({'rest': dict(belt=belt, buckle=clear), 'raised': crossing}, doc)
    assert report['groups_at_rest']['belt']=='clear' and len(report['poses']['raised']) == 1
    assert len(POSES)==7
    print('PASS    thick as canvas units, touch aliases, rest subtraction, seven poses')

    # A cloth panel with a small local dip. Its outside faces +Z.
    def plane(dip):
        grid = 15
        x, y = np.meshgrid(*[np.linspace(-.03, .03, grid)]*2)
        z = .5+.002-dip*np.exp(-(x*x+y*y)/.00011)
        v = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
        f = []
        for j in range(grid-1):
            for i in range(grid-1):
                k = i+j*grid
                f.extend([[k,k+1,k+grid],[k+1,k+1+grid,k+grid]])
        return v, np.array(f)
    a, t = plane(0.)
    a[:, 2] = .5
    b, _ = plane(.005)
    before = measure(Surface('body', a,t), Surface('cloth', b,t), exposed=True)[0]
    assert before['status']=='clips', before
    def lift(v):
        p = np.vstack([a,v])*[1000,1000,-1000]+[0,0,1000]
        q = lift_small(p, np.vstack([t,t+len(a)]),
                       np.repeat([0,1],len(t)), ['body','cloth'],
                       [dict(group='cloth', name='top', kind='strap')], dict(height=1.))
        assert np.array_equal(p[:len(a)], q[:len(a)])
        return (q[len(a):]-[0,0,1000])*[.001,.001,-.001]
    c = lift(b)
    distance = np.linalg.norm(c-b, axis=1).max()
    assert .0001 < distance < .006, distance
    after = measure(Surface('body', a,t), Surface('cloth', c,t), exposed=True)[0]
    assert after is None or before['depth_mm']>after['depth_mm']
    print('PASS    skin breakthrough, bounded cloth lift, untouched skin')

    # Front is -Y, canvas goes down from the crown. Each unit is 2 mm.
    parts = [dict(kind='plate',name='tab',group='buckle',
                  dots=[[-10,985],[10,985],[10,997.5],[-10,997.5]])]
    d = compare(parts,2.,inside[0],inside[1], np.zeros(len(inside[1]), int), ['tab','gem'])
    assert d['inventory']['tab']['status']=='ok' and d['inventory']['gem']['status']=='missing'
    assert d['parts'][0]['visible']['height']==25.
    parts[0]['dots'][0][0] = -22.
    d = compare(parts,2.,inside[0],inside[1], np.zeros(len(inside[1]), int), ['tab'])
    assert d['inventory']['tab']['status']=='check'
    print('PASS    true dimensions, position, size warning and missing inventory')


def integration(folder):
    # The demo has known layer intersections. Check the geometry itself, not a baked report.
    stage = ds.Runner(str(folder))
    stage.stage('dots', 'sizes')
    stage.stage('clips')
    data = json.loads((Path(stage.work)/'sizes.json').read_text(encoding='utf-8'))
    assert len(data['inventory'])==14 and all(q['parts'] for q in data['inventory'].values())
    data = json.loads((Path(stage.work)/'clips.json').read_text(encoding='utf-8'))
    assert len(data['poses'])==7
    assert any(set(r['pair'])=={'body','trousers'} and r['status']=='clips'
               for r in data['poses']['leg_80']), 'Leg lift failed to reveal skin through trousers'
    assert any(set(r['pair'])=={'scarf','jacket'} and r['status']=='clips'
               for rows in data['poses'].values() for r in rows), 'Jacket/scarf contact not found'
    assert (Path(stage.work)/'clips.png').is_file()
    print('PASS    fourteen demo entries, seven evaluated poses, trousers and scarf clips')


if __name__=='__main__':
    if 'bpy' in sys.modules:
        inside()
    else:
        subprocess.run([ds.blender(), '-b', '--factory-startup', '--python-exit-code', '1',
                        '--python', str(Path(__file__).resolve())], check=True,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        if len(sys.argv)>1:
            integration(Path(sys.argv[1]))
