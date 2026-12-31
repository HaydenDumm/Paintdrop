import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent)); import boot26
import json
import time

import numpy as np
from paintdrop import core26, strand26 as S
import shapes26

made = shapes26.head('Test')
stage = core26.Stage()
head = made['head']
v, t = stage.world(head), core26.triangles(head)
tree = stage.tree(head)
cube = np.array([[x, y, z] for x in (-.2, .2) for y in (-.06, .08) for z in (-.5, -.02)])+[0, 0, v[:, 2].min()]
box = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
col = S.Collider([(v, t), (cube, box)])
middle = (v.min(0)+v.max(0))/2


def root(x, y, z):
    d = np.array([x, y, z], float)/np.linalg.norm([x, y, z])
    p, n, _, _ = tree.ray_cast((middle+d*.5).tolist(), (-d).tolist())
    return np.array(p), np.array(n)


def length(x):
    return np.linalg.norm(np.diff(x, axis=0), axis=1)


def speeds(l, c, n, **kw):
    return np.array([S.step(l, c, **kw) for _ in range(n)])


# the grid against the exact surface
rng = np.random.default_rng(1)
p = v[rng.integers(0, len(v), 1500)]+rng.normal(0, .003, (1500, 3))
near = np.abs(core26.gaps(p, tree))
off = np.abs(np.abs(col.distance(p)[0])-near)
assert np.percentile(off, 95)<.0006, np.percentile(off, 95)
q = col.push(p[:200], .002)
assert core26.gaps(q, tree).min()>.0012
start = time.perf_counter(); S.Collider([(v, t), (cube, box)]); again = time.perf_counter()-start
assert again<.1
print('PASS grid: 95%% of the distances within %.2f mm, a second collider in %.0f ms'%(np.percentile(off, 95)*1000, again*1000))

# every preset rests on the head, keeps its length and gives a clean mesh
import bpy
locks = []
for name, where, way in (('bangs', (.2, -.8, 1.1), (.1, -1, 0)), ('side lock', (.9, -.4, .7), (.3, -.3, -1)), ('back sheet', (0, .9, .5), None), ('ponytail', (0, .6, 1), (0, 1, 0)),
                         ('braid', (-.9, -.3, .5), None), ('flyaway', (.1, -.3, 1.2), (1, -1, 0))):
    l = S.place(col, *root(*where), S.PRESETS[name], direction=way)
    want = l.settings['length']
    assert abs(length(l.x).sum()/want-1)<.005
    S.settle(l, col)
    assert speeds(l, col, 30)[-1]<2e-4, name
    assert np.abs(length(l.x)/(want/(len(l.x)-1))-1).max()<.005
    deep = core26.gaps(l.x[1:], tree).min()
    assert deep>-.0002, (name, deep)
    b = S.build(l, col)
    m = bpy.data.meshes.new(name)
    m.from_pydata(b['verts'].tolist(), [], b['faces'].tolist())
    assert not m.validate() and len(m.loops)==len(b['uvs']) and np.isfinite(b['verts']).all()
    edges = np.sort(np.stack([b['faces'], np.roll(b['faces'], -1, 1)], -1).reshape(-1, 2), 1)
    assert (np.unique(edges, axis=0, return_counts=True)[1]==2).all(), 'the skin is closed'
    a = b['verts'][b['faces']]
    volume = np.einsum('ij,ij->i', a[:, 0], np.cross(a[:, 1], a[:, 2])).sum()+np.einsum('ij,ij->i', a[:, 0], np.cross(a[:, 2], a[:, 3])).sum()
    assert volume>0, 'faces look outwards'
    free = b['along']*want>.02
    assert core26.gaps(b['verts'][free], tree).min()>-.0006, (name, core26.gaps(b['verts'][free], tree).min())
    assert b['uvs'].min()>=0 and b['uvs'].max()<=1.0001 and len(b['along'])==len(b['verts'])
    locks.append(l)
    print('PASS %s: deepest point %.2f mm outside, %d triangles'%(name, deep*1000, len(b['tris'])))

# extreme settings
worst = 0
for i in range(24):
    s = dict(stiffness=[0, 1][i%2], weight=[0, 1, 50][i%3], lift=[0, 1][i//2%2], length=[.01, .6][i//4%2], width=[.001, .12][i//8%2], thickness=[.0005, .05][i%2], curl=i%2, wave=i//2%2, twist=i//3%2*2, clump=1, points=[4, 60][i//2%2], sides=[3, 14][i%2], tip=[0, 1][i%2], taper=[0, 1][i//2%2])
    l = S.place(col, *root(.3, -.8, .9), s)
    for k in range(40):
        S.step(l, col, wind=(rng.normal(0, 30), rng.normal(0, 30), 0), gravity=[9.81, 0, 90][i%3])
    b = S.build(l, col)
    assert np.isfinite(l.x).all() and np.isfinite(b['verts']).all()
    worst = max(worst, abs(length(l.x).sum()/s['length']-1))
assert worst<.005
print('PASS extremes: 24 settings, no broken number, lengths within %.4f %%'%(worst*100))

# stiffness orders the sag, wind moves and it comes back
sag = []
for k in (0, .3, .6, .9, 1):
    l = S.place(S.Collider(), [0, 0, 0], [0, 0, 1], dict(stiffness=k, length=.2, lift=1), direction=(1, 0, 0))
    S.settle(l, S.Collider(), 4)
    sag.append(np.linalg.norm(l.x-l.guide, axis=1).max())
assert all(a>=b-1e-6 for a, b in zip(sag, sag[1:])) and sag[-1]<.0005, sag
l = locks[1]
rest = l.x.copy()
speeds(l, col, 60, wind=(6, 0, 0)); blown = np.linalg.norm(l.x-rest, axis=1).max()
last = speeds(l, col, 300)[-1]
back = np.linalg.norm(l.x-rest, axis=1).max()
assert blown>.004 and last<2e-4 and back<.003, (blown, last, back)
print('PASS motion: sag %s mm for stiffness 0 to 1, wind moves %.0f mm, back within %.1f mm'%([round(float(x)*1000, 1) for x in sag], blown*1000, back*1000))

# grab, pin, frozen locks, saving
l = S.Lock.from_dict(json.loads(json.dumps(locks[1].to_dict())))
assert np.abs(l.x-locks[1].x).max()<=6e-6 and l.settings==locks[1].settings
target = l.x[14]+[.02, -.03, .02]
S.grab(l, 14, target)
assert np.linalg.norm(l.x[14]-target)<2e-4, np.linalg.norm(l.x[14]-target)
assert np.abs(length(l.guide)/length(locks[1].guide)-1).max()<.005
S.settle(l, col)
stay = np.linalg.norm(l.x[14]-target)
assert stay<.012, stay
l.pins[20] = l.x[20]+[.01, 0, .01]
S.settle(l, col)
assert np.linalg.norm(l.x[20]-l.pins[20])<.0005, np.linalg.norm(l.x[20]-l.pins[20])
under = S.place(col, *root(.2, -.8, 1.1), S.PRESETS['bangs'], direction=(0, -1, 0)); S.settle(under, col); under.frozen = True
both = S.Collider([(v, t), (cube, box)], [under])
over = S.place(both, *root(.2, -.72, 1.2), S.PRESETS['bangs'], direction=(0, -1, 0)); S.settle(over, both)
e = np.linalg.norm(over.x[8:, None]-under.x[None], axis=2).min()
assert S.step(under, both)==0 and e>.003, e
print('PASS handling: grabbed point stays within %.1f mm, pin holds, a lock lies %.1f mm over another'%(stay*1000, e*1000))

# bake
b = S.bake(locks, col)
assert b['lock'].max()==len(locks)-1 and len(b['weights'])==len(b['verts']) and np.abs(b['weights'].sum(1)-1).max()<1e-9
assert b['bone_ids'].max()<len(b['bones']) and all(3<=sum(x['lock']==i for x in b['bones'])<=5 for i in range(len(locks)))
less = S.bake(locks, col, 2000)
assert less['tris']<=2000 and not less['over'] and less['uvs'].max()<=1
print('PASS bake: %d triangles, %d with a budget of 2000, %d bones'%(b['tris'], less['tris'], len(b['bones'])))

# speed with 20 frozen locks
full = S.Collider([(v, t), (cube, box)], [S.Lock(k.root, k.normal, k.guide, k.x+[0, 0, .002*i], k.settings) for i in range(4) for k in locks[:5]])
l = S.place(full, *root(.5, -.7, .9), S.PRESETS['side lock'])
took = []
for i in range(150):
    start = time.perf_counter(); S.step(l, full); took.append(time.perf_counter()-start)
print('PASS speed: %.2f ms a step in the middle, %.2f ms at worst of 95%%'%(np.median(took)*1000, np.percentile(took, 95)*1000))
assert np.median(took)<.016
