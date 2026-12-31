import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent)); import boot26
import bpy
import numpy as np
from paintdrop import core26, ear26
import shapes26

made = shapes26.head('Test', drop=.018, dense=1.6)
o, ring = made['head'], made['earrings']
keys = o.data.shape_keys.key_blocks
rel = {k.name: core26.read(k.data)-core26.read(keys[0].data) for k in keys}
start = core26.read(keys[0].data).copy()

stage = core26.Stage()
charts = ear26.find(stage, o)
assert set(charts)=={'l', 'r'}, charts.keys()
org, ax = core26.frame(o)
world = stage.world(o)
for k, c in charts.items():
    x = (world[c['ids']]-org)@ax.T
    assert (x[:, 0]*c['sign']>0).all() and len(c['ids'])==len(c['weight']) and 0<c['weight'].min() and c['weight'].max()<=1
    assert (c['axes'][2]@ax.T)[0]*c['sign']>.5, 'The chart looks outwards'
    assert (c['axes'][0]@ax.T)[1]<0 and (c['axes'][1]@ax.T)[2]>.5, 'u runs back, v runs up'
print('PASS both ears found', {k: [round(x) for x in c['size_mm']] for k, c in charts.items()})

hung = stage.world(ring)
row = ear26.ear(dict(head=o.name, earrings=ring.name), stage)
print(row)
for k in 'lr':
    assert row[k]['moved_mm']<=4.6 and row[k]['front_mm']<=.5, row[k]
    assert row[k]['crossings'][1]<=row[k]['crossings'][0], row[k]
    a, b = row['earrings'][k]['gap_mm']
    assert abs(a-b)<.05, row['earrings']
moved = stage.world(ring)-hung
for part in (moved[:len(moved)//2], moved[len(moved)//2:]):
    assert np.ptp(part, axis=0).max()<.002, 'An earring moves as one piece'
print('PASS relief, silhouette and earrings')

job = core26.finish(stage, 'Ears')
assert (core26.read(keys[0].data)==start).all(), 'Nothing changes before the artist agrees'
assert core26.dispatch(dict(action='apply', job=job['job'], confirmed=True))['state']=='applied'
worst = max(float(np.abs(core26.read(k.data)-core26.read(keys[0].data)-rel[k.name]).max()) for k in keys)
assert worst<1e-6, worst
assert core26.dispatch(dict(action='rollback', job=job['job']))['state']=='reverted'
assert np.abs(core26.read(keys[0].data)-start).max()<1e-7
print('PASS expressions keep their movement, rollback')

stage = core26.Stage()
only = ear26.ear(dict(head=o.name, side='l', strength=dict(rim=0, ridge=0, bowl=0, tragus=0, lobe=0)), stage)
assert set(only)=={'l'}
for bad in (dict(side='x'), dict(amount=2), dict(strength=dict(nose=1))):
    try:
        ear26.ear(dict(head=o.name, **bad), core26.Stage())
    except ValueError:
        continue
    raise AssertionError(bad)
stage = core26.Stage()
line = ear26.jaw(dict(head=o.name), stage)
print(line)
for k in 'lr':
    if isinstance(line[k], dict):
        assert line[k]['front_mm']<=.4 and line[k]['moved_mm']<=2.6 and line[k]['crossings'][1]<=line[k]['crossings'][0]
print('PASS options and jaw')
