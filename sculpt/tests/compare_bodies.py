"""Compare two sets of body_benchmark.py outputs. Run with Blender's Python and NumPy.
python tests/compare_bodies.py old-engine old-results new-engine new-results
"""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np


def landmarks(engine, src):
    """Isolate the depth interpolator before voxelization or outline fitting."""
    path = engine / 'skills/game-ready-character/scripts/dotkit.py'
    spec = importlib.util.spec_from_file_location('dotkit', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    p = next(p for p in src['parts'] if p['name'] == 'head')
    q = np.array(p['points'] + [[-x,y,z] for x,y,z in p['points'] if abs(x)>1])
    y, l, r, f, b, s = module.ring_table(p)
    L, R, A, B, e = (module.curve(y, w, q[:,1]).astype(float) for w in (l, r, f, b, s))
    u = abs((q[:,0]-(L+R)*.5)/((R-L)*.5))
    ok = (u < .985) & (q[:,1] > y[0]) & (q[:,1] < y[-1])
    v = q[ok,2] - ((A+B)*.5 - (B-A)*.5 * (1-u**e)**(1/e))[ok]
    t = q[ok,:2]
    err = np.abs(module.bump(t, v, *t.T)-v) * src['height']
    return dict(count=len(err), mean_mm=float(err.mean()), p95_mm=float(np.percentile(err,95)))


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def compare(old, new, seeds):
    clean = read(old / '0/dots.json')
    targets = {p['name']: p for p in clean['parts']}
    results = []
    for seed in seeds:
        a, b = (read(folder / str(seed) / 'result.json') for folder in (old, new))
        if (a['sha256'], a['full'], a['samples']) != (b['sha256'], b['full'], b['samples']):
            raise ValueError(f'Mismatched inputs for seed {seed}')
        changes = read(new / str(seed) / 'work/mold.json')['changes']
        # Only count perturbed coordinates. Exclude fixed vertical station heights.
        # The former pipeline ended the control step immediately after snapping.
        residual = {k: [] for k in ('trace', 'snapped', 'molded')}
        for change in changes:
            if change['part'] not in ('leg', 'arm', 'torso'):
                continue
            p = targets[change['part']]
            goal = p.get('rings', p.get('dots'))[change['index']]
            cols = [1,2,3,4] if 'rings' in p else [0,2,3,4]
            for key in residual:
                residual[key].extend(abs(goal[j]-change[key][j])*clean['height'] for j in cols)
        controls = {key: float(np.mean(v)) if v else None for key,v in residual.items()}
        results.append(dict(seed=seed, before=a, after=b, adjusted_coordinates=len(residual['trace']),
                            adjusted_coordinate_mae_mm=controls))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('old_engine', 'old', 'new_engine', 'new'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 17, 41, 83])
    args = parser.parse_args()
    data = compare(args.old, args.new, args.seeds)
    reference = read(args.old / '0/dots.json')
    print(json.dumps(dict(depth_landmarks=dict(before=landmarks(args.old_engine, reference),
                                               after=landmarks(args.new_engine, reference)),
                          body_cases=data), indent=2))
