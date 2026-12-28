"""Repeatable body-only ablation on the supplied photographs, independent of engine revision.
python tests/body_benchmark.py /path/to/dotsculpt /empty/output [--seeds 0 17 41 83] [--full]
Only the measuring subprocess reads truth.npz. Never writes in either source tree.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve()
DEMO = HERE.parents[1] / 'demo'


def specimen(seed):
    d = json.loads((DEMO / 'dots.json').read_text(encoding='utf-8'))
    d['pictures'] = {k: 'body_' + k + '.png' for k in ('front', 'side', 'back')}
    d['parts'] = [p for p in d['parts'] if p['group'] in ('body', 'hands')]
    for key in ('inventory', 'order', 'voxel'):
        d.pop(key, None)
    if seed:
        rng = random.Random(seed)
        # A shaky trace. Keep the station heights and the joint endpoints exact.
        for p in d['parts']:
            if p['name'] not in ('torso', 'arm', 'leg'):
                continue
            rings = 'rings' in p
            for row in p['rings' if rings else 'dots'][1:-1]:
                for j in ([1, 2, 3, 4] if rings else [0, 2, 3, 4]):
                    row[j] += round(max(-8, min(8, rng.gauss(0, 4))), 2)
    return d


def measure(folder):
    import numpy as np
    from mathutils.bvhtree import BVHTree
    z = np.load(folder / 'work' / 'base.npz', allow_pickle=True)
    ref = np.load(DEMO / 'truth.npz', allow_pickle=True)
    x, t = z['X'], z['T']
    tree = BVHTree.FromPolygons(x.tolist(), t.tolist(), all_triangles=True)
    parts = ref['names'][ref['part']]
    body = np.isin(parts, ['body.arm', 'body.shirt', 'body.tights', 'body.head'])
    pts = ref['points'][body].astype(float)
    # Same translation-only alignment as inside.py. No scale or joint fitting.
    delta = np.zeros(3)
    for i in range(12):
        q = pts[::7] + delta
        shifts = np.array([tree.find_nearest(v)[0] for v in q.tolist()]) - q
        shifts = shifts[np.linalg.norm(shifts, axis=1) < .03]
        delta += np.median(shifts, axis=0) if i < 6 else shifts.mean(axis=0)
    errors = np.array([tree.find_nearest(v)[3] for v in (pts + delta).tolist()]) * 1000
    out = dict(triangles=len(t), samples=len(pts), mean_mm=float(errors.mean()),
               p95_mm=float(np.percentile(errors, 95)), shift_mm=(delta * 1000).tolist(),
               by_part_mm={str(k): float(errors[parts[body] == k].mean()) for k in np.unique(parts[body])})
    (folder / 'distances.json').write_text(json.dumps(out, indent=2), encoding='utf-8')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('engine', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--seeds', nargs='+', type=int, default=[0, 17, 41, 83])
    cli.add_argument('--full', action='store_true')
    args = cli.parse_args()
    root, dst = args.engine.resolve(), args.output.resolve()
    sys.path.insert(0, str(root))
    import dotsculpt
    for seed in args.seeds:
        folder = dst / str(seed)
        folder.mkdir(exist_ok=False, parents=True)
        spec = specimen(seed)
        for img in spec['pictures'].values():
            shutil.copyfile(DEMO / img, folder / img)
        raw = json.dumps(spec, indent=2).encode()
        (folder / 'dots.json').write_bytes(raw)
        result = dict(seed=seed, sha256=hashlib.sha256(raw).hexdigest(), full=args.full)
        for stage in ('canvas', 'build'):
            cmd = [sys.executable, str(root / 'dotsculpt.py'), str(folder), 'dots', stage]
            if stage == 'build' and not args.full:
                cmd.append('quick')
            start = time.perf_counter()
            with (folder / (stage + '.log')).open('w') as log:
                subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
            result[stage + '_s'] = round(time.perf_counter() - start, 2)
        if (folder / 'dots.json').read_bytes() != raw:
            raise RuntimeError('Build edited the source dots')
        subprocess.run([dotsculpt.blender(), '-b', '--factory-startup', '--python-exit-code', '1',
                        '--python', str(HERE), '--', 'score', str(folder)], check=True)
        result.update(json.loads((folder / 'distances.json').read_text()))
        (folder / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(result, flush=True)


if __name__ == '__main__':
    if sys.argv[-2:-1] == ['score']:
        measure(Path(sys.argv[-1]))
    else:
        main()
