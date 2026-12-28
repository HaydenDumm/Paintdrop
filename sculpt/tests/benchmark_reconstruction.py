"""Cold project benchmark, including start-up, reading the views and saving previews.
Run with Python 3.11+ and Blender 5.x. Only the separate scoring process uses truth.
"""
import argparse
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import dotsculpt


def trial(engine, folder, new, log):
    views = [ROOT/'demo'/('body_'+v+'.png') for v in ['front','side','back']]
    common = [sys.executable,engine/'dotsculpt.py',folder]
    runs = [['reconstruct',*views]] if new else [['new',*views],['dots','trace','apply'],['dots','clay']]
    start = time.perf_counter()
    for args in runs:
        subprocess.run(common+args,check=True,stdout=log,stderr=subprocess.STDOUT)
    elapsed = time.perf_counter()-start
    work = folder/'work'
    shutil.copyfile(work/('reconstruction.npz' if new else 'clay.npz'),work/'base.npz')
    subprocess.run([dotsculpt.blender(),'-b','--factory-startup','--python-exit-code','1',
                    '--python',ROOT/'tests'/'body_benchmark.py','--','score',folder],
                   check=True,stdout=log,stderr=subprocess.STDOUT)
    return dict(seconds=round(elapsed,3), **json.loads((folder/'distances.json').read_text()))


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('previous',type=Path,help='path to previous checkout')
    a.add_argument('output',type=Path,help='new output folder')
    a.add_argument('--repeat',type=int,default=3)
    a.add_argument('--previous-version', default='0.3.2')
    a.add_argument('--current-version', default='0.3.4')
    a.add_argument('--middle', type=Path, help='third checkout with dots reconstruct support')
    a.add_argument('--middle-version', default='0.3.3')
    a.add_argument('--legacy', action='store_true', help='older engine uses new + trace + clay')
    opts = a.parse_args()
    import re
    versions = [opts.previous_version,opts.current_version]
    if opts.middle:
        versions.append(opts.middle_version)
    if len(set(versions))!=len(versions) or not all(re.fullmatch(r'[a-zA-Z0-9_-][a-zA-Z0-9._-]*',v)
            for v in versions):
        a.error('give distinct version identifiers')
    if opts.repeat<1:
        a.error('repeat must be positive')
    out = opts.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    engines = {opts.previous_version:opts.previous.resolve()}
    if opts.middle:
        engines[opts.middle_version] = opts.middle.resolve()
    engines[opts.current_version] = ROOT
    result = {v:[] for v in engines}
    for k in range(opts.repeat):
        order = list(engines)
        start = k%len(order)
        for version in order[start:]+order[:start]:
            with tempfile.TemporaryDirectory(dir=out,ignore_cleanup_errors=True) as t:
                folder = Path(t)/'model'
                with (out/f'{version}-{k}.log').open('w') as log:
                    data = trial(engines[version],folder,version!=opts.previous_version or not opts.legacy,log)
                print(version,k+1,data['seconds'],data['mean_mm'],flush=True)
                result[version].append(data)
                if k==0:
                    for image in ['clay.png','reconstruction.png','recognition.png','projection.png','recognition.json','sheet.png','widths.json']:
                        src = folder/'work'/image
                        if src.exists():
                            (out/version).mkdir(exist_ok=True)
                            shutil.copyfile(src,out/version/image)
                (out/'results.json').write_text(json.dumps(result,indent=2))
    for v,items in result.items():
        print(v,'wall time median',statistics.median(q['seconds'] for q in items))


if __name__ == '__main__':
    main()
