"""Compare two local source snapshots, using only generated or bundled fixtures.

python tests/bench_draft28.py <blender-exe> <old-source.zip> <output-folder> [--reverse] [draft edit review]
"""
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter, sleep
import zipfile


HERE = Path(__file__).resolve()


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(a.tobytes())
    return h.hexdigest()


def draft(root, folder):
    """Use bundled body-only controls and views in Quick's untextured clay path."""
    import numpy as np
    source = root / 'sculpt'
    sys.path.insert(0, str(source/'tests'))
    sys.path.insert(0, str(source/'skills/game-ready-character/scripts'))
    import body_benchmark
    spec = body_benchmark.specimen(0)
    for img in spec['pictures'].values():
        shutil.copyfile(source/'demo'/img,folder/img)
    (folder/'dots.json').write_text(json.dumps(spec))
    work = folder/'work'
    work.mkdir()
    sys.argv[sys.argv.index('--')+1:] = [str(folder),str(work),'clay']
    import kit
    # The studio shot is outside the timing target and requires a GPU.
    class EndOfDraft(Exception):
        pass
    def stop(*args):
        raise EndOfDraft
    kit.studio = stop
    engine = source/'skills/game-ready-character/scripts/dots.py'
    def one():
        try:
            runpy.run_path(str(engine))
        except EndOfDraft:
            return
        raise RuntimeError('Clay stage failed')
    def check():
        with np.load(work/'clay.npz') as data:
            return dict(verts=len(data['X']),triangles=len(data['T']),
                        mesh=digest(data['X'],data['T']))
    return measure(one,check)


def measure(one,check):
    timing = []
    fixture = None
    for i in range(6):
        start = perf_counter()
        one()
        timing.append(round((perf_counter()-start)*1000,3))
        result = check()
        if fixture is None:
            fixture = result
        assert fixture == result, (fixture,result)
        print('MEASURE', i, timing[-1], result, flush=True)
    return dict(first_ms=timing[0], warm_ms=timing[1:],
                median_warm_ms=median(timing[1:]), **fixture)


def edit(root, folder, mode):
    """Time the same live brush on both versions, then 0.2.8 visual workflow."""
    import bpy
    import numpy as np
    sys.path.insert(0,str(root/'tests'))
    import boot26
    import shapes26
    from paintdrop import live,runner23
    head = shapes26.head('Speed')['head']
    bpy.context.view_layer.update()
    coords = lambda:live.array(head.data.vertices,'co',3)
    before = coords()
    mesh = digest(before,live.array(head.data.loops,'vertex_index',1,'i'))
    center = before[before[:,1].argmin()]
    step = dict(op='move',center=center.tolist(),radius=.015,offset=[0,.0004,0])
    ticket = {}
    def one():
        if mode=='edit':
            req = dict(action='live', object=head.name, confirmed=True,
                       design=dict(steps=[dict(op='inspect'),step,dict(op='validate')]))
            result = live.dispatch(req)
            deadline = perf_counter()+30
            while result['state']=='running':
                assert perf_counter() < deadline
                sleep(.001)
                result = live.dispatch(dict(action='status',job=result['job']))
        else:
            review = live.dispatch(dict(action='sculpt_review', object=head.name,
                design=dict(views=['front','side','three_quarter'],size=160,protect='front')))
            job = json.loads(review['note'])['job']
            finding = dict(region='nose',observed='Synthetic benchmark',cause='Depth test',
                           preserve='Front',check='Verify movement and undo')
            preview = live.dispatch(dict(action='sculpt_preview', job=job,
                design=dict(steps=[dict(step,lock='xz')],findings=[finding])))
            job = json.loads(preview['note'])['job']
            result = live.dispatch(dict(action='apply',job=job,confirmed=True,
                                   design=dict(verdict='Synthetic timing fixture only')))
        assert result['state']=='applied',result
        ticket['job'] = result['job']
    def check():
        after = coords()
        changed = int((before!=after).any(axis=1).sum())
        assert changed and np.array_equal(before[:,[0,2]],after[:,[0,2]])
        assert np.isclose(np.linalg.norm(after-before,axis=1).max(),.0004)
        undo = live.dispatch(dict(action='rollback',job=ticket['job'],confirmed=True))
        assert undo['state']=='reverted' and np.array_equal(before,coords())
        return dict(verts=len(before),changed=changed,mesh=mesh,result=digest(after))
    try:
        return measure(one,check)
    finally:
        live.close()
        for slot in list(runner23._slots):
            slot.stop()


def child():
    import bpy
    assert bpy.app.background
    root,output,mode = sys.argv[sys.argv.index('--')+1:]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(root)
        os.environ['PAINTDROP_HOME'] = td
        os.environ.pop('PAINTDROP_PACKAGE',None)
        data = draft(root,Path(td)) if mode == 'draft' else edit(root,Path(td),mode)
        data['blender'] = bpy.app.version_string
        Path(output).write_text(json.dumps(data,indent=2))


def main():
    blender, archive, output = map(lambda p:Path(p).resolve(),sys.argv[1:4])
    out = output
    cases = sys.argv[4:]
    reverse = '--reverse' in cases
    if reverse:
        cases.remove('--reverse')
    if set(cases) - {'draft','edit','review'}:
        raise ValueError('Use draft, edit or review')
    out.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        with zipfile.ZipFile(archive) as z:
            z.extractall(td)
        versions = [('0.2.7',Path(td)),('0.2.8',HERE.parents[1])]
        for version, root in versions:
            if f'version = "{version}"' not in (root/'paintdrop/blender_manifest.toml').read_text().splitlines():
                raise ValueError(f'Expected Paintdrop {version} at {root}')
        if reverse:
            versions.reverse()
        for mode in cases or ['draft','edit','review']:
            for version, root in versions:
                if mode=='review' and version=='0.2.7':
                    continue
                dest = out/f'{mode}-{version}.json'
                cmd=[blender,'-b','--factory-startup','--disable-autoexec','-t','2',
                     '--python-exit-code','1','-P',HERE,'--',root,dest,mode]
                print(mode,version,flush=True)
                with dest.with_suffix('.log').open('w') as log:
                    subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT)
                print(dest.read_text(), flush=True)
            if mode != 'review':
                a,b = [json.loads((out/f'{mode}-{v}.json').read_text()) for v in ('0.2.7','0.2.8')]
                assert a['mesh']==b['mesh']
                assert a.get('result') == b.get('result')
                print('Median delta %', round(100*(b['median_warm_ms']/a['median_warm_ms']-1),2))
        if set(cases or ['edit','review']).issuperset({'edit','review'}):
            assert (json.loads((out/'edit-0.2.8.json').read_text())['mesh'] ==
                    json.loads((out/'review-0.2.8.json').read_text())['mesh'])


if __name__ == '__main__':
    child() if '--' in sys.argv else main()
