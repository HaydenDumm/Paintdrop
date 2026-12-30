#!/usr/bin/env python3
"""Tests of the runner and the engine: wrong calls, single shapes, the order of the layers, and the demo character against its known truth.

    python tests/run_tests.py            the quick set, one and a half to two minutes
    python tests/run_tests.py --full     also run full detail, bake, rig and measure
    Add --fresh to isolate scratch files. --keep-fresh <new folder> retains an isolated run for inspection.

Any Python 3 will do, also the one inside Blender; the measuring runs inside Blender (inside.py). At most two Blenders at a time, all in the background, with a
settings folder of their own. Work files stay in tests/tmp until the next run. One line per test; exit code 1 when one failed."""
import json, os, re, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); TMP = os.path.join(HERE, 'tmp'); DEMO = os.path.join(ROOT, 'demo'); sys.path.insert(0, ROOT); sys.dont_write_bytecode = True
import dotsculpt as ds
scratch = None
if '--keep-fresh' in sys.argv:
    TMP = os.path.abspath(sys.argv[sys.argv.index('--keep-fresh')+1])
    os.makedirs(TMP,exist_ok=False)
    scratch = TMP
elif '--fresh' in sys.argv:
    import tempfile
    scratch = tempfile.TemporaryDirectory(prefix='dotsculpt-check-')
    TMP = scratch.name
[f.reconfigure(encoding='utf-8', errors='replace') for f in (sys.stdout, sys.stderr) if not f.isatty()] # one test has a folder with letters no code page of the west knows
ENV = dict(os.environ, BLENDER_USER_RESOURCES=os.path.join(TMP, 'settings'), PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8'); [ENV.pop(k, None) for k in ('SCULPT_WORK', 'SCULPT_OUT')]
T0 = time.time(); RESULTS = []
def result(name, ok, text=''):
    RESULTS.append(bool(ok)); print(f'{"ok  " if ok else "FAIL"} {time.time() - T0:4.0f} s  {name}' + (f': {text}' if text else ''), flush=True)
def call(char, *stage): return subprocess.run([sys.executable, os.path.join(ROOT, 'dotsculpt.py'), os.path.join(TMP, char), *stage], env=dict(ENV, DOTSCULPT_WORK=os.path.join(TMP, char, 'work'), LINES_SHOWN='400'), capture_output=True, text=True, encoding='utf-8', errors='replace')
def engine(char, *stage):
    """One stage of dotsculpt.py on tests/tmp/<char>; gives back what it printed."""
    r = call(char, *stage)
    if r.returncode: result(f'{char}: {" ".join(stage)}', False, ' | '.join((r.stdout + r.stderr).strip().splitlines()[-6:]))
    return r.stdout if not r.returncode else None
def inside(*a):
    """A part of inside.py in Blender: its RESULT lines become ours."""
    r = subprocess.run([ds.blender(), '-b', '--factory-startup', '--python-exit-code', '1', '--python', os.path.join(HERE, 'inside.py'), '--', *a], env=ENV, capture_output=True, text=True, encoding='utf-8', errors='replace')
    for l in r.stdout.splitlines():
        if l.startswith('RESULT '): q = json.loads(l[7:]); result(q['name'], q['ok'], q['text'])
        elif l.startswith('by part'): print('            ' + l, flush=True)
    if r.returncode: result(f'inside.py {a[0]}', False, ' | '.join((r.stdout + r.stderr).strip().splitlines()[-6:]))
def character(name, **more):
    """A copy of the demo, so that nothing is ever written into the repository."""
    to = os.path.join(TMP, name); os.makedirs(to, exist_ok=True); D = json.load(open(os.path.join(DEMO, 'dots.json'), encoding='utf-8')); D.update(more)
    for f in [*D['pictures'].values(), *D.get('body_pictures', {}).values()]: shutil.copyfile(os.path.join(DEMO, f), os.path.join(to, f))
    json.dump(D, open(os.path.join(to, 'dots.json'), 'w', encoding='utf-8'))

def small():
    inside('geometry', TMP)
    inside('figure', os.path.join(TMP, 'order')); runner(); inside('shapes'); kits()
    if engine('order', 'dots', 'canvas') and engine('order', 'dots', 'build', 'quick'): inside('order', os.path.join(TMP, 'order', 'work')); mistakes()
def kits():
    """The tools for layers and for sewing clothes try themselves on simple shapes."""
    run=subprocess.run([ds.blender(),'-b','--factory-startup','--python-exit-code','1','--python',
                        os.path.join(HERE,'sheet20.py'),'--',TMP,TMP],env=ENV,capture_output=True,text=True,errors='replace')
    result('multiview antlers, atlas occlusion, material channels and switches',
           not run.returncode and 'sheet20: all fine' in run.stdout,
           '' if not run.returncode else (run.stdout+run.stderr)[-400:])
    for n in ('tailor', 'layerkit', 'sheets', 'headform'):
        r = subprocess.run([ds.blender(), '-b', '--factory-startup', '--python-exit-code', '1', '--python', os.path.join(ds.ENGINE, n + '.py')], env=ENV, capture_output=True, text=True, encoding='utf-8', errors='replace'); said = [l.strip() for l in r.stdout.splitlines() if l.startswith(n + ':') or 'BAD' in l]; result(f'{n}.py tries itself', not r.returncode and said == [f'{n}: all fine'], ' | '.join(said or (r.stdout + r.stderr).strip().splitlines()[-4:]))
def mistakes():
    """A dots.json with mistakes is refused, and the message names every wrong part."""
    to = os.path.join(TMP, 'mistakes'); os.makedirs(os.path.join(to, 'work')); D = json.load(open(os.path.join(TMP, 'order', 'dots.json'), encoding='utf-8')); D['parts'] += [dict(name='trunk without rows', kind='rings', group='body'), dict(name='unknown thing', kind='blob', group='body')]
    json.dump(D, open(os.path.join(to, 'dots.json'), 'w', encoding='utf-8')); shutil.copyfile(os.path.join(TMP, 'order', 'work', 'canvas.npz'), os.path.join(to, 'work', 'canvas.npz')); r = call('mistakes', 'dots', 'show'); said = [l for l in (r.stdout + r.stderr).splitlines() if l.startswith('dots.json: ')]; result('format: wrong parts are refused by name', r.returncode and said and 'trunk without rows' in said[0] and 'unknown thing' in said[0], said[0] if said else 'no message')
def runner():
    """Wrong calls end in one sentence and leave nothing behind; settings follow the dots until somebody edits them."""
    to = os.path.join(TMP, 'calls'); os.makedirs(to); good, other, bad, odd = os.path.join(TMP, 'order', 'front.png'), os.path.join(TMP, 'order', 'side.png'), os.path.join(to, 'notes.png'), os.path.join('calls', 'a name \u65e5\u672c'); open(bad, 'w').write('no picture'); wrong = []
    for a, want in (((), 'dotsculpt <folder> new'), (('new',), 'front picture is needed'), (('new', 'nothere.png'), 'No such picture'), (('new', good, '--height'), 'needs a value'), (('new', good, '--height', '1,7m'), 'height in metres'), (('new', good, '--bak', good), 'Unknown: --bak'), (('dots', 'show'), 'no such folder')):
        r = call(odd, *a); said = r.stdout + r.stderr
        if not r.returncode or want not in said or 'Traceback' in said or os.path.exists(os.path.join(TMP, odd)): wrong.append(' '.join(a) or 'no stage')
    result('runner: wrong calls give one sentence, no folder and an exit code', not wrong, ', '.join(wrong))
    r = call(odd, 'new', bad); left = os.listdir(os.path.join(TMP, odd)); result('runner: a file that is no picture starts nothing', r.returncode and 'Nothing was started' in r.stdout and 'Traceback' not in r.stdout and not {'dots.json', 'front.png'} & set(left), 'left behind: ' + ', '.join(left))
    r = call(odd, 'new', good, '--back', other, '--height', '1,65'); D = json.load(open(os.path.join(TMP, odd, 'dots.json'), encoding='utf-8')) if not r.returncode else {}; result('runner: then a good one does, without a side picture', D.get('height') == 1.65 and list(D['pictures']) == ['front', 'back'], str(D.get('pictures') or r.stdout[-300:]))
    r = [call(odd, *a) for a in (('dots', 'check'), ('dots', 'clean'), ('paint',))]; result('runner: check and clean ask for a build first', all(k.returncode and 'Traceback' not in k.stdout + k.stderr for k in r) and all('Build first' in k.stderr for k in r[:2]), r[0].stderr.split(' (')[0])
    if os.name == 'nt': line = f'"{sys.executable}" "{os.path.join(ROOT, "dotsculpt.py")}" "{os.path.join(TMP, odd)}{os.sep}" dots nonsense'; r = subprocess.run(line, env=ENV, capture_output=True, text=True, encoding='utf-8', errors='replace'); result('runner: a folder in quotes with a backslash at its end', r.returncode == 1 and 'unknown: nonsense' in r.stdout, '' if 'unknown: nonsense' in r.stdout else (r.stdout + r.stderr)[-300:])
    home = os.path.join(to, 'settings'); os.makedirs(home); say = []; R = ds.Runner(home, say.append); R.work = os.path.join(home, 'work'); path = lambda f: os.path.join(home, f); put = lambda f, t: open(path(f), 'w').write(t); read = lambda f: open(path(f)).read(); R.script = lambda *a, **k: None # no Blender: only what happens to the files
    os.makedirs(R.work); put('work/joints.log', 'JOINTS = dict(\n a=(1, 2))\n'); put('paint_draft.py', 'p'); steps = []
    for draft, hand, fresh in (('one\n# JOINTS = dict(...)', '', ()), ('two\n# JOINTS = dict(...)', '', ()), ('two\n# JOINTS = dict(...)', 'mine', ()), ('three\n# JOINTS = dict(...)', '', ()), ('three\n# JOINTS = dict(...)', '', ('fresh',))):
        put('character_draft.py', draft); hand and put('character.py', hand); del say[:]; R.stage('dots', 'clean', *fresh); steps.append((read('character.py').split('\n')[0], any('kept as it is' in l for l in say)))
    result('runner: settings follow a new shape, edited ones stay with a word, "fresh" renews them', steps == [('one', False), ('two', False), ('mine', False), ('mine', True), ('three', False)] and read('character.py.bak') == 'mine' and 'JOINTS = dict(\n a' in read('character.py'), ' '.join(f'{a}{"!" if b else ""}' for a, b in steps))
def pictures():
    """Both sets of pictures onto the canvas once; the plain variant takes the same canvas."""
    if not engine('body', 'dots', 'canvas'): return False
    w = os.path.join(TMP, 'plain', 'work'); os.makedirs(w); shutil.copyfile(os.path.join(TMP, 'body', 'work', 'canvas.npz'), os.path.join(w, 'canvas.npz')); return True
def shared(out, name):
    q = {v: float(k) for v, k in re.findall(r'(front|side|back): ([\d.]+)% of the outline shared', out)}; result(f'{name}: outline shared with the pictures', len(q) == 3 and min(q.values()) > 96, ', '.join(f'{v} {k}%' for v, k in q.items()))
def plain(what=('quick',)):
    out = engine('plain', 'dots', 'build', *what)
    if not out: return
    shared(out, 'demo'); out = engine('plain', 'dots', 'check')
    if out: bad = re.search(r'(\d+) to look at.*', out); result('demo: dots check finds nothing to look at', bad and bad.group(1) == '0', bad.group(0) if bad else 'no summary'); inside('separate', os.path.join(TMP, 'plain', 'work'), os.path.join(TMP, 'plain'))
def body():
    out = engine('body', 'dots', 'build', 'quick'); shared(out, 'body set') if out else None
def whole():
    """Full detail, then every stage of the clean-up as a user would call them."""
    character('full'); w = os.path.join(TMP, 'full', 'work'); truth = os.path.join(DEMO, 'truth.npz'); out = engine('full', 'dots', 'canvas') and engine('full', 'dots', 'build')
    if not out: return
    shared(out, 'full build'); inside('truth', w, truth, '-', 'full build')
    for s in (('dots', 'clean'), ('prep',), ('bake',), ('paint',), ('rig',)):
        if not engine('full', *s): return
        result(f'clean-up: {" ".join(s)}', True)
    out = engine('full', 'measure')
    if out: q = re.search(r'sculpt to game surface, mm: mean ([\d.]+)', out); result('clean-up: the reduced model lies on the sculpt', q and float(q.group(1)) < .15, f'{q.group(1)} mm on average (limit 0.15)' if q else 'no number'); full = re.search(r'vertices without full weight (.*)', out); result('clean-up: every vertex hangs on the skeleton', full and not re.search(r': [1-9]', full.group(1)), full.group(1) if full else '')
    inside('rigged', os.path.join(TMP, 'full', 'out', 'full.glb'), truth)
def main():
    if scratch is None: shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(ENV['BLENDER_USER_RESOURCES']); full = '--full' in sys.argv; character('plain', keep=['body']); character('body', keep=['body'], body_pictures={v: f'body_{v}.png' for v in ('front', 'side', 'back')})
    with ThreadPoolExecutor(1 if '--serial' in sys.argv else 2) as two:
        a, b = two.submit(small), two.submit(pictures)
        if b.result(): q = [two.submit(body), two.submit(plain)]; [k.result() for k in q]; a.result(); inside('truth', os.path.join(TMP, 'plain', 'work'), os.path.join(DEMO, 'truth.npz'), os.path.join(TMP, 'body', 'work'))
        else: a.result()
    if full: whole()
    print(f'{sum(RESULTS)} of {len(RESULTS)} tests passed in {time.time() - T0:.0f} s'); return 0 if all(RESULTS) else 1
if __name__ == '__main__': sys.exit(main())
