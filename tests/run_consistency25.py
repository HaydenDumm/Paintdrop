"""Build in a temporary folder and run the Image Consistency tests without opening an artist file.
--window also opens a small Blender for the tests that need a viewport (look, comparison, guide, undo)."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from build import build, find_blender

parser = argparse.ArgumentParser()
parser.add_argument('--window', nargs='?', const='60,60', help='left,bottom of the test window')
parser.add_argument('--pictures', type=Path, help='Keep the test pictures in this folder')
parser.add_argument('--blender', default='')
options = parser.parse_args()
blender = find_blender(options.blender)
with tempfile.TemporaryDirectory(prefix='pd25-') as temp:
    stage = Path(temp)
    config = stage/'user'/'config'
    config.mkdir(parents=True)
    (stage/'temp').mkdir()
    env = dict(os.environ, BLENDER_USER_CONFIG=str(config), BLENDER_USER_RESOURCES=str(config.parent),
               BLENDER_USER_EXTENSIONS=str(config.parent/'extensions'), PAINTDROP_HOME=str(stage/'bridge'))
    with ZipFile(build(blender, stage)) as package:
        package.extractall(stage/'paintdrop')
    # Blender's recovery file stays in the temporary folder. The two parts do not depend on each other and run at the same time, each with its own bridge folder.
    jobs = {'test_consistency25': subprocess.Popen([blender, '-b', '--factory-startup', '--disable-autoexec', '--python-exit-code', '1',
            '-P', str(root/'tests'/'test_consistency25.py'), '--', str(stage)], env=env, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)}
    out = (options.pictures or stage/'pictures').resolve()
    if options.window:
        x, y = options.window.split(',')
        out.mkdir(parents=True, exist_ok=True)
        (out/'result.txt').unlink(missing_ok=True)
        jobs['window_consistency25'] = subprocess.Popen([blender, '--factory-startup', '--disable-autoexec', '--no-window-focus', '-p', x, y, '900', '700',
            '-P', str(root/'tests'/'window_consistency25.py'), '--', str(out), str(stage)],
            env=dict(env, PAINTDROP_HOME=str(stage/'bridge-window'), TEMP=str(stage/'temp'), TMP=str(stage/'temp')), cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    failed = []
    for name, job in jobs.items():
        try:
            text = job.communicate(timeout=120)[0].decode('utf8', 'replace')
        except subprocess.TimeoutExpired:
            job.kill()
            text = job.communicate()[0].decode('utf8', 'replace')+'\nStopped after 120 s'
        bad = job.returncode!=0
        if name.startswith('window'):
            text = (out/'result.txt').read_text('utf8') if (out/'result.txt').is_file() else text
            bad = 'CONSISTENCY WINDOW OK' not in text
        print(name+'\n'+text, flush=True)
        failed += [name] if bad else []
    if failed:
        raise SystemExit('Failed: '+', '.join(failed))
print('PAINTDROP 0.2.5 IMAGE CONSISTENCY OK')
