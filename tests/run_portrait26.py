"""Build in a temporary folder and run the Portrait Studio and Hair Studio Live tests without opening an artist file. Two at a time.
Names after the command run only those: python tests/run_portrait26.py sync hair"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from build import build, find_blender

ALL = ('core', 'marks', 'ear', 'lids', 'paint', 'sync', 'strand', 'hair', 'hair27', 'hair29', 'layers27', 'studio', 'check27', 'studio27', 'game27', 'scene27', 'expression27', 'panel27')
parser = argparse.ArgumentParser()
parser.add_argument('names', nargs='*', default=ALL)
parser.add_argument('--window', nargs='?', const='60,60', help='left,bottom of the test window')
parser.add_argument('--blender', default='')
options = parser.parse_args()
blender = find_blender(options.blender)
with tempfile.TemporaryDirectory(prefix='pd26-', ignore_cleanup_errors=True) as temp:
    stage = Path(temp)
    with ZipFile(build(blender, stage)) as package:
        package.extractall(stage/'package'/'paintdrop')

    def test(name):
        config = stage/name/'config'
        config.mkdir(parents=True)
        (stage/name/'temp').mkdir()
        env = dict(os.environ, PAINTDROP_PACKAGE=str(stage/'package'), PAINTDROP_HOME=str(stage/name/'bridge'), BLENDER_USER_CONFIG=str(config),
                   BLENDER_USER_RESOURCES=str(config.parent), BLENDER_USER_EXTENSIONS=str(config.parent/'extensions'), TEMP=str(stage/name/'temp'), TMP=str(stage/name/'temp'))
        try:
            job = subprocess.run([blender, '-b', '--factory-startup', '--disable-autoexec', '--python-exit-code', '1', '-P', str(root/'tests'/('test_%s.py'%(name if name.endswith(('27','28','29')) else name+'26')))],
                                 env=env, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=150)
        except subprocess.TimeoutExpired as exc:
            return name, 1, (exc.output or b'').decode('utf8', 'replace')+'\nStopped after 150 s'
        return name, job.returncode, job.stdout.decode('utf8', 'replace')

    failed = []
    with ThreadPoolExecutor(2) as pool:
        for name, code, text in pool.map(test, options.names):
            lines = text.splitlines()
            print('== %s\n%s'%(name, '\n'.join(lines if code else [x for x in lines if x.startswith('PASS')])), flush=True)
            failed += [name] if code else []
    if options.window:
        x, y = options.window.split(',')
        out = stage/'window'
        for folder in (out, stage/'user'/'config', stage/'temp'):
            folder.mkdir(parents=True)
        env = dict(os.environ, PAINTDROP_HOME=str(stage/'bridge'), BLENDER_USER_CONFIG=str(stage/'user'/'config'), BLENDER_USER_RESOURCES=str(stage/'user'), TEMP=str(stage/'temp'), TMP=str(stage/'temp'))
        subprocess.run([blender, '--factory-startup', '--disable-autoexec', '--enable-event-simulate', '--no-window-focus', '-p', x, y, '1100', '800', '-P', str(root/'tests'/'window_portrait26.py'),
                        '--', str(out), str(stage/'package')], env=env, cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
        text = (out/'result.txt').read_text('utf8') if (out/'result.txt').is_file() else 'no result'
        print('== window\n'+text, flush=True)
        failed += [] if 'PORTRAIT WINDOW OK' in text else ['window']
    if failed:
        raise SystemExit('Failed: '+', '.join(failed))
print('PAINTDROP STUDIO CHECKS OK')
