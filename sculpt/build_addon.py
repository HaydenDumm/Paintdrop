#!/usr/bin/env python3
"""Packs the Blender add-on with the engine: dist/dotsculpt-<version>.zip. Runs with any Python 3.11 or newer, also the one inside Blender.

    build_addon.py [folder for the zip]"""
import os, re, subprocess, sys, tempfile, zipfile
import dotsculpt as ds
SRC = os.path.join(ds.ROOT, 'blender_addon')

def pieces():
    """(file here, name in the zip)"""
    for top, inside, ends in ((SRC, '', ('.py', '.toml')), (os.path.join(ds.SKILL, 'scripts'), 'engine/', ('.py', '.json')), (os.path.join(ds.SKILL, 'templates'), 'templates/', ('.py', '.json'))):
        for f in sorted(os.listdir(top)):
            if f.endswith(ends): yield os.path.join(top, f), inside + f
    for f in ('dotsculpt.py', 'LICENSE'): yield os.path.join(ds.ROOT, f), f
def build(out=None):
    version = re.search(r'^version = "(.+)"', open(os.path.join(SRC, 'blender_manifest.toml'), encoding='utf-8').read(), re.M)[1]; out = out or os.path.join(ds.ROOT, 'dist'); os.makedirs(out, exist_ok=True); path = os.path.join(out, f'dotsculpt-{version}.zip')
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        for f, name in pieces():
            with open(f, 'rb') as h: z.writestr(zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)), h.read(), zipfile.ZIP_DEFLATED) # a fixed date: the same source gives the same zip
    print(f'{path}  {os.path.getsize(path) // 1024} KB'); return path
def validate(path):
    """Blender's own check, in a settings folder of its own."""
    with tempfile.TemporaryDirectory() as t: r = subprocess.run([ds.blender(), '--factory-startup', '--command', 'extension', 'validate', path], env=dict(os.environ, BLENDER_USER_RESOURCES=t), capture_output=True, text=True)
    print(r.stdout.strip(), r.stderr.strip()); return r.returncode
if __name__ == '__main__': sys.exit(validate(build(*sys.argv[1:2])))
