"""Build the extension and run isolated background integration tests in Blender 5.3."""
import os
from pathlib import Path
import sys
import subprocess
import tempfile
from zipfile import ZipFile

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from build import find_blender, build

blender=find_blender()
with tempfile.TemporaryDirectory(prefix='pd21-') as temp:
    folder=Path(temp)
    config=folder/'config'
    config.mkdir()
    env=dict(os.environ,BLENDER_USER_CONFIG=str(config),PAINTDROP_HOME=str(folder/'home'))
    with ZipFile(build(blender,folder)) as package:
        package.extractall(folder/'paintdrop')
    for test,options in [
        ('test_wardrobe21',[str(folder)]),('wardrobe_safety21',[str(folder)]),
        ('test_kit21',['--jobs']),('test_export21',['--worker']),
        ('test_poke21',[]),('bench_poke21',[])]:
        print('Testing',test,flush=True)
        subprocess.run([blender,'--background','--factory-startup','--disable-autoexec',
                        '--python-exit-code','1','--python',str(root/'tests'/(test+'.py')),
                        '--',*options],env=env,check=True,timeout=240,cwd=root)
print('WARDROBE 0.2.1 OK')
