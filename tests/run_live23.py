"""Build in a temporary folder and run the Live Studio tests without opening an artist file."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from build import build,find_blender

parser=argparse.ArgumentParser()
parser.add_argument('--model',type=Path,help='Optional LiveStudio.blend comparison fixture')
parser.add_argument('--blender',default='')
options=parser.parse_args()
blender=find_blender(options.blender)
with tempfile.TemporaryDirectory(prefix='pd23-') as temp:
    stage=Path(temp)
    config=stage/'user'/'config'
    config.mkdir(parents=True)
    env=dict(os.environ,BLENDER_USER_CONFIG=str(config),BLENDER_USER_RESOURCES=str(config.parent),
             BLENDER_USER_EXTENSIONS=str(config.parent/'extensions'),PAINTDROP_HOME=str(stage/'bridge'))
    with ZipFile(build(blender,stage)) as package:
        package.extractall(stage/'paintdrop')
    def run(name,model=None):
        print('Testing',name,flush=True)
        subprocess.run([blender,'-b','--factory-startup','--disable-autoexec',
                        *([str(model.resolve())] if model else []),'--python-exit-code','1',
                        '-P',str(root/'tests'/(name+'.py')),'--',str(stage)],
                       env=env,check=True,cwd=root,timeout=180)
    for name in ('test_anatomy23','test_live23','test_runner23','test_versions23'):
        run(name)
    if options.model:
        run('check_demo23',options.model)
print('LIVE STUDIO 0.2.3 OK')
