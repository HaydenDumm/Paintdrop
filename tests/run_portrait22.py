"""Build the extension and run every 0.2.2 test in its own background Blender."""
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
only=sys.argv[1:]  # Optional names, such as transport22.
with tempfile.TemporaryDirectory(prefix='pd22-') as temp:
    folder=Path(temp)
    config=folder/'config'
    config.mkdir()
    env=dict(os.environ,BLENDER_USER_CONFIG=str(config),PAINTDROP_HOME=str(folder/'home'))
    with ZipFile(build(blender,folder)) as package:
        package.extractall(folder/'paintdrop')
    failed=[]
    for test in sorted((root/'tests').glob('test_*22.py')):
        if only and not any(name in test.stem for name in only):
            continue
        print('Testing',test.stem,flush=True)
        done=subprocess.run([blender,'--background','--factory-startup','--disable-autoexec',
                             '--python-exit-code','1','--python',str(test),'--',str(folder)],
                            env=env,timeout=240,cwd=root)
        if done.returncode:
            failed.append(test.stem)
if failed:
    sys.exit('Failed: '+', '.join(failed))
print('PORTRAIT 0.2.2 OK')
