"""Real TCP routing between two throwaway Blender processes."""
import json
import os
import runpy
import subprocess
import threading
import time
from importlib import import_module
from pathlib import Path
import bpy


def test_windows(pkg):
    bridge=import_module(pkg+'.bridge')
    home=bridge.INFO_FILE.parent
    server=runpy.run_path(str(Path(os.environ['PAINTDROP_REPO'])/'bridge/paintdrop_mcp.py'))
    main=bridge.start()
    child=home/'child.py'
    child.write_text("""
import bpy,time
from pathlib import Path
from importlib import import_module
bridge=import_module(next(n for n in bpy.context.preferences.addons.keys() if n.endswith('paintdrop'))+'.bridge')
home=bridge.INFO_FILE.parent
bpy.ops.wm.save_as_mainfile(filepath=str(home/'later.blend'))
bridge.start()
end=time.monotonic()+50
while time.monotonic()<end and not (home/'done').exists():
    bridge.session.pump()
    time.sleep(.02)
bridge.stop()
""")
    proc=subprocess.Popen([bpy.app.binary_path,'-b','--disable-autoexec','--python-exit-code','1','-P',str(child)])
    result=[]
    def request():
        try:
            call=server['_call']
            for i in range(100):
                if len(list(home.glob('window-*.json')))>=2:
                    break
                time.sleep(.1)
            rows=json.loads(call('paintdrop',dict(action='windows'))['content'][0]['text'])
            assert any(w['file'].endswith('later.blend') for w in rows),rows
            assert len(rows)==2,rows
            call('paintdrop',dict(action='select_window',window=main))
            answer=call('paintdrop',dict(action='inspect',object='Grid head'))
            assert 'Grid head' in str(answer) and not answer['isError'],answer
            result.append(True)
        finally:
            (home/'done').touch()
    t=threading.Thread(target=request)
    t.start()
    while t.is_alive():
        bridge.session.pump()
        time.sleep(.02)
    assert proc.wait(timeout=15)==0
    bridge.stop()
    assert result
    print('PASS MCP selects earlier Blender after a later connection')
