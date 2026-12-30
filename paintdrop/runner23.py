"""One request per headless worker. Only the worker opens or resets scratch scenes.

The host writes a complete payload before sending its folder over stdin. A
completion marker publishes the result. No callbacks into the artist's Blender,
sockets, background bpy threads, or retained RNA objects on the host.
"""
import contextlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
import traceback

import bpy

IDLE_SECONDS=120
LIMIT=300
_slots=[]


class Slot:
    def __init__(self,kind):
        self.kind=kind
        self.active=None
        self.since=time.monotonic()
        self.cache=None
        self.proc=subprocess.Popen(
            [bpy.app.binary_path,'-b','--factory-startup','--disable-autoexec','-t','4',
             '--python-exit-code','1','-P',str(Path(__file__).resolve()),'--',kind],
            stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.STDOUT,
            env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='1'),
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        _slots.append(self)

    def stop(self):
        if self in _slots:
            _slots.remove(self)
        self.cache=None
        if self.active:
            self.active.returncode=1
            self.active.cache=None
            self.active=None
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(.2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        try:
            self.proc.stdin.close()
        except OSError:
            pass


class Ticket:
    """Popen-compatible job handle. A ticket cannot cancel a later job."""
    def __init__(self,slot,folder,cache):
        self.slot,self.folder,self.pid=slot,folder,slot.proc.pid
        self.returncode=None
        self.started=time.monotonic()
        self.cache=cache
        slot.active=self
        try:
            slot.proc.stdin.write((json.dumps(str(folder))+'\n').encode('ascii'))
            slot.proc.stdin.flush()
        except OSError:
            slot.stop()
            raise

    def terminate(self):
        if self.returncode is None and self.slot.active is self:
            self.slot.stop()
        self.cache=None

    def poll(self):
        if self.returncode is not None:
            return self.returncode
        slot=self.slot
        if (self.folder/'done').exists():
            slot.active=None
            slot.since=time.monotonic()
            self.returncode=0 if (self.folder/'result.json').is_file() else 1
            slot.cache=self.cache if not self.returncode else None
            self.cache=None
        elif slot.proc.poll() is not None or time.monotonic()-self.started>LIMIT:
            if not (self.folder/'worker.log').is_file():
                (self.folder/'worker.log').write_text('Worker stopped or exceeded five minutes. Retry starts a fresh worker.')
            self.terminate()
        return self.returncode

    def wait(self,timeout=None):
        start=time.monotonic()
        while self.poll() is None:
            if timeout is not None and time.monotonic()-start>=timeout:
                raise subprocess.TimeoutExpired('Paintdrop',timeout)
            time.sleep(.02)
        return self.returncode


def tick():
    for slot in list(_slots):
        if slot.active:
            slot.active.poll()
        elif slot.proc.poll() is not None or time.monotonic()-slot.since>IDLE_SECONDS:
            slot.stop()


def close(kind):
    for slot in list(_slots):
        if slot.kind==kind:
            slot.stop()


def launch(kind,folder,prepare=None):
    tick()
    available=[s for s in _slots if not s.active]
    slot=next((s for s in available if s.kind==kind),None)
    if slot is None:
        if len(_slots)>=2:
            if not available:
                raise ValueError('Two workers are already running')
            min(available,key=lambda s:s.since).stop()
        slot=Slot(kind)
    cache=prepare(slot.cache) if prepare else None
    try:
        return Ticket(slot,folder,cache)
    except OSError:
        # The previous worker closed between tick and write. Send a complete
        # input to a fresh process. Never replay a job already accepted.
        slot=Slot(kind)
        cache=prepare(None) if prepare else None
        return Ticket(slot,folder,cache)


def serve(kind):
    import types
    pkg=types.ModuleType('pdworker')
    pkg.__path__=[str(Path(__file__).parent)]
    sys.modules['pdworker']=pkg
    if kind=='portrait':
        from pdworker import portrait23
    while True:
        line=sys.stdin.buffer.readline()
        if not line:
            return
        folder=Path(json.loads(line))
        with (folder/'worker.log').open('w',encoding='utf8') as log, \
                contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
            try:
                if kind=='portrait':
                    portrait23.run(folder)
                else:
                    # Topology and clothing tools require full modifiers, drivers
                    # and links. Never reuse a mutated scene for another job.
                    bpy.ops.wm.open_mainfile(filepath=str(folder/'snapshot.blend'),load_ui=False,use_scripts=False)
                    sys.argv[-1]=str(folder)
                    script='worker21.py' if kind=='wardrobe' else 'worker22.py'
                    runpy.run_path(str(Path(__file__).with_name(script)),run_name='__main__')
            except Exception:
                traceback.print_exc()
                if kind!='portrait':
                    # The next request must start a fresh process after a failure
                    # that could have left registered RNA classes.
                    return
        (folder/'done').touch()


if __name__=='__main__':
    serve(sys.argv[-1])
