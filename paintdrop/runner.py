"""One reusable local, headless process. Blender's main thread only polls files."""
import os
from pathlib import Path
import subprocess
import time

import bpy

_process = None
_active = None
_idle = 0.
MAX_SECONDS = 240
IDLE_SECONDS = 90


def stop():
    global _process, _active
    proc, _process, _active = _process, None, None
    if proc:
        if proc.stdin:
            try:
                proc.stdin.close()
            except OSError:
                pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(.3)
            except subprocess.TimeoutExpired:
                proc.kill()


class Ticket:
    def __init__(self, path, proc, warm):
        self.path = path
        self.proc = proc
        self.warm = warm
        self.started = time.monotonic()
        self.code = None
        self.error = ''

    def poll(self):
        global _active, _idle
        if self.code is not None:
            return self.code
        if (self.path/'result.json').exists():
            self.code = 0
        elif (self.path/'error.txt').exists():
            self.code = 1
            self.error = (self.path/'error.txt').read_text(encoding='utf8')[-320:]
        elif self.proc.poll() is not None:
            self.code, self.error = 1, 'Worker exited unexpectedly. Start the job again.'
        elif time.monotonic() - self.started > MAX_SECONDS:
            self.code, self.error = 1, 'Worker exceeded its time limit.'
            if self.proc is not _process and self.proc.poll() is None:
                self.proc.terminate()
            if self is _active:
                stop()
        if self.code is not None and self is _active:
            _active = None
            _idle = time.monotonic()
        return self.code

    def cancel(self):
        if self is _active and self.poll() is None:
            if self.proc is not _process and self.proc.poll() is None:
                self.proc.terminate()
            self.code = 1
            self.error = 'Cancelled'
            stop()


def tick():
    if _active:
        _active.poll()
    if _process and not _active and time.monotonic()-_idle > IDLE_SECONDS:
        stop()


def launch(path, isolated=False):
    global _process, _active
    tick()
    if _active:
        raise ValueError('Finish the active job first')
    if isolated:
        stop()
    warm = _process is not None and _process.poll() is None
    if not warm:
        # Set conservative numerical thread limits before NumPy loads.
        env = dict(os.environ, PAINTDROP_STREAM='0' if isolated else '1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='1')
        args = [bpy.app.binary_path,'-b','--factory-startup','--disable-autoexec','-t','2',
                '--python-exit-code','1','-P',str(Path(__file__).with_name('worker.py')),
                '--',str(path),str(path)]
        _process = subprocess.Popen(args, env=env, stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if isolated:
        _active = Ticket(path, _process, False)
        _process = None  # dedicated process exits after publishing its report
        return _active
    try:
        _process.stdin.write((str(path)+'\n').encode('utf8'))
        _process.stdin.flush()
    except OSError:
        stop()
        raise ValueError('Could not start the background worker')
    _active = Ticket(path, _process, warm)
    return _active
