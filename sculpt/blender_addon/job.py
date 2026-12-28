"""The engine at work: its stages one after the other, each a Blender of its own in the background, so that this one stays free to work in."""
import os, re, subprocess, sys, threading, time
from . import dotsculpt as ds

class Stopped(Exception): pass
class Job(ds.Runner):
    """Runs in a thread that never touches Blender's data; the interface asks tick() now and then. Cancel ends the process started here and no other."""
    def __init__(s, what, folder, stages, binary):
        super().__init__(folder, s.hear); s.what, s.stages, s.binary = what, stages, binary; s.lines, s.log, s.proc, s.name = [], '', None, ''; s.stopping, s.over, s.error, s.start, s.seconds = False, False, '', time.time(), 0.
        s.thread = threading.Thread(target=s.run, daemon=True, name='DotSculpt'); s.thread.start()
    def hear(s, line): s.lines.append(str(line))
    def run(s):
        try:
            for k in s.stages: s.stage(*k)
        except Stopped: s.error = 'Cancelled'
        except SystemExit as e: s.error = str(e)
        except Exception as e: s.error = s.reason() or f'{type(e).__name__}: {e}'
        s.seconds = time.time() - s.start; s.over = True
    def script(s, name, path, *args):
        """As in dotsculpt.py, but the process can be ended."""
        if s.stopping: raise Stopped
        os.makedirs(s.work, exist_ok=True); os.makedirs(s.out, exist_ok=True); s.name, s.log = name, os.path.join(s.work, name + '.log'); t = time.time(); env = dict(os.environ, PYTHONPATH=ds.ENGINE, PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1', SCULPT_OUT=s.out, SCULPT_BLEND=s.out)
        quiet = dict(creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS) if sys.platform == 'win32' else {}
        env.update(getattr(s, 'style_env', {}))
        with open(s.log, 'w', encoding='utf-8') as f: s.proc = subprocess.Popen([s.binary, '-b', '--factory-startup', '--python-use-system-env', '--python-exit-code', '1', '--python', path, '--', s.folder, s.work, *map(str, args)], stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, env=env, **quiet)
        if s.stopping: s.proc.kill() # cancelled in this very moment
        r = s.proc.wait()
        if s.stopping: raise Stopped
        s.lines += s.read(); s.hear(f'{name} {time.time() - t:.0f} s')
        if r: raise RuntimeError(f'{name} failed')
    def read(s):
        """The log so far without Blender's own chatter."""
        try: return [l.rstrip() for l in open(s.log, encoding='utf-8', errors='replace') if not ds.NOISE.search(l)]
        except OSError: return []
    def last(s): return next((re.sub(r'^\s*(\[ *[\d.]+s\])?\s*', '', l) for l in reversed(s.read()) if l.strip()), '')
    def reason(s):
        """What went wrong, in one line: the last one that is not part of a traceback's tail."""
        q = [l for l in s.read() if l.strip() and not l.startswith((' ', 'Traceback', 'Error: script failed', 'Error: Python'))]; return f'{s.name}: {q[-1]}' if q else ''
    def tick(s):
        """True when all is done. Otherwise the line to show is s.last()."""
        s.seconds = s.seconds if s.over else time.time() - s.start; return s.over
    def cancel(s):
        s.stopping = True
        if s.proc and s.proc.poll() is None: s.proc.kill()
