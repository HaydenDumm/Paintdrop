#!/usr/bin/env python3
"""DotSculpt: a 3D character out of dots on one to three pictures, and from there to a game-ready, rigged model.

    dotsculpt <folder> reconstruct front.png [side.png] [back.png] [--height 1.70] [--mode auto|humanoid|quadruped|parts] [--fast] [--full] [--no-prior] [--rigged]
    dotsculpt <folder> game   build a fresh rigged copy from the last humanoid reconstruction
    dotsculpt <folder> reconstruct sheet.png --cuts 575,975 [--rows 0,1024] [--head head.png --head-cuts 590,1180]   front, left-facing side, back on one sheet
    dotsculpt <folder> dots reconstruct [fast] [full] [publish] [mode=...] | adopt
    dotsculpt <folder> dots widths [base|reconstruction] | sizes
    dotsculpt <folder> brief | guide [candidate.json] [--replace] | profile <new.json>
    Add --style-skill <markdown or profile.json> and optionally --style-profile <profile.json> to a stage.
    dotsculpt <folder> sheet | clips [rest] | style
    dotsculpt <folder> new front.png [side.png] [back.png] [--height 1.70]   start a character; --side x.png and --back x.png name a view, when one is missing
    dotsculpt <folder> dots canvas | zoom ... | show | build [quick|fine|only=hair] | look x,y,size,d 0,45,90 | check
    dotsculpt <folder> dots clean [fresh]                                    carry the finished base into the clean-up; fresh: settings anew, although they were edited
    dotsculpt <folder> prep | bake | paint | tips | rig | measure | all      the clean-up stages, for any heavy sculpt
    dotsculpt <folder> look <sculpt|light|file.blend> <flat|studio|clay> <name> <grid 0|1> x,y,z,angle,elevation,metres,width,height ...

Needs Blender 5.x and nothing else: it runs the engine in Blender's own Python. BLENDER=<path to blender> chooses another one.
Work files go to <folder>/work (DOTSCULPT_WORK chooses another place), results to <folder>/out."""
from pathlib import Path
import glob, hashlib, json, os, re, shutil, subprocess, sys, time
ROOT = os.path.dirname(os.path.abspath(__file__)); SKILL = os.path.join(ROOT, 'skills', 'game-ready-character'); ENGINE = os.path.join(SKILL, 'scripts')
if not os.path.isdir(ENGINE): ENGINE = os.path.join(ROOT, 'engine'); SKILL = ROOT # inside the Blender add-on
NOISE = re.compile(r'^(Blender (\d|quit)|Read prefs|Fra:|Saved: |Info: |Time: |$)|\| Saved: | INFO: |^INFO |DeprecationWarning|use_nodes = True|Read blend|^\S*\s*color_management ')

HOW = 'Which pictures? dotsculpt <folder> new front.png [side.png] [back.png] [--height 1.70]'

def mark(path): return hashlib.sha1(open(path, 'rb').read()).hexdigest() if os.path.exists(path) else ''
def short(lines):
    """A traceback comes down to its last line; the whole of it stays in the log."""
    out, inside = [], False
    for l in lines:
        if l.startswith('Traceback'): inside = True
        elif not inside or l[:1].strip(): inside = False; out.append(l)
    return out
def blender():
    if os.environ.get('BLENDER'): return os.environ['BLENDER']
    found = shutil.which('blender'); n = lambda p: [int(k) for k in re.findall(r'\d+', p)]
    for pattern in (r'C:\Program Files\Blender Foundation\*\blender.exe', '/Applications/Blender*.app/Contents/MacOS/Blender', '/opt/blender*/blender', os.path.expanduser('~/blender*/blender')):
        hits = sorted(glob.glob(pattern), key=n)
        if hits: found = hits[-1]
    if not found: sys.exit('Blender not found. Install it or set BLENDER to its path.')
    return found

class Runner:
    def __init__(s, folder, say=print):
        s.folder = os.path.abspath(folder); s.work = os.path.abspath(os.environ.get('DOTSCULPT_WORK') or os.environ.get('SCULPT_WORK') or os.path.join(s.folder, 'work')); s.out = os.environ.get('SCULPT_OUT') or os.path.join(s.folder, 'out'); s.say = say; s.proc = None
    def script(s, name, path, *args):
        """One stage in a quiet Blender of its own; the whole output stays in <work>/<name>.log."""
        os.makedirs(s.work, exist_ok=True); os.makedirs(s.out, exist_ok=True); t = time.time(); log = os.path.join(s.work, name + '.log'); env = dict(os.environ, PYTHONPATH=ENGINE, PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8', SCULPT_OUT=s.out, SCULPT_BLEND=s.out)
        env.update(getattr(s, 'style_env', {}))
        with open(log, 'w', encoding='utf-8') as f, subprocess.Popen([blender(), '-b', '--factory-startup', '--python-use-system-env', '--python-exit-code', '1', '--python', path, '--', s.folder, s.work, *map(str, args)], stdout=f, stderr=subprocess.STDOUT, env=env) as s.proc: r = s.proc.wait()
        lines = short([l.rstrip() for l in open(log, encoding='utf-8', errors='replace') if not NOISE.search(l)]); [s.say(l) for l in lines[-int(os.environ.get('LINES_SHOWN', 60)):]]; s.say(f'{name} {time.time() - t:.0f} s')
        if r: raise RuntimeError(f'{name} failed, see {log}')
    def tool(s, name, *args, label=None): s.script(label or name, os.path.join(ENGINE, name + '.py'), *args)
    def stage(s, what, *a):
        old = getattr(s,'style_env',{})
        s.style_env = old.copy()
        try:
            args = iter(a)
            rest = []
            for arg in args:
                if arg in ('--style-skill','--style-profile'):
                    value = next(args,None)
                    if not value or value.startswith('--'):
                        raise ValueError(arg+' needs a file.')
                    s.style_env['DOTSCULPT_'+arg[2:].replace('-','_').upper()] = os.path.abspath(os.path.expanduser(value))
                else:
                    rest.append(arg)
            return s.work_on(what, *rest)
        finally:
            s.style_env = old
            shot = os.path.join(s.work, f'_shot{s.proc.pid if s.proc else 0}.png') # the picture the engine renders into; only the one of the process just ended, another may be at work
            if os.path.exists(shot): os.remove(shot)
    def work_on(s, what, *a):
        if what in ('brief','guide','profile'): return s.tool('direction',what,*a,label=what)
        if what == 'game':return s.tool('game20')
        if what == 'new': return s.new(*a)
        if what == 'reconstruct':
            return s.new(*a, reconstruct=True)
        if what == 'sheet': return s.tool('dots','widths','rig',*a,label='sheet')
        if what in ('clips','style'): return s.tool(what,*a)
        if what == 'dots':
            need = {'clean': os.path.join(s.folder, 'character_draft.py'), 'check': os.path.join(s.work, 'base.npz'), 'look': os.path.join(s.folder, 'base.blend'), 'compare': os.path.join(s.work, 'base.npz')}.get(a[0] if a else '')
            if need and not os.path.exists(need): sys.exit(f'Build first: dotsculpt <folder> dots build ({need} is not there)')
            if a and a[0] == 'clean': return s.clean(a[1:] == ('fresh',))
            return s.tool('dots', *(a or ('show',)), label='dots_' + (a[0] if a else 'show'))
        if what in ('load', 'prep', 'bake', 'tips', 'rig', 'measure'): return s.tool(what, *a)
        if what == 'joints': return s.tool('joints', a[0] if a else 'propose')
        if what in ('survey', 'face'): return s.tool('look', what, label=what)
        if what == 'look': return s.tool('look', 'view', *a)
        if what == 'paint':
            path = os.path.join(s.folder, 'paint.py'); os.path.exists(path) or sys.exit(f'No {path} yet: dotsculpt <folder> dots clean writes it'); return s.script('paint', path)
        if what == 'first': s.stage('load'); s.stage('survey'); return s.stage('joints')
        if what == 'all':
            for k, need in (('load', 'high.npz'), ('joints', 'fingers.npy')):
                if not os.path.exists(os.path.join(s.work, need)) and not (k == 'joints' and 'JOINTS = dict(' in open(os.path.join(s.folder, 'character.py'), encoding='utf-8').read()): s.stage(k)
            for k in ('prep', 'bake', 'paint', 'rig', 'measure'): s.stage(k)
            return
        sys.exit(f'unknown stage {what}\n\n{__doc__}')
    def new(s, *a, reconstruct=False):
        """A folder with the pictures and a dots.json that names them. Everything is looked at first, and what a failure leaves half made is taken away again."""
        pics, rest, height, a = {}, [], 1.70, list(a)
        rigged=False
        head, head_cuts = None, []
        options, cuts, rows = [], [], [0,None]
        while a:
            k = a.pop(0)
            if reconstruct and k=='--rigged':
                rigged=True
                continue
            if reconstruct and k in ('--fast','--full','--no-prior'):
                options.append(k[2:])
                continue
            if k in ('--cuts','--rows','--head','--head-cuts') or reconstruct and k=='--mode':
                if not a:
                    sys.exit(k+' needs a value')
                val = a.pop(0)
                if k=='--head':
                    head=val
                    continue
                if k=='--mode':
                    if val not in ('auto','humanoid','quadruped','parts'):
                        sys.exit('Unknown subject: '+val)
                    options.append('mode='+val)
                    continue
                try:
                    coords = [int(q) for q in val.split(',')]
                except ValueError:
                    sys.exit(k+' expects two increasing pixel positions')
                if len(coords)!=2 or not 0<=coords[0]<coords[1]:
                    sys.exit(k+' expects two increasing pixel positions')
                if k=='--head-cuts':
                    head_cuts=coords
                elif k=='--cuts':
                    cuts=coords
                else:
                    rows=coords
                continue
            if not k.startswith('--'): rest.append(k); continue
            if k[2:] not in ('front', 'side', 'back', 'height'): sys.exit(f'Unknown: {k}\n{HOW}')
            if not a: sys.exit(f'{k} needs a value behind it')
            v = a.pop(0)
            if k != '--height': pics[k[2:]] = v; continue
            try: height = float(v.replace(',', '.'))
            except ValueError: height = 0
            if not 0 < height <= 100: sys.exit(f'--height is the height in metres, for example 1.70, not {v}')
        free = [v for v in ('front', 'side', 'back') if v not in pics]
        if len(rest) > len(free): sys.exit(f'Too many pictures: {" ".join(rest)}\n{HOW}')
        pics.update(zip(free, rest)); pics = {v: pics[v] for v in ('front', 'side', 'back') if pics.get(v)}; path = os.path.join(s.folder, 'dots.json')
        if 'front' not in pics: sys.exit('A front picture is needed. ' + HOW)
        for f in pics.values():
            if not os.path.isfile(f): sys.exit(f'No such picture: {f}')
        if os.path.exists(path): sys.exit(f'{path} exists already: nothing changed')
        names = {v: v + os.path.splitext(f)[1].lower() for v, f in pics.items()}; copy = []
        for v, f in pics.items():
            to = os.path.join(s.folder, names[v])
            if not os.path.exists(to): copy.append((f, to))
            elif mark(to) != mark(f): sys.exit(f'The folder has another {names[v]} already: nothing changed')
        if cuts:
            if len(names)!=1 or cuts[0]==0:
                sys.exit('Use --cuts with a single front/side/back sheet and two column boundaries.')
            bounds=[0,*cuts,None]
            names={v:dict(file=names['front'],box=[bounds[i],rows[0],bounds[i+1],rows[1]])
                   for i,v in enumerate(('front','side','back'))}
        elif rows!=[0,None]:
            sys.exit('--rows requires --cuts')
        document = dict(height=height, head=[0, 175], pictures=names, parts=[])
        if head_cuts and (not head or head_cuts[0]==0):
            sys.exit('--head-cuts needs --head and two positive column boundaries.')
        if head:
            src=Path(head)
            if not src.is_file():
                sys.exit('No such head picture: '+head)
            dst=Path(s.folder)/('head'+src.suffix.lower())
            if not dst.exists():
                copy.append((src,dst))
            elif mark(dst)!=mark(src):
                sys.exit(f'{dst} already exists with other content. Nothing changed.')
            bounds=[0,*head_cuts,None]
            document['close_ups']={v:dict(file=dst.name,box=[bounds[i],0,bounds[i+1],None])
                                   for i,v in enumerate(('front','side','back') if head_cuts else ('front',))
                                   if v in names}
        if reconstruct and list(Path(s.folder,'parts').glob('*.json')):
            sys.exit('Existing regional dot files. Use dots reconstruct for an existing project.')
        os.makedirs(s.folder, exist_ok=True)
        try:
            for f, to in copy: shutil.copyfile(f, to)
            with open(path, 'w', encoding='utf-8') as f: json.dump(document, f, indent=1)
            if not reconstruct: s.stage('dots', 'canvas')
        except BaseException as e:
            for f in [path] + [to for _, to in copy]: os.path.exists(f) and os.remove(f)
            if isinstance(e, RuntimeError): raise RuntimeError(f'{e}\nNothing was started. Is each of these a picture with a figure on a plain or transparent background? {", ".join(pics.values())}') from None
            raise
        if reconstruct:
            # A failed fit leaves a usable project for correction and retry.
            s.stage('dots','reconstruct',*options)
            if rigged:s.stage('game')
        if not reconstruct and getattr(s,'style_env',{}):
            s.stage('brief')
        s.say(f'started {s.folder}: {", ".join(names) if cuts else ", ".join(names.values())}, {height:g} m tall')
    def settings(s, old, fresh):
        """character.py and paint.py out of the drafts the build wrote. Files nobody touched follow every new draft; edited ones stay, and that is said."""
        for f in ('character', 'paint'):
            to, draft = os.path.join(s.folder, f + '.py'), os.path.join(s.folder, f + '_draft.py'); was = old.get(f, {}); have, now = mark(to), mark(draft)
            if have and have not in (now, was.get('made')): # edited, or older than the note
                if not fresh:
                    if was.get('draft') != now: s.say(f'{f}.py is kept as it is, and differs from the new draft out of the dots ({f}_draft.py): "dots clean fresh" (in the add-on: Settings afresh) writes it anew and keeps yours as {f}.py.bak')
                    continue
                shutil.copyfile(to, to + '.bak'); s.say(f'{f}.py written anew, the old one is {f}.py.bak')
            elif was and was.get('draft') != now: s.say(f'{f}.py follows the new shape')
            shutil.copyfile(draft, to); yield f, now
    def clean(s, fresh=False):
        """From the base into the clean-up: settings and paint were written from the dots; the joints are measured and pasted in."""
        os.makedirs(s.work, exist_ok=True); note = os.path.join(s.work, 'clean.json'); old = json.load(open(note, encoding='utf-8')) if os.path.exists(note) else {}; new = dict(s.settings(old, fresh)); tidy = os.path.join(s.work, 'tidy.npy'); os.path.exists(tidy) and os.remove(tidy); s.stage('load'); s.stage('joints'); path = os.path.join(s.folder, 'character.py'); text = open(path, encoding='utf-8').read()
        if '# JOINTS = dict(...)' in text:
            block = re.search(r'^JOINTS = dict\(.*?\)\)$', open(os.path.join(s.work, 'joints.log'), encoding='utf-8').read().replace('\r', ''), re.S | re.M)
            if block: open(path, 'w', encoding='utf-8').write(text.replace('# JOINTS = dict(...)', block.group(0)))
        old.update({f: dict(draft=now, made=mark(os.path.join(s.folder, f + '.py'))) for f, now in new.items()})
        with open(note, 'w', encoding='utf-8') as f: json.dump(old, f)
        s.stage('face')

def arguments():
    """The words behind dotsculpt.py. A folder in quotes that ends in a backslash, as Tab completes it, swallows what follows on Windows: then the line is read again, with a quote as nothing but a quote."""
    a = sys.argv[1:]
    if os.name != 'nt' or not any('"' in k for k in a): return a
    import ctypes
    line = ctypes.windll.kernel32.GetCommandLineW; line.restype = ctypes.c_wchar_p; words = [k.replace('"', '') for k in re.findall(r'(?:"[^"]*"?|[^\s"])+', line())]; me = os.path.basename(sys.argv[0]).lower()
    return next((words[i + 1:] for i, k in enumerate(words) if os.path.basename(k).lower() == me), a)
def main(argv):
    for f in (sys.stdout, sys.stderr): f.reconfigure(encoding='utf-8', errors='replace') if hasattr(f, 'reconfigure') and not f.isatty() else None # a folder's name may have letters the code page lacks
    if argv and argv[0] in ('-h', '--help', 'help'): print(__doc__); return 0
    if len(argv) < 2: print(__doc__); return 2
    r = Runner(argv[0])
    if argv[1] not in ('new','reconstruct') and not os.path.isdir(r.folder): print(f'no such folder: {r.folder}'); return 1
    try: r.stage(*argv[1:])
    except (RuntimeError, OSError, ValueError) as e: print('FAILED:', e); return 1
    print('work folder:', r.work); return 0
if __name__ == '__main__': sys.exit(main(arguments()))
