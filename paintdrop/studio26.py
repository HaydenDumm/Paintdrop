"""One request for Portrait Studio and Hair Studio Live: an ordered list of steps, one preview, one approval."""
import json

import bpy
import numpy as np

from . import check27, core26, ear26, expression27, game27, hair26, hair27, hair29, layers27, lids26, marks26, paint26, scene27, studio27, sync26

PARTS = (marks26, ear26, lids26, paint26, sync26, hair26, hair27, hair29, layers27, studio27, check27, game27, expression27, scene27)
OPS = {name: fn for part in PARTS for name, fn in part.OPS.items()}
READS = set().union(*(part.READS for part in PARTS))
ACTIONS = ('portrait',)
SHARED = ('head', 'eyes', 'teeth', 'earrings', 'protect', 'amount', 'locks', 'character')     # given once, meant for every step
LIMIT = 900
MOST = 12
_full = {}


def own_name(name):
    return name.rsplit(' | ', 1)[1] if ' | ' in name else ''


def size(value):
    return len(json.dumps(value, separators=(',', ':'), ensure_ascii=False))


def compact(value, digits=3):
    if isinstance(value, (float, np.floating)):
        return round(float(value), digits)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, dict):
        return {str(k): compact(v, digits) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        value = value.tolist()
    return [compact(v, digits) for v in value] if isinstance(value, (list, tuple, set)) else value


def shorten(report, limit):
    """Whole values as long as they fit. What is left out is named, and status with detail=true returns it."""
    out, left = {}, []
    for k, v in report.items():
        if size({**out, k: v})<=limit:
            out[k] = v
        else:
            left.append(k)
    if left:
        out['more'] = left
    return out


def head_of(d):
    """The head a request is about: named, from the character's brief, or the active one."""
    name = d.get('head')
    if not name and d.get('character'):
        from . import brief22
        name = brief22.complete(dict(character=d['character'])).get('head')
    if not name and isinstance(d.get('locks'), list):
        lock = next((bpy.data.objects.get(n) for n in d['locks'] if isinstance(n, str)), None)
        name = json.loads(lock['pd26_lock'])['head'] if lock and 'pd26_lock' in lock else None
    if not name:
        o = bpy.context.view_layer.objects.active
        name = o.name if o and o.type=='MESH' else None
    if not name:
        raise ValueError('Name the head')
    return core26.mesh(name, 'head').name


def steps_of(design):
    steps = design.get('steps') or ([{k: v for k, v in design.items() if k not in ('picture', 'steps')}] if design.get('op') else [])
    if not isinstance(steps, list) or not 1<=len(steps)<=MOST or not all(isinstance(s, dict) for s in steps):
        raise ValueError('Give one to %d steps such as {"op":"match"}. Known: %s'%(MOST, ', '.join(sorted(OPS))))
    for s in steps:
        if s.get('op') not in OPS:
            raise ValueError('There is no step %r. Known: %s'%(s.get('op'), ', '.join(sorted(OPS))))
    if len(steps)>1 and any(s['op']=='scene_tidy' for s in steps):
        raise ValueError('Run scene_tidy alone so its backup covers exactly one action')
    return steps


def guarded(stage, design):
    """The character's brief may name objects that never change."""
    if not design.get('character'):
        return
    from . import brief22
    for name in brief22.protected(design):
        if any(key[0]==name and (stage.new[key]!=stage.old[key]).any() for key in stage.new):
            raise ValueError('The brief protects '+name)


def run(design):
    """All steps on one stage. Returns (stage, reports)."""
    stage, reports = core26.Stage(), []
    shared = {k: design[k] for k in SHARED if k in design}
    head = None
    for s in steps_of(design):
        d = {**{k: v for k, v in shared.items() if k!='locks' or not s['op'].startswith('hair_')}, **{k: v for k, v in s.items() if k!='op'}}
        if not d.get('head') and s['op']!='scene_tidy':
            if s['op']=='sync' and d.get('source'):
                d['head'] = d['source']
            else:
                head = head or head_of(d)
                d['head'] = head
        try:
            reports.append(dict(op=s['op'], **compact(OPS[s['op']](d, stage) or {})))
        except ValueError as exc:
            raise ValueError('%s: %s'%(s['op'], exc)) from None
    guarded(stage, design)
    return stage, reports


class on_model:
    """The preview on the model for as long as a picture takes. Leaves the exact floats behind."""
    def __init__(self, job):
        self.rows = core26._jobs[job]['rows'] if job else []

    def __enter__(self):
        if any(core26.in_use(r['object']) for r in self.rows):
            raise ValueError('The head is being sculpted. Leave Sculpt Mode for a picture of the preview')
        core26.write([(r['object'], r['block'], r['ids'], r['new']) for r in self.rows])
        bpy.context.view_layer.update()

    def __exit__(self, *_):
        core26.write([(r['object'], r['block'], r['ids'], r['old']) for r in self.rows])
        bpy.context.view_layer.update()


def picture(job, design, answer):
    """Before above after, seen from the asked sides. Close-up of the head by itself."""
    from . import picture24
    ask = dict(design['picture']) if isinstance(design['picture'], dict) else {}
    names = [r['object'] for r in core26._jobs[job]['rows']] if job else []
    head = names[0] if names else head_of(design)
    if 'parts' not in ask:
        tail = own_name(head)
        ask['parts'] = [o.name for o in bpy.context.view_layer.objects if o.type=='MESH' and o.visible_get() and (o.name==head or tail and own_name(o.name)==tail)]
    if 'center' not in ask:
        w = core26.Stage().world(head)
        origin, axes = core26.frame(head)
        ask['center'] = ((w.min(0)+w.max(0))/2).tolist()
        ask['size'] = float(np.ptp(w, 0).max()*1.15)
    if 'angles' not in ask:     # from the face's own front, whichever way it looks
        front = 0 if axes[1]@[0, -1, 0]>.7 else float(np.degrees(np.arctan2(axes[1][0], -axes[1][1])))
        ask['angles'] = [(front+a+180)%360-180 for a in (0, 40, 90)]
    ask.setdefault('height', 420)
    import tempfile
    from pathlib import Path
    if not job or not core26._jobs[job]['rows']:
        shot = picture24.picture(ask)
        return dict(shot, note=json.dumps(answer, separators=(',', ':'), ensure_ascii=False))
    with tempfile.TemporaryDirectory() as folder:
        rows = []
        for i in range(2):
            file = str(Path(folder)/('%d.png'%i))
            if i:
                with on_model(job):
                    picture24.picture(dict(ask, save=file, file_only=True))
            else:
                picture24.picture(dict(ask, save=file, file_only=True))
            rows.append(picture24.load(file))
        sheet = np.concatenate(rows[::1], 0)
    return picture24.answer(np.dstack([sheet, np.ones(sheet.shape[:2], np.float32)])[::-1], dict(answer, order='above: now, below: preview'))


def dispatch(data):
    from . import live
    action = data['action']
    if action!='portrait':
        out = core26.dispatch(data)
        if action=='status' and data.get('detail'):
            out['steps'] = _full.get(data['job'])
        return out
    if live.busy():
        return dict(state='busy', note='Finish the stroke first')
    design = dict(data.get('design') or {})
    if data.get('object'):
        design.setdefault('head', data['object'])
    steps = steps_of(design)
    stage, reports = run(design)
    each = max(160, LIMIT//len(reports))
    if all(s['op'] in READS or (s['op']=='scene_tidy' and not s.get('remove'))
           or (s['op']=='hair_group' and not s.get('settings')) for s in steps):
        answer = dict(state='read', steps=reports if design.get('detail') or data.get('detail') else [shorten(r, LIMIT) for r in reports])
        return picture(None, design, answer) if design.get('picture') else answer
    answer = core26.finish(stage, ', '.join(s['op'] for s in steps))
    _full[answer['job']] = reports
    for old in [k for k in _full if k not in core26._jobs]:
        del _full[old]
    answer['steps'] = [shorten(r, each) for r in reports]
    shot = picture(answer['job'], design, answer) if design.get('picture') else None
    if data.get('confirmed') is True and answer['state']=='ready':
        done = core26.dispatch(dict(action='apply', job=answer['job'], confirmed=True))
        answer = dict(answer, **done)
        if shot:
            text = json.loads(shot['note'].splitlines()[-1])
            shot['note'] = json.dumps(dict(text, **done), separators=(',', ':'), ensure_ascii=False)
    return shot or answer
