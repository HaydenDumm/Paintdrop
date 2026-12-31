"""Bring single parts back from an earlier file, and rebuild a character from its own list of scripts."""
import ast
import contextlib
import importlib
import io
import json
import os
from pathlib import Path
import sys
import time
import traceback

import bpy
import numpy as np

from . import keep24

RECIPE = 'paintdrop_recipe.json'


# ---- one part back ----

def earlier():
    """Files that may hold the part: the copy from before this session's first change, then Blender's own older saves."""
    here = Path(bpy.data.filepath) if bpy.data.filepath else None
    out = []
    if here:
        import hashlib
        from . import bridge
        mark = hashlib.blake2b(os.path.normcase(str(here)).encode('utf-8'), digest_size=4).hexdigest()
        out = [bridge.INFO_FILE.parent/'backups'/('%s-%s.blend'%(here.stem, mark)), here.with_suffix('.blend1'), here.with_suffix('.blend2')]
    return [p for p in out if p.is_file()]


def source(design):
    if design.get('file'):
        path = Path(bpy.path.abspath(design['file']))
        if not path.is_file() or not path.suffix.startswith('.blend'):
            raise ValueError('Choose an existing .blend file')
        return path
    found = earlier()
    if not found:
        raise ValueError('No earlier copy of this file. Name one with design.file')
    return found[0]


def coordinates(mesh):
    a = np.empty(len(mesh.vertices)*3, np.float32)
    mesh.vertices.foreach_get('co', a)
    return a.reshape(-1, 3)


@contextlib.contextmanager
def visiting(path, names):
    """The parts of another file, linked only for as long as this takes."""
    if bpy.data.filepath and os.path.normcase(str(path))==os.path.normcase(bpy.data.filepath):
        raise ValueError('That is the open file itself')
    before = set(bpy.data.libraries)
    try:
        with bpy.data.libraries.load(str(path), link=True) as (there, here):
            missing = [n for n in names if n not in there.objects]
            if missing:
                raise ValueError('Not in %s: %s'%(path.name, ', '.join(missing[:6])))
            here.objects = list(names)
        yield dict(zip(names, here.objects))
    finally:
        for lib in set(bpy.data.libraries)-before:
            bpy.data.libraries.remove(lib)


def bring_back(design, confirmed):
    """design: parts, file. Shows what differs, then replaces the shape and weights. Materials of the open file stay."""
    names = [o.name for o in keep24.named(design.get('parts') or [])]
    if not names:
        raise ValueError('Name the parts to bring back')
    path = source(design)
    rows = []
    with visiting(path, names) as old:
        for n in names:
            a, b = bpy.data.objects[n].data, old[n].data
            row = dict(part=n, vertices=[len(a.vertices), len(b.vertices)])
            if row['vertices'][0]==row['vertices'][1] and len(a.vertices):
                row['moved'] = round(float(np.linalg.norm(coordinates(a)-coordinates(b), axis=1).max()), 5)
            rows.append(row)
        if not confirmed:
            return dict(state='confirmation', file=str(path), parts=rows[:20], note='left is now, right is earlier. Repeat with confirmed=true')
        for n in names:
            o, then = bpy.data.objects[n], old[n]
            if o.library or (o.data.users>1 and not design.get('shared')):
                raise ValueError('%s shares its mesh. Use design.shared=true to bring it back for this part alone'%n)
        for n in names:
            o, then = bpy.data.objects[n], old[n]
            keys = then.data.shape_keys
            mesh = then.data.copy()
            if mesh.library:
                mesh.make_local()
            mine = {m.name: m for m in bpy.data.materials if not m.library}
            for i, m in enumerate(list(mesh.materials)):
                if m:
                    mesh.materials[i] = mine.get(m.name) or (m.copy() if not m.library else m.make_local() or m)
            groups = [g.name for g in then.vertex_groups]
            before = o.data
            if [g.name for g in o.vertex_groups]!=groups:
                # Clearing groups edits the mesh in use, so an empty one takes its place meanwhile.
                empty = bpy.data.meshes.new('pd24')
                o.data = empty
                o.vertex_groups.clear()
                for g in groups:
                    o.vertex_groups.new(name=g)
                o.data = mesh
                bpy.data.meshes.remove(empty)
            else:
                o.data = mesh
            label = before.name
            if before.users==0:
                bpy.data.meshes.remove(before)
            mesh.name = label
    return dict(state='applied', file=path.name, parts=names[:20])


# ---- a character's rebuild list ----

def shelf():
    from . import bridge
    return bridge.INFO_FILE.parent/'recipes.json'


def known():
    try:
        return json.loads(shelf().read_text(encoding='utf8'))
    except (OSError, ValueError):
        return {}


def folder_of(design):
    name = str(design.get('character') or '').strip()
    where = design.get('folder') or known().get(name)
    if not where:
        raise ValueError('Name the folder with the scripts once: design.folder. Known: '+(', '.join(known()) or 'none'))
    path = Path(bpy.path.abspath(where)).resolve()
    if not path.is_dir():
        raise ValueError('No folder at %s'%path)
    return name, path


def check_steps(steps):
    if not isinstance(steps, list) or not 1<=len(steps)<=60:
        raise ValueError('steps is a list of {name, run, then?}')
    names = []
    for s in steps:
        if not isinstance(s, dict) or not isinstance(s.get('name'), str) or not isinstance(s.get('run'), str):
            raise ValueError('Each step needs a name and run, a line of Python such as "arms.build()"')
        ast.parse(s['run'])
        names.append(s['name'])
    if len(set(names))!=len(names):
        raise ValueError('Two steps have the same name')
    for s in steps:
        lost = [n for n in s.get('then', []) if n not in names]
        if lost:
            raise ValueError('Step %s names unknown steps: %s'%(s['name'], ', '.join(lost)))
    return names


def recipe(design, confirmed):
    """design: character, folder, steps [{name, run, then}], parts. Without steps it shows the saved list."""
    name, folder = folder_of(design)
    file = folder/RECIPE
    if not design.get('steps'):
        if not file.is_file():
            raise ValueError('No recipe in %s yet. Send steps'%folder)
        data = json.loads(file.read_text(encoding='utf8'))
        return dict(character=data.get('character'), folder=str(folder), steps=[dict(name=s['name'], then=s.get('then', [])) for s in data['steps']], parts=data.get('parts'))
    names = check_steps(design['steps'])
    if not name:
        raise ValueError('Name the character')
    if not confirmed:
        return dict(state='confirmation', file=str(file), steps=names, replaces=file.is_file(), note='Repeat with confirmed=true')
    data = dict(character=name, steps=[{k: s[k] for k in ('name', 'run', 'then') if s.get(k)} for s in design['steps']])
    if design.get('parts'):
        data['parts'] = design['parts']
    file.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding='utf8')
    shelf().parent.mkdir(parents=True, exist_ok=True)
    shelf().write_text(json.dumps({**known(), name: str(folder)}, indent=1, ensure_ascii=False), encoding='utf8')
    return dict(state='saved', file=str(file), steps=names)


def faulty(folder):
    """A typing error is found before anything in the scene changes."""
    for file in sorted(folder.glob('*.py')):
        try:
            ast.parse(file.read_text(encoding='utf-8-sig'), str(file))
        except SyntaxError as e:
            return '%s line %s: %s'%(file.name, e.lineno, e.msg)


def ordered(steps, wanted):
    """The wanted steps with everything that has to follow them, in the order of the list."""
    by = {s['name']: s for s in steps}
    lost = [n for n in wanted if n not in by]
    if lost:
        raise ValueError('Unknown steps: %s. There are %s'%(', '.join(lost), ', '.join(by)))
    todo, need = list(wanted), set()
    while todo:
        n = todo.pop()
        if n not in need:
            need.add(n)
            todo += by[n].get('then', [])
    return [s for s in steps if s['name'] in need]


@contextlib.contextmanager
def workshop(folder):
    """Fresh modules from this folder only, and Python's list of modules as it was afterwards."""
    names = {f.stem for f in folder.glob('*.py')}
    held = {n: sys.modules.pop(n) for n in list(sys.modules) if n in names}
    path = list(sys.path)
    quiet = sys.dont_write_bytecode
    sys.path.insert(0, str(folder))
    sys.dont_write_bytecode = True
    importlib.invalidate_caches()
    try:
        yield names
    finally:
        sys.path[:] = path
        sys.dont_write_bytecode = quiet
        for n in names:
            sys.modules.pop(n, None)
        sys.modules.update(held)


def rebuild(design):
    """design: character or folder, steps (default all). Returns seconds per step. A failure puts the scene back."""
    from . import live
    name, folder = folder_of(design)
    file = folder/RECIPE
    if not file.is_file():
        raise ValueError('No recipe in %s. Save one with action=recipe'%folder)
    data = json.loads(file.read_text(encoding='utf8'))
    check_steps(data['steps'])
    wrong = faulty(folder)
    if wrong:
        return dict(state='failed', error=wrong, changed=False)
    wanted = design.get('steps') or [s['name'] for s in data['steps']]
    steps = ordered(data['steps'], [wanted] if isinstance(wanted, str) else wanted)
    if live.busy() or bpy.context.mode!='OBJECT':
        return dict(state='busy', note='Finish the stroke in Object Mode')
    can_undo = bpy.ops.ed.undo_push.poll() and not bpy.app.background
    if can_undo:
        bpy.ops.ed.undo_push(message='Before rebuild')
    times, text, step = {}, io.StringIO(), None
    try:
        with keep24.kept(only_on_error=True), workshop(folder) as modules, contextlib.redirect_stdout(text):
            scope = {'bpy': bpy}
            for step in steps:
                began = time.perf_counter()
                used = {n.id for n in ast.walk(ast.parse(step['run'])) if isinstance(n, ast.Name)}
                for module in sorted(used&modules):
                    scope[module] = importlib.import_module(module)
                exec(compile(step['run'], '<%s>'%step['name'], 'exec'), scope)
                bpy.context.view_layer.update()
                times[step['name']] = round(time.perf_counter()-began, 2)
    except Exception as error:
        where = [f for f in traceback.extract_tb(error.__traceback__) if str(folder) in f.filename]
        note = dict(state='failed', step=step['name'] if step else None, error='%s: %s'%(type(error).__name__, str(error)[:300]),
                    where='%s line %d: %s'%(Path(where[-1].filename).name, where[-1].lineno, (where[-1].line or '')[:120]) if where else None,
                    printed=text.getvalue()[-300:])
        note['changed'] = True
        if can_undo:
            # The state before is a step of its own, so one step back from a new one lands exactly there.
            bpy.ops.ed.undo_push(message='Rebuild stopped')
            bpy.ops.ed.undo()
            note['changed'] = False
        return note
    if can_undo:
        bpy.ops.ed.undo_push(message='Paintdrop rebuild')
    out = dict(state='applied', seconds=round(sum(times.values()), 1), steps=times)
    printed = text.getvalue().strip()
    if design.get('detail') and printed:
        out['printed'] = printed[-1500:]
    if data.get('parts'):
        out['parts'] = data['parts']
    return out
