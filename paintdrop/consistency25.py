"""Reference sheet, model and game picture kept alike: one call each, short answers."""
import json
from pathlib import Path

import bpy
import numpy as np

from . import keep24, look25, match25, picture24, sheets25, swatches

READS = ('read_sheet', 'compare_sheet', 'guide', 'check_picture')
WRITES = ('place_sheets', 'sheet_look')
ACTIONS = READS+WRITES
BASE = 'parts character hide '
KNOWN = dict(
    place_sheets=BASE+'sheets sheet name front gap trace opacity',
    read_sheet=BASE+'sheet crops angles tolerance save show',
    sheet_look=BASE+'sheet crops angles tolerance save on',
    compare_sheet=BASE+'sheet crops angles tolerance shown shown_crops shown_angles tune save picture',
    guide=BASE+'folder angles pose elevation front change keep height shading paper',
    check_picture='picture folder original may_change box restore')
TONES = ('shade', 'main', 'light')


def hexed(rows):
    return [{k: swatches.to_hex(r[k]) for k in ('own', *TONES)} for r in rows if 'main' in r]


def light_of(edge):
    return dict(outer=swatches.to_hex(edge['outer']), inner=swatches.to_hex(edge['inner']), wide=edge['width'], broken=edge['broken'], side=edge['side']) if edge else None


def keep(found, edge, figure):
    """The reading stays on the materials and goes with the file."""
    count = 0
    for mat in figure.materials:
        rows = hexed(found.get(mat.name if mat else '', []))
        if mat and rows and not mat.library:
            mat[look25.KEY] = json.dumps(dict(tones=rows, edge=light_of(edge)), separators=(',', ':'))
            count += 1
    return count


def export(path, figure, strokes):
    """What a game's shader needs: tones by material name, one edge light, the strokes."""
    path = Path(bpy.path.abspath(path))
    if path.suffix.lower()!='.json' or not path.parent.is_dir():
        raise ValueError('Save as .json in an existing folder')
    tones, edge = {}, None
    for mat in figure.materials:
        data = look25.stored(mat)
        if data:
            tones[mat.name], edge = data['tones'], edge or data.get('edge')
    path.write_text(json.dumps(dict(edge=edge, strokes=strokes, tones=tones), indent=1, ensure_ascii=False), 'utf8')
    return str(path)


def own_materials(objects):
    """Measuring needs the artist's own colours, not the look."""
    class Off:
        def __enter__(self):
            self.on = [o for o in objects if look25.WAS in o]
            look25.switch(self.on, False)
        def __exit__(self, *_):
            if self.on:
                look25.switch(self.on, True)
    return Off()


def report(views):
    return [dict(angle=round(v['angle']), overlap=round(v['overlap'], 3)) for v in views]


def trimmed(view, picture=None):
    """The figure without the empty paper beside it."""
    x = np.flatnonzero(view['want'].any(0))
    picture = view['picture'] if picture is None else picture
    return picture[:, max(0, x[0]-14):x[-1]+15] if len(x) else picture


def sheet_of(cells, note, most=2000):
    a = np.concatenate(cells, 1)
    step = max(1, -(-a.shape[1]//most))
    return picture24.answer(a[::step, ::step][::-1], note)


def read(d, objects):
    if not d.get('sheet'):
        raise ValueError('Name the sheet: a file, or a picture object in the scene')
    found, edge, strokes, figure, views = match25.measure(d, match25.Figure(objects))
    return found, edge, strokes, figure, views


def words(found):
    return {k: [' '.join(r[t] for t in TONES) for r in hexed(rows)] for k, rows in found.items() if hexed(rows)}


def read_sheet(d, write):
    objects = picture24.parts_of(d)
    with own_materials(objects):
        found, edge, strokes, figure, views = read(d, objects)
        note = dict(state='read', views=report(views), tones=words(found), edge=light_of(edge), strokes=strokes,
                    unread=[k for k, rows in found.items() if not hexed(rows)])
        if write:
            note['stored'] = keep(found, edge, figure)
            if d.get('save'):
                note['file'] = export(d['save'], figure, strokes)
    if d.get('show'):
        cells = []
        for v in views:
            read_ = v['picture']*.3
            for m in v.get('masks', {}).values():
                read_[m] = v['picture'][m]
            cells += [trimmed(v), trimmed(v, v['drawn']['colour']+(v['drawn']['kind']<0)[:, :, None]*.3), trimmed(v, read_)]
        return sheet_of(cells, dict(note, order='per view: sheet, model, what was read'))
    return note


def sheet_look(d):
    objects = picture24.parts_of(d)
    if d.get('on') is False:
        return dict(state='off', materials=look25.switch(objects, False))
    note = {}
    if d.get('sheet'):
        note = read_sheet({k: v for k, v in d.items() if k!='on'}, True)
    count = look25.switch(objects, True)
    if not count:
        raise ValueError('These parts have no sheet colours yet. Give the sheet once')
    return dict(note, state='on', materials=count)


def model_views(objects, views, high=match25.HIGH):
    """The model as the viewport shows it, from the same sides and in the same place as on the sheet, on the sheet's paper."""
    window, area, region = picture24.viewport()
    out = []
    p = picture24.corners(objects)
    middle = (p.max(0)+p.min(0))/2
    with picture24.shaded(area.spaces.active, 'material'):
        for v in views:
            cx, low, tall = v['drawn']['frame']
            wide = v['picture'].shape[1]
            d, r, u = picture24.axes(v['angle'], 0)
            center = r*cx+u*(low+tall/2)+d*(middle@d)
            a = picture24.shoot(center, v['angle'], 0, tall*wide/high, tall, wide, high, False)[::-1]
            alpha = a[:, :, 3:].clip(0, 1)
            paper = np.median(v['picture'][~v['want']], 0) if (~v['want']).any() else np.full(3, .46)
            out.append(a[:, :, :3]*alpha+paper*(1-alpha))
    return out


def compare_sheet(d, write):
    """How far every material is from the sheet, in the sheet's own light. shown: a picture from the game instead of the viewport."""
    objects = picture24.parts_of(d)
    with own_materials(objects):
        found, edge, strokes, figure, views = read(d, objects)
    with keep24.kept():
        picture24.alone(objects)
        before, other = look25.is_on(objects), None
        if d.get('shown'):
            game = picture24.load(d['shown'])
            crops = d.get('shown_crops') or [[i/len(views)+.001, 0, (i+1)/len(views)-.001, 1] for i in range(len(views))]
            other = dict(sheet=game, crops=crops, angles=d.get('shown_angles') or [v['angle'] for v in views])
        else:
            if not before and any(look25.stored(s.material) for o in objects for s in o.material_slots):
                look25.switch(objects, True)
            try:
                look = model_views(objects, views)
            finally:
                if not before:
                    look25.switch(objects, False)
            seen = [dict(angle=v['angle'], overlap=1., picture=p.astype(np.float32), want=v['drawn']['kind']>=0, drawn=v['drawn']) for v, p in zip(views, look)]
        shown, light, _, _, seen = match25.measure(other, figure, seen) if other is None else match25.measure(other, figure)
        rows = []
        for name, theirs in found.items():
            for a in theirs:
                b = next((r for r in shown.get(name, []) if 'main' in r and np.linalg.norm(match25.lab(r['own'])-match25.lab(a['own']))<6), None)
                if 'main' in a and b:
                    rows.append(dict(material=name, **(dict(pigment=swatches.to_hex(a['own'])) if len(theirs)>1 else {}), off=[round(float(np.linalg.norm(match25.lab(a[t])-match25.lab(b[t]))), 1) for t in TONES],
                                     sheet=' '.join(swatches.to_hex(a[t]) for t in TONES), shown=' '.join(swatches.to_hex(b[t]) for t in TONES)))
        rows.sort(key=lambda r: -max(r['off']))
        note = dict(views=report(views), mean=[round(float(np.mean([r['off'][i] for r in rows])), 1) for i in range(3)] if rows else None, materials=rows,
                    edge=dict(sheet=light_of(edge), shown=light_of(light)))
        if d.get('tune') and write:
            told = {m.name: [{k: swatches.from_hex(v) for k, v in r.items()} for r in look25.stored(m)['tones']] for m in figure.materials if look25.stored(m)}
            if not told:
                raise ValueError('Nothing to tune yet. Use sheet_look with the sheet first')
            for name, new in match25.closer(told, found, shown).items():
                mat = bpy.data.materials[name]
                mat[look25.KEY] = json.dumps(dict(look25.stored(mat), tones=[{k: swatches.to_hex(v) for k, v in r.items()} for r in new]), separators=(',', ':'))
            note['tuned'] = len(told)
            if before:
                look25.switch(objects, True)
        if write and d.get('save'):
            note['file'] = export(d['save'], figure, strokes)
    if d.get('picture') is False:
        return note
    cells = []
    for v, s in zip(views, seen):
        cells += [trimmed(v), trimmed(s)]
    return sheet_of(cells, dict(note, order='per view: sheet, shown'))


def dispatch(data):
    from . import live, wardrobe21, after
    action, d = data['action'], dict(data.get('design') or {})
    if data.get('object'):
        d.setdefault('parts', [data['object']])
    if data.get('parts') and action!='check_picture':
        d.setdefault('parts', data['parts'])
    known = KNOWN[action].split()
    odd = sorted(set(d)-set(known))
    if odd:
        raise ValueError('%s does not know %s. It takes %s'%(action, ', '.join(odd), ', '.join(known)))
    if live.busy():
        return dict(state='busy', note='Finish the stroke first')
    if bpy.context.mode!='OBJECT' and action!='check_picture':
        return dict(state='busy', note='This needs Object Mode')
    if action=='guide':
        return sheets25.write_guide(d)
    if action=='check_picture':
        return sheets25.check_picture(d)
    changes = action in WRITES or action=='read_sheet' or d.get('tune') or d.get('save')
    work = dict(place_sheets=lambda: sheets25.place(d), read_sheet=lambda: read_sheet(d, True), sheet_look=lambda: sheet_look(d),
                compare_sheet=lambda: compare_sheet(d, bool(changes)))[action]
    if not changes:
        return work()
    out = wardrobe21.change(work)
    if out.get('state')!='applied':
        return out
    after.revision -= 1
    return out['result']
