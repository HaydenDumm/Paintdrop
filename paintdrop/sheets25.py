"""Reference sheets in the scene, guide pictures for an image generator, and the check of what comes back."""
import json
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

from . import keep24, look25, match25, picture24, swatches

PICTURES = ('.png', '.jpg', '.jpeg', '.webp')
HOME = 'Reference | '


def files_of(design):
    names = design.get('sheets') or design.get('sheet')
    names = [names] if isinstance(names, str) else list(names or [])
    out = []
    for name in names:
        path = Path(bpy.path.abspath(name))
        if path.is_dir():
            out += sorted(p for p in path.iterdir() if p.suffix.lower() in PICTURES)
        elif path.is_file() and path.suffix.lower() in PICTURES:
            out.append(path)
        else:
            raise ValueError('No picture or folder at %s'%name)
    if not 1<=len(out)<=12:
        raise ValueError('Give one to twelve pictures, or their folder')
    return out


def kind_of(sheet, tolerance=.075):
    """'body' for standing figures side by side, 'head' for heads side by side, else 'picture'. With the boxes of the figures."""
    H, W = sheet.shape[:2]
    boxes = picture24.figures(sheet, tolerance)
    if 2<=len(boxes)<=5:
        slim = np.median([(b[3]-b[1])*H/((b[2]-b[0])*W) for b in boxes])
        # Parts of a props sheet come in all heights, views of one figure do not.
        tall = [b[3]-b[1] for b in boxes]
        if max(tall)<min(tall)*1.12:
            return ('body' if slim>1.75 else 'head' if slim>.7 else 'picture'), boxes
    return 'picture', boxes


def collection(name):
    found = bpy.data.collections.get(HOME+name)
    if not found:
        found = bpy.data.collections.new(HOME+name)
        bpy.context.scene.collection.children.link(found)
        found.hide_render = True
    return found


def board(home, name, image, at, wide, high, facing, opacity=1., aligned=False):
    """An image empty whose lower left corner, as one looks at it, is at `at`."""
    o = bpy.data.objects.get(name)
    if o is None or o.type!='EMPTY':
        o = bpy.data.objects.new(name, None)
        home.objects.link(o)
    o.empty_display_type = 'IMAGE'
    o.data = image
    o.empty_image_offset = (0., 0.)
    o.empty_display_size = max(wide, high)
    o.empty_image_side = 'FRONT'
    o.show_empty_image_only_axis_aligned = aligned
    o.empty_image_depth = 'FRONT' if aligned else 'DEFAULT'
    o.use_empty_image_alpha = opacity<1
    o.color[3] = opacity
    d, r, u = picture24.axes(facing, 0)
    o.matrix_world = Matrix(((r[0], u[0], d[0], at[0]), (r[1], u[1], d[1], at[1]), (r[2], u[2], d[2], at[2]), (0, 0, 0, 1)))
    o.hide_render = True
    return o


def same_file(image, path):
    own = Path(bpy.path.abspath(image.filepath or '?'))
    return own.resolve()==path.resolve() or own.name==path.name and not own.is_file()


def place(design, write=True):
    """design: sheets (files or a folder), parts or character, name, front (degrees the model faces: 0 is -Y, 180 is +Y), gap, trace.
    Pictures that somebody already placed by hand stay where they are.
    Body sheets stand beside the model at its own height with the feet on its floor, heads and props in a row behind them.
    trace also lays front, side and back over the model, each visible only when looking straight from that side."""
    paths = files_of(design)
    objects = picture24.parts_of(design)
    p = picture24.corners(objects)
    low, tall, name = float(p[:, 2].min()), float(np.ptp(p[:, 2])), design.get('name') or design.get('character') or 'Model'
    figure, front = None, design.get('front')
    sheets = []
    for path in paths:
        a = picture24.load(str(path))
        sheets.append((path, a, *kind_of(a)))
    # Two tall weapons beside each other look like two figures. Only what lies on the model is a body sheet.
    wide_ = int(match25.HIGH*1.1)
    for i, (path, a, kind, boxes) in enumerate(sheets):
        if kind!='body':
            continue
        figure = figure or match25.Figure(objects)
        picture, want = match25.view_of(a, boxes[0], match25.HIGH, wide_, .075)
        if front is None:
            _, turn, score, _ = match25.nearest_side(figure, picture, want, 0, match25.HIGH, wide_)
        else:
            turn, (score, _) = float(front), match25.registered(figure, float(front), want, match25.HIGH, wide_)
        if score<.55:
            sheets[i] = (path, a, 'picture', boxes)
        else:
            front = float(turn)
    order = dict(body=0, head=1, picture=2)
    sheets.sort(key=lambda s: order[s[2]])
    front = float(front or 0)%360
    traced = False
    d, r, u = picture24.axes(front, 0)
    middle = (p.max(0)+p.min(0))/2
    across = p@r
    plan, x, gap = [], float(across.min())-tall*float(design.get('gap', .08)), tall*.04
    for path, a, kind, boxes in sheets:
        H, W = a.shape[:2]
        if kind=='body':
            top, foot = min(b[1] for b in boxes), max(b[3] for b in boxes)
            high = tall/(foot-top)
            floor = low-(1-foot)*high
        else:
            high = tall*(.55 if kind=='head' else 1.)
            floor = low+(tall*.45 if kind=='head' else 0.)
        wide = high*W/H
        x -= wide
        plan.append(dict(file=path.name, kind=kind, views=len(boxes) if kind!='picture' else 0, height=round(high, 3)))
        there = next((o for o in bpy.context.scene.objects if o.type=='EMPTY' and o.data and 'kind' not in o and same_file(o.data, path)), None)
        if there:                                 # somebody put it where they want it
            plan[-1].update(object=there.name, note='already in the scene, left where it is')
            x += wide+gap
        elif write:
            image = bpy.data.images.load(str(path), check_existing=True)
            at = r*x+d*(middle@d)+u*floor
            o = board(collection(name), 'Ref | %s | %s'%(name, path.stem)[:63], image, at, wide, high, front)
            o['kind'] = kind
            plan[-1]['object'] = o.name
        x -= gap
        if kind=='body' and design.get('trace') and not traced:
            traced = True
            for box, turn in zip(boxes, match25.VIEWS[len(boxes)]):
                angle = (front+turn)%360
                picture, want = match25.view_of(a, box, match25.HIGH, wide_, .075)
                score, (cx, floor_, tall_) = match25.registered(figure, angle, want, match25.HIGH, wide_)
                if not write:
                    continue
                filled = np.flatnonzero(want.any(0))
                x0, x1 = max(0, filled[0]-4), min(wide_, filled[-1]+5)       # only as wide as the figure, so its frame is no nuisance
                label = 'Trace | %s | %s'%(name, {0: 'front', 90: 'side', 180: 'back'}.get(turn, str(turn)))
                image = bpy.data.images.get(label) or bpy.data.images.new(label, int(x1-x0), match25.HIGH, alpha=True)
                if tuple(image.size)!=(x1-x0, match25.HIGH):
                    image.scale(int(x1-x0), match25.HIGH)
                image.pixels.foreach_set(np.dstack([picture, want.astype(np.float32)])[::-1, x0:x1].astype(np.float32).ravel())
                image.update(); image.pack()
                d_, r_, u_ = picture24.axes(angle, 0)
                unit = tall_/match25.HIGH
                size = (x1-x0)*unit
                at = r_*(cx+(x0-wide_/2)*unit)+d_*(middle@d_)+u_*floor_
                board(collection(name), label, image, at, size, tall_, angle, float(design.get('opacity', .45)), True)
                plan[-1].setdefault('traced', []).append(dict(angle=round(angle), overlap=round(float(score), 3)))
        a = None
    return dict(front=round(front), sheets=plan, collection=HOME+name)


# ---- guide pictures ----

def spread(count):
    """Flat colours that stay apart from their neighbours."""
    import colorsys
    return np.array([colorsys.hsv_to_rgb((i*.61803)%1, (.85, .55, 1.)[i%3], (1., .8, .6)[i//3%3]) for i in range(count)], np.float32)


def outline(ids, depth, normal, unit):
    """Where one part ends, and where a part passes in front of itself. unit: size of one pixel."""
    line = np.zeros(ids.shape, bool)
    d, away = np.nan_to_num(depth, nan=0.), np.maximum(np.abs(normal[:, :, 2]), .05)
    for axis in (0, 1):
        other = np.roll(ids, -1, axis)
        line |= ids!=other
        slope = np.abs(normal[:, :, 1-axis])/away*unit                 # how far a leaning surface goes back within a pixel
        slope = np.maximum(slope, np.roll(slope, -1, axis))
        line |= (ids==other)&(ids>=0)&(np.abs(d-np.roll(d, -1, axis))>slope*4+unit*9)
    line[0] = line[-1] = line[:, 0] = line[:, -1] = False
    return line


def save(path, rgb):
    path.write_bytes(picture24.png(np.asarray(rgb, np.float32)[::-1]))


def write_guide(design):
    """design: parts or character, folder, angles, pose, elevation, front, change (what the new picture may change), keep, height.
    Writes 1 model.png, 2 outline.png, 3 parts.png, prompt.txt and guide.json into the folder."""
    if not design.get('folder'):
        raise ValueError('Name a folder for the guide pictures')
    folder = Path(bpy.path.abspath(design['folder']))
    if not folder.parent.is_dir():
        raise ValueError('No folder at %s'%folder.parent)
    high = int(np.clip(design.get('height', 1024), 400, 1600))
    front, elevation = float(design.get('front', 0)), float(design.get('elevation', 0))
    asked = picture24.angles_of(design) if design.get('angles') else [0, 90, 180]
    angles = [(a+front)%360 for a in asked]
    paper = np.array(swatches.from_hex(design.get('paper', '#777472')), np.float32)
    window, area, region = picture24.viewport()
    with keep24.kept():
        objects = picture24.parts_of(design)
        picture24.alone(objects)
        if design.get('pose'):
            missing = keep24.pose(keep24.rig_of(objects), design['pose'])
            if missing:
                raise ValueError('The rig has no bones %s'%', '.join(missing[:6]))
        figure = match25.Figure(objects)
        body = int(high*.94)
        shots = []
        frames = []
        for a in angles:
            _, r, u = picture24.axes(a, elevation)
            x, y = figure.v@r, figure.v@u
            frames.append(((x.min()+x.max())/2, y.min(), np.ptp(y), np.ptp(x)))
        tall = max(f[2] for f in frames)
        unit = tall/body                                             # Blender units per pixel, the same in every view
        wide = int(max(f[3] for f in frames)/unit)+int(high*.10)
        low = min(f[1] for f in frames)
        middle = picture24.corners(objects); middle = (middle.max(0)+middle.min(0))/2
        with picture24.shaded(area.spaces.active, design.get('shading', 'material')):
            for a, f in zip(angles, frames):
                frame = (f[0], low-(high-body)/2*unit, high*unit)
                drawn = figure.draw(a, high, wide, frame, elevation)
                d, r, u = picture24.axes(a, elevation)
                center = r*f[0]+u*(frame[1]+frame[2]/2)+d*(middle@d)
                look = picture24.shoot(center, a, elevation, wide*unit, high*unit, wide, high, False)[::-1]
                alpha = look[:, :, 3:].clip(0, 1)
                shots.append((drawn, look[:, :, :3]*alpha+paper*(1-alpha)))
    folder.mkdir(exist_ok=True)
    join = lambda rows: np.concatenate(rows, 1)
    ids = join([s[0]['part'] for s in shots])
    model = join([s[1] for s in shots])
    line = join([outline(s[0]['part'], s[0]['depth'], s[0]['normal'], unit) for s in shots])
    save(folder/'1 model.png', model)
    save(folder/'2 outline.png', np.repeat((~line)[:, :, None], 3, 2))
    colours = spread(len(figure.parts))
    flat = np.where(ids[:, :, None]>=0, colours[ids.clip(0)], 1.)
    save(folder/'3 parts.png', flat)
    parts = {}
    for i, name in enumerate(figure.parts):
        on = ids==i
        if on.sum()>=30:
            parts[name] = dict(id=i, colour=swatches.to_hex(colours[i]), main=swatches.to_hex(np.median(model[on], 0)), pixels=int(on.sum()))
    names = {0: 'front', 90: 'left side of the figure', 180: 'back', 270: 'right side of the figure', 40: 'three-quarter'}
    keep = design.get('keep') or 'the face, the body, the hair, every garment, buckle and strap, all colours and all proportions'
    change = design.get('change')
    prompt = '\n'.join([
        'Picture 1 is the finished design, rendered from the game model. Picture 2 is its outline and picture 3 its parts, one flat colour each. Any further picture shows only the painting style.',
        'Change only this: %s.'%change.strip().rstrip('.') if change else 'Change nothing in the design. Paint the same figure in the style of the reference picture.',
        '%s exactly as in picture 1: %s.'%('Everything else stays' if change else 'Keep', keep.strip().rstrip('.')),
        'Keep the camera, the size and the place of every figure (%s), so that the new picture lies exactly over picture 2.'%', '.join(names.get(round(a), '%d degrees'%a) for a in asked),
        'Colours: %s.'%', '.join('%s %s'%(k.replace('_', ' '), v['main']) for k, v in sorted(parts.items(), key=lambda i: -i[1]['pixels'])[:14]),
        'Plain background %s, no text, no extra parts, nothing left out.'%swatches.to_hex(paper), ''])
    (folder/'prompt.txt').write_text(prompt, 'utf8')
    (folder/'guide.json').write_text(json.dumps(dict(size=[model.shape[1], high], paper=swatches.to_hex(paper), angles=[round(a) for a in angles], parts=parts, view=wide), ensure_ascii=False), 'utf8')
    np.save(folder/'parts.npy', ids.astype(np.int16))
    small = max(1, math.ceil(model.shape[1]/1800))
    return picture24.answer(np.concatenate([model, np.repeat((~line)[:, :, None], 3, 2).astype(np.float32), flat], 0)[::small, ::small][::-1],
                            dict(folder=str(folder), files=['1 model.png', '2 outline.png', '3 parts.png', 'prompt.txt'], parts=len(parts)))


def grown(mask, times):
    return ~match25.shrunk(~mask, times)


def soft(mask, radius):
    a = mask.astype(np.float32)
    k = np.ones(2*radius+1, np.float32)/(2*radius+1)
    for axis in (0, 1):
        a = np.apply_along_axis(lambda row: np.convolve(np.pad(row, radius, 'edge'), k, 'valid'), axis, a)
    return a


def check_picture(design):
    """design: picture, folder (of the guide), original (default: the guide's own picture), may_change [parts] or box, restore (file).
    Says per part how far its colour and outline moved. With restore, everything that may not change comes back from the original."""
    folder = Path(bpy.path.abspath(design.get('folder') or ''))
    if not (folder/'guide.json').is_file():
        raise ValueError('That folder holds no guide. Make one with guide first')
    guide = json.loads((folder/'guide.json').read_text('utf8'))
    ids = np.load(folder/'parts.npy')
    high, wide = ids.shape
    first = picture24.load(str(design.get('original') or folder/'1 model.png'))
    new = picture24.load(design['picture'])
    ratio = (new.shape[1]/new.shape[0])/(wide/high)
    if not .97<ratio<1.03:
        raise ValueError('The picture has another shape (%d x %d) than the guide (%d x %d). Ask for the same format'%(new.shape[1], new.shape[0], wide, high))
    fit = lambda a: a if a.shape[:2]==(high, wide) else picture24.smaller(a, high, wide).astype(np.float32)
    first, new = fit(first), fit(new)
    view = guide['view']
    cells = [slice(i, i+view) for i in range(0, wide, view)]
    allowed = np.zeros((high, wide), bool)
    for part in design.get('may_change') or []:
        if part not in guide['parts']:
            raise ValueError('The guide has no part %s. It has %s'%(part, ', '.join(guide['parts'])))
        allowed |= ids==guide['parts'][part]['id']
    if design.get('box'):
        x0, y0, x1, y1 = np.clip(design['box'], 0, 1)
        allowed[int(y0*high):int(y1*high), int(x0*wide):int(x1*wide)] = True
    views = []
    for i, cell in enumerate(cells):
        own = ids[:, cell]>=0
        got = picture24.solid(picture24.figure_mask(new[:, cell]))
        views.append(dict(angle=guide['angles'][i], overlap=round(float((own&got).sum()/max(1, (own|got).sum())), 3)))
    space = match25.lab(first), match25.lab(new)
    far = np.linalg.norm((space[0]-space[1])*[.6, 1, 1], axis=2)
    rows = []
    for name, part in guide['parts'].items():
        on = ids==part['id']
        inside = match25.shrunk(on, 2)
        inside = inside if inside.sum()>40 else on
        a, b = (np.median(s[inside], 0) for s in space)
        off = float(np.linalg.norm(a-b))
        lost = float((far[inside]>26).mean())
        rows.append(dict(part=name, colour=round(off, 1), changed=round(lost, 2)))
        if (off>9 or lost>.35) and not (allowed&on).any():
            rows[-1]['look'] = 'missing or redrawn' if lost>.6 else 'other colour' if off>9 else 'partly redrawn'
    keep = ~grown(allowed, 3)
    note = dict(views=views, wrong=sorted((r for r in rows if 'look' in r), key=lambda r: -r['changed'])[:12], parts=len(rows),
                changed_outside=round(float((far[keep]>12).mean()), 3), ok=all(v['overlap']>.94 for v in views) and not any('look' in r for r in rows))
    if design.get('restore'):
        if not allowed.any():
            raise ValueError('Say what may change: may_change with parts, or box. Everything else is put back')
        a = soft(grown(allowed, 5), 3)[:, :, None]
        mended = new*a+first*(1-a)
        path = Path(bpy.path.abspath(design['restore']))
        if path.suffix.lower()!='.png' or not path.parent.is_dir():
            raise ValueError('Save the mended picture as .png in an existing folder')
        save(path, mended)
        note.update(restored=str(path), untouched=round(float((a[:, :, 0]==0).mean()), 3))
        new = mended
    marked = new*.55
    marked[(far>18)&keep] = (1., .16, .12)
    small = max(1, math.ceil(wide*3/2400))
    return picture24.answer(np.concatenate([first, new, marked], 1)[::small, ::small][::-1], dict(note, order='original, new picture, changes in red'))
