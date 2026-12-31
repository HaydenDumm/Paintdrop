"""Pictures from any side without moving the artist's viewport, and a reference sheet beside the model at the same height."""
import base64
import contextlib
import json
import math
from pathlib import Path
import struct
import zlib

import bpy
import gpu
import numpy as np
from mathutils import Matrix, Vector

from . import keep24

WIDEST = 2400
SIDES = {'front': 0, 'three': 40, 'left': 90, 'back': 180, 'right': 270}


def png(pixels):
    """Bottom-up RGB(A) in 0..1 as PNG bytes, without creating an image in the file."""
    a = np.clip(np.nan_to_num(pixels[::-1, :, :3])*255+.5, 0, 255).astype(np.uint8)
    h, w = a.shape[:2]
    rows = a.reshape(h, w*3).copy()
    rows[:, 3:] -= a.reshape(h, w*3)[:, :-3]
    data = np.hstack([np.ones((h, 1), np.uint8), rows]).tobytes()
    chunk = lambda kind, body: struct.pack('>I', len(body))+kind+body+struct.pack('>I', zlib.crc32(kind+body))
    return (b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
            +chunk(b'IDAT', zlib.compress(data, 5))+chunk(b'IEND', b''))


def answer(pixels, note, save=None, file_only=False):
    data = png(pixels)
    if save:
        path = Path(bpy.path.abspath(save))
        if path.suffix.lower()!='.png' or not path.parent.is_dir():
            raise ValueError('Save as .png in an existing folder')
        path.write_bytes(data)
        note = dict(note, file=str(path))
    if file_only and save:
        return dict(state='saved', **note)
    return dict(type='image', media_type='image/png', data=base64.b64encode(data).decode(),
                note=json.dumps(note, separators=(',', ':'), ensure_ascii=False))


def corners(objects):
    deps = bpy.context.evaluated_depsgraph_get()
    rows = [o.evaluated_get(deps).matrix_world@Vector(c) for o in objects for c in o.evaluated_get(deps).bound_box]
    if not rows:
        raise ValueError('Nothing visible to show')
    return np.array(rows)


def axes(angle, elevation):
    """Unit vectors towards the camera, to its right and up. Angle 0 looks at the front (-Y), 90 at the model's left (+X)."""
    a, e = math.radians(angle), math.radians(elevation)
    d = np.array([math.sin(a)*math.cos(e), -math.cos(a)*math.cos(e), math.sin(e)])
    r = np.array([math.cos(a), math.sin(a), 0.])
    return d, r, np.cross(d, r)


def viewport():
    found = [(w, a) for w in bpy.context.window_manager.windows for a in w.screen.areas if a.type=='VIEW_3D']
    if not found:
        raise ValueError('Open a 3D viewport in Blender. Pictures use its shading')
    window, area = max(found, key=lambda x: x[1].width*x[1].height)
    return window, area, next(r for r in area.regions if r.type=='WINDOW')


@contextlib.contextmanager
def shaded(space, shading):
    s = space.shading
    old, overlays, gizmo = s.type, space.overlay.show_overlays, space.show_gizmo
    solid = {k: getattr(s, k) for k in ('light', 'color_type', 'show_cavity', 'show_shadows', 'show_xray', 'show_object_outline')}
    try:
        space.overlay.show_overlays = False
        space.show_gizmo = False
        if shading in ('solid', 'clay', 'mask'):
            s.type = 'SOLID'
            s.light = 'FLAT' if shading=='mask' else 'STUDIO'
            s.color_type = 'SINGLE' if shading!='solid' else 'MATERIAL'
            s.show_cavity, s.show_shadows, s.show_xray, s.show_object_outline = shading!='mask', False, False, False
        elif shading in ('material', 'rendered'):
            s.type = shading.upper()
        elif shading:
            raise ValueError('Shading is material, rendered, solid, clay or mask')
        elif s.type=='WIREFRAME':
            s.type = 'MATERIAL'
        yield
    finally:
        for k, v in solid.items():
            setattr(s, k, v)
        s.type = old
        space.overlay.show_overlays, space.show_gizmo = overlays, gizmo


def shoot(center, angle, elevation, width, height, w, h, background=True):
    """One orthographic picture, rows bottom-up. Call inside shaded()."""
    window, area, region = viewport()
    d, r, u = axes(angle, elevation)
    reach = max(width, height)*2+1
    view = Matrix.Translation(Vector(center)+Vector(d)*reach)@Matrix(((r[0], u[0], d[0], 0), (r[1], u[1], d[1], 0), (r[2], u[2], d[2], 0), (0, 0, 0, 1)))
    n, f = reach*.05, reach*2.
    lens = Matrix(((2/width, 0, 0, 0), (0, 2/height, 0, 0), (0, 0, -2/(f-n), -(f+n)/(f-n)), (0, 0, 0, 1)))
    target = gpu.types.GPUOffScreen(w, h, format='RGBA8')
    try:
        with bpy.context.temp_override(window=window, area=area, region=region):
            target.draw_view3d(bpy.context.scene, bpy.context.view_layer, area.spaces.active, region, view.inverted(), lens,
                               do_color_management=True, draw_background=background)
        data = target.texture_color.read()
        data.dimensions = w*h*4
        return np.array(data, dtype=np.float32).reshape(h, w, 4)/255.
    finally:
        target.free()


def alone(objects):
    """Hide the other visible things. Call inside kept(). An object the artist is sculpting stays."""
    layer = bpy.context.view_layer
    busy = layer.objects.active if bpy.context.mode!='OBJECT' else None
    want = set(objects)
    for o in layer.objects:
        if o not in want and o!=busy and o.visible_get() and o.type in ('MESH', 'CURVE', 'SURFACE', 'META', 'FONT', 'EMPTY', 'VOLUME', 'CURVES', 'POINTCLOUD'):
            o.hide_set(True)
    layer.update()


def parts_of(design):
    objects = keep24.chosen(design)
    away = set(keep24.named(design['hide'])) if design.get('hide') else set()
    objects = [o for o in objects if o not in away]
    if not objects:
        raise ValueError('Nothing visible to show')
    return objects


def angles_of(design):
    value = design.get('angles', [0, 40, 90, 180])
    out = [float(SIDES[a] if isinstance(a, str) and a in SIDES else a) for a in ([value] if isinstance(value, (int, float, str)) else value)]
    if not 1<=len(out)<=8 or not all(map(math.isfinite, out)):
        raise ValueError('Use one to eight angles: degrees, or front, three, left, back, right')
    return out


def frame(objects, design, angles, elevation):
    if design.get('center') is not None:
        center = np.array(design['center'], float)
        size = float(design.get('size', .5))
        if center.shape!=(3,) or not np.isfinite(center).all() or not 0<size<1e5:
            raise ValueError('A close view needs center [x,y,z] and size, the width in Blender units')
        return center, size, size*float(design.get('tall', 1.))
    p = corners(objects)
    center = (p.min(0)+p.max(0))/2
    wide = high = 1e-6
    for a in angles:
        _, r, u = axes(a, elevation)
        wide = max(wide, 2*np.abs((p-center)@r).max())
        high = max(high, 2*np.abs((p-center)@u).max())
    return center, wide*1.08, high*1.04


def picture(design):
    """design: parts, hide, angles, elevation, center+size for a close view, pose, shading, height, save, file_only."""
    angles = angles_of(design)
    elevation = float(design.get('elevation', 4))
    pixels = int(np.clip(design.get('height', 720), 120, 1600))
    window, area, region = viewport()
    note = {}
    with keep24.kept():
        objects = parts_of(design)
        if design.get('parts') or design.get('character') or design.get('hide'):
            alone(objects)
        if design.get('pose'):
            missing = keep24.pose(keep24.rig_of(objects), design['pose'])
            if missing:
                note['missing_bones'] = missing
        center, wide, high = frame(objects, design, angles, elevation)
        w = pixels*wide/high
        scale = min(1., WIDEST/(w*len(angles)))
        w, h = max(8, int(w*scale)), max(8, int(pixels*scale))
        with shaded(area.spaces.active, design.get('shading')):
            sheet = np.concatenate([shoot(center, a, elevation, wide, high, w, h) for a in angles], 1)
    note.update(angles=[round(a) for a in angles], parts=len(objects))
    if design.get('pose'):
        note['pose'] = design['pose'] if isinstance(design['pose'], str) else 'custom'
    return answer(sheet, note, design.get('save'), design.get('file_only'))


# ---- a reference sheet beside the model ----

def load(path):
    """Top-down RGB of a picture on disk or of an image object in the scene."""
    image, mine = None, False
    o = bpy.data.objects.get(path)
    if o and o.type=='EMPTY' and o.data:
        image = o.data
    else:
        file = Path(bpy.path.abspath(path))
        if not file.is_file():
            raise ValueError('No sheet at %s'%path)
        image, mine = bpy.data.images.load(str(file), check_existing=False), True
    try:
        w, h = image.size
        if not 0<w*h<=64_000_000:
            raise ValueError('Cannot read the sheet')
        a = np.empty(w*h*4, np.float32)
        image.pixels.foreach_get(a)
        a = a.reshape(h, w, 4)[::-1]
        return a[:, :, :3]*a[:, :, 3:]+.35*(1-a[:, :, 3:]) if (a[:, :, 3]<.99).any() else a[:, :, :3].copy()
    finally:
        if mine:
            bpy.data.images.remove(image)


def smaller(a, h, w):
    """Area average, good enough for both masks and pictures."""
    H, W = a.shape[:2]
    if h>=H or w>=W:
        a = a.astype(np.float32)
        for axis, (new, old) in enumerate(((h, H), (w, W))):
            at = np.clip((np.arange(new)+.5)*old/new-.5, 0, old-1)
            low = at.astype(int)
            t = (at-low).reshape([-1 if i==axis else 1 for i in range(a.ndim)]).astype(np.float32)
            a = np.take(a, low, axis)*(1-t)+np.take(a, np.minimum(low+1, old-1), axis)*t
        return a
    ys, xs = np.linspace(0, H, h+1).astype(int), np.linspace(0, W, w+1).astype(int)
    out = np.add.reduceat(np.add.reduceat(a.astype(np.float64), ys[:-1], 0), xs[:-1], 1)
    area = np.diff(ys)[:, None]*np.diff(xs)[None]
    return (out/(area if a.ndim==2 else area[:, :, None])).astype(np.float32)


def solid(mask):
    """Background is what can be reached from the border. Dark cloth on a dark sheet leaves holes otherwise."""
    free = ~np.pad(mask, 1)
    out = np.zeros_like(free)
    out[0] = out[-1] = out[:, 0] = out[:, -1] = True
    count = -1
    while count!=out.sum():
        count = out.sum()
        for _ in range(12):
            g = out.copy()
            g[1:] |= out[:-1]; g[:-1] |= out[1:]; g[:, 1:] |= out[:, :-1]; g[:, :-1] |= out[:, 1:]
            out = g&free
    return ~out[1:-1, 1:-1]


def figure_mask(a, tolerance=.075):
    """What differs from the paper at the sides. The paper may fade from top to bottom, and an elbow may touch the edge."""
    side = max(2, a.shape[1]//200)
    ground = np.median(np.concatenate([a[:, :side], a[:, -side:]], 1), 1)
    reach = max(1, min(len(a)//6, len(a)-1))
    wide = np.pad(ground, ((reach, reach), (0, 0)), 'reflect', reflect_type='odd')
    ground = np.median(np.lib.stride_tricks.sliding_window_view(wide, 2*reach+1, 0), 2)
    return np.abs(a-ground[:, None]).max(2)>tolerance


def figures(sheet, tolerance):
    """Boxes (left, top, right, bottom) of the standing figures on a sheet, from left to right."""
    H, W = sheet.shape[:2]
    h = 500
    w = max(8, round(W*h/H))
    m = figure_mask(smaller(sheet, h, w), tolerance)
    p = np.pad(m, 1).astype(int)
    m &= sum(p[1+i:h+1+i, 1+j:w+1+j] for i in(-1, 0, 1) for j in(-1, 0, 1))>=5
    on = m.sum(0)>h*.008
    runs, start = [], None
    for x in range(w+1):
        if x<w and on[x]:
            start = x if start is None else start
        elif start is not None:
            runs.append([start, x]); start = None
    joined = []
    for r in runs:
        if joined and r[0]-joined[-1][1]<w*.006:
            joined[-1][1] = r[1]
        else:
            joined.append(r)
    out = []
    for x0, x1 in joined:
        rows = np.flatnonzero(m[:, x0:x1].sum(1)>1)
        if len(rows) and x1-x0>h*.08:
            out.append((x0/w, rows[0]/h, x1/w, (rows[-1]+1)/h))
    tall = max((b-t for _, t, _, b in out), default=0)
    return [b for b in out if b[3]-b[1]>tall*.6]


def tight(mask):
    r, c = np.flatnonzero(mask.sum(1)>1), np.flatnonzero(mask.sum(0)>1)
    if not len(r) or not len(c):
        raise ValueError('No figure found there')
    return r[0], r[-1]+1, c[0], c[-1]+1


def centred(a, mask, h, w):
    """The figure h pixels high, its middle in the middle of w columns."""
    t, b, l, r = tight(mask)
    k = h/(b-t)
    n = max(2, round((r-l)*k))
    img, m = smaller(a[t:b, l:r], h, n), smaller(mask[t:b, l:r].astype(np.float32), h, n)>.5
    canvas, full = np.full((h, w, 3), a[t, 0], np.float32), np.zeros((h, w), bool)
    left = (w-n)//2
    x0, x1 = max(0, left), min(w, left+n)
    canvas[:, x0:x1], full[:, x0:x1] = img[:, x0-left:x1-left], m[:, x0-left:x1-left]
    return canvas, full


def widths(mask, row):
    """Whole width and the run through the body's axis, averaged over a few rows."""
    rows = mask[max(0, row-2):row+3]
    outer, core = [], []
    axis = mask.shape[1]//2
    for r in rows:
        x = np.flatnonzero(r)
        if not len(x):
            continue
        outer.append(x[-1]-x[0]+1)
        near = x[np.argmin(np.abs(x-axis))]
        if abs(near-axis)>len(r)*.01:
            continue                             # between the legs there is no body to measure
        a = b = near
        while a>0 and r[a-1]: a -= 1
        while b<len(r)-1 and r[b+1]: b += 1
        core.append(b-a+1)
    return float(np.mean(outer)) if outer else 0., float(np.mean(core)) if core else 0.


def compare(design):
    """design: sheet (file or picture object), parts, hide, angles, crops [[left,top,right,bottom]...], tolerance, levels, height, save."""
    if not design.get('sheet'):
        raise ValueError('Name the sheet: a file, or a picture object in the scene')
    tolerance = float(design.get('tolerance', .075))
    sheet = load(design['sheet'])
    H, W = sheet.shape[:2]
    crops = design.get('crops') or figures(sheet, tolerance)
    if not 1<=len(crops)<=5 or any(len(c)!=4 or not (0<=c[0]<c[2]<=1 and 0<=c[1]<c[3]<=1) for c in crops):
        raise ValueError('Found %d figures. Give crops as [left,top,right,bottom] fractions, one per view'%len(crops))
    n = len(crops)
    guess = {1: [0], 2: [0, 180], 3: [0, 90, 180], 4: [0, 40, 90, 180], 5: [0, 40, 90, 140, 180]}[n]
    angles = angles_of(design) if design.get('angles') else [float(a) for a in guess]
    if len(angles)!=n:
        raise ValueError('The sheet shows %d views, so give %d angles'%(n, n))
    high = int(np.clip(design.get('height', 620), 200, 1000))
    cell = int(high*.62)
    if cell*3*n>WIDEST*1.25:
        high = int(high*WIDEST*1.25/(cell*3*n)); cell = int(high*.62)
    window, area, region = viewport()
    rows, strips, best = [], [], []
    with keep24.kept():
        objects = parts_of(design)
        alone(objects)
        if design.get('pose'):
            keep24.pose(keep24.rig_of(objects), design['pose'])
        p = corners(objects)
        center, tall = (p.min(0)+p.max(0))/2, np.ptp(p[:, 2])*1.06
        wide = max(np.ptp(p[:, 0]), np.ptp(p[:, 1]), tall*.5)*1.1
        h, w = int(high*1.25), int(high*1.25*wide/tall)
        for crop, angle in zip(crops, angles):
            x0, y0, x1, y1 = [int(round(v)) for v in np.array(crop)*[W, H, W, H]]
            pad = max(4, H//60)
            box = sheet[max(0, y0-pad):y1+pad, max(0, x0-pad):x1+pad]
            hold = np.zeros(box.shape[:2], bool)
            hold[min(y0, pad):, min(x0, pad):box.shape[1]-pad if x1+pad<=W else None] = True
            drawn = smaller(box, 500, max(8, round(box.shape[1]*500/box.shape[0])))
            m = solid(figure_mask(drawn, tolerance)&(smaller(hold.astype(np.float32), *drawn.shape[:2])>.5))
            big = smaller(m.astype(np.float32), *box.shape[:2])>.5
            left, want = centred(box, big, high, cell)
            options = []
            # A side view on a sheet may show either side.
            for a in ([angle, -angle] if not design.get('angles') and angle not in (0, 180) else [angle]):
                with shaded(area.spaces.active, 'mask'):
                    alpha = shoot(center, a, 0, wide, tall, w, h, False)[::-1, :, 3]>.5
                have = smaller(alpha.astype(np.float32), h, w)>.5
                _, own = centred(np.zeros((h, w, 3), np.float32), have, high, cell)
                options.append(((own&want).sum()/max(1, (own|want).sum()), a, have, own))
            score, a, have, own = max(options, key=lambda o: o[0])
            with shaded(area.spaces.active, design.get('shading')):
                look = shoot(center, a, 0, wide, tall, w, h)[::-1, :, :3]
            right, _ = centred(look, have, high, cell)
            edge = np.pad(want, 1)
            edge = want&~(edge[:-2, 1:-1]&edge[2:, 1:-1]&edge[1:-1, :-2]&edge[1:-1, 2:])
            edge |= np.roll(edge, 1, 1)
            traced = right*.75
            traced[edge] = (1., .16, .12)
            strips += [left, right, traced]
            t, b, _, _ = tight(have)
            unit = tall*(b-t)/h/high                       # Blender units per pixel of the common height
            foot = center[2]+tall/2-tall*b/h
            off = []
            levels = np.linspace(.04, .97, int(np.clip(design.get('levels', 32), 6, 80)))
            for f in levels:
                row = int((1-f)*high)
                (mo, mc), (so, sc) = widths(own, row), widths(want, row)
                for kind, mine, theirs in (('body', mc, sc), ('outline', mo, so)):
                    if min(mine, theirs)>0 and abs(mine-theirs)>high*.012:
                        off.append((kind, foot+f*high*unit, mine*unit, theirs*unit))
            rows.append(dict(angle=round(a), overlap=round(float(score), 3), widths=off))
    size = np.ptp(p[:, 2])
    unit_name = 'mm' if .3<size<4 else 'units'
    k = bpy.context.scene.unit_settings.scale_length*1000 if unit_name=='mm' else 1.
    for r in rows:
        # Neighbouring heights with the same tendency become one line, the widest difference speaks for them.
        groups = []
        for kind in ('body', 'outline'):
            last = None
            for item in [i for i in r['widths'] if i[0]==kind]:
                sign = item[2]>item[3]
                if last and last['sign']==sign and item[1]-last['to']<size*.045:
                    last['to'] = item[1]; last['all'].append(item)
                else:
                    last = dict(kind=kind, sign=sign, start=item[1], to=item[1], all=[item]); groups.append(last)
        groups.sort(key=lambda g: -max(abs(i[2]-i[3]) for i in g['all'])*len(g['all'])**.5)
        r['widths'] = [dict(what=g['kind'], z=[round(float(g['start']), 3), round(float(g['to']), 3)],
                            model=round(float(max(g['all'], key=lambda i: abs(i[2]-i[3]))[2]*k)), sheet=round(float(max(g['all'], key=lambda i: abs(i[2]-i[3]))[3]*k)))
                       for g in groups[:5]]
    note = dict(order='sheet, model, model with the sheet outline in red', unit=unit_name, views=rows)
    return answer(np.concatenate(strips, 1)[::-1], note, design.get('save'), design.get('file_only'))
