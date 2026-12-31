"""One truth for a reference sheet and a model: lay the model over the sheet part by part and read shadow, main and light tone,
edge light and brush strokes of every material. The same reading works on a picture from the game, so all three can be compared.
Plain numpy: no viewport is needed and nothing in the scene changes."""
import json
import math
from pathlib import Path

import bpy
import numpy as np

from . import keep24, picture24, swatches, vision

HIGH = 700                                       # height of a figure while measuring, in pixels
VIEWS = {1: [0], 2: [0, 180], 3: [0, 90, 180], 4: [0, 40, 90, 180], 5: [0, 40, 90, 140, 180]}
KINDS = 3                                        # pigments one material may hold: cloth, trim, lining


def lab(rgb):
    return swatches.lab(np.clip(rgb, 0, 1))


def base_of(shader):
    """What the base colour is made of: a socket, or a flat colour. A group in between (painted light, ink, balance) is stepped over
    by its first colour input, because the sheet brings its own light."""
    socket = shader.inputs['Base Color']
    while socket.is_linked:
        source = socket.links[0].from_socket
        first = next((i for i in source.node.inputs if i.type=='RGBA'), None) if source.node.type=='GROUP' else None
        if not first:
            return source
        socket = first
    return tuple(socket.default_value[:3])


def pigment(mat):
    """(image, UV map, attribute, flat colour) behind the base colour, through mix and balance nodes."""
    flat = np.array(mat.diffuse_color[:3] if mat else (.5, .5, .5), np.float32)
    if not mat or not mat.node_tree:
        return None, None, None, flat
    shader = next((n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED'), None)
    if not shader:
        return None, None, None, flat
    source = base_of(shader)
    if isinstance(source, tuple):
        return None, None, None, np.array(source, np.float32)
    queue, seen, attribute = [source.node], set(), None
    while queue:
        n = queue.pop(0)
        if n.name in seen:
            continue
        seen.add(n.name)
        if n.type=='TEX_IMAGE' and n.image and n.image.size[0] and n.image.colorspace_settings.name=='sRGB':
            uv = n.inputs['Vector'].links[0].from_node if n.inputs['Vector'].is_linked else None
            return n.image, uv.uv_map if uv and uv.type=='UVMAP' else None, None, flat
        if n.type in ('ATTRIBUTE', 'VERTEX_COLOR') and not attribute:
            attribute = n.attribute_name if n.type=='ATTRIBUTE' else n.layer_name
        queue += [l.from_node for i in n.inputs for l in i.links]
    return None, None, attribute, flat


class Figure:
    """Evaluated triangles of all parts in the world, each with its material."""
    def __init__(self, objects):
        deps = bpy.context.evaluated_depsgraph_get()
        v, f, kind, uv, tone, normal, part = [], [], [], [], [], [], []
        self.materials, self.parts, self.images = [], [], {}
        count = 0
        for o in objects:
            ev = o.evaluated_get(deps)
            mesh = ev.to_mesh()
            try:
                mesh.calc_loop_triangles()
                n = len(mesh.loop_triangles)
                if not n:
                    continue
                get = lambda rows, name, size, kind_: (lambda a: (rows.foreach_get(name, a), a)[1])(np.empty(len(rows)*size, kind_))
                m = np.array(ev.matrix_world, np.float32)
                co = get(mesh.vertices, 'co', 3, np.float32).reshape(-1, 3)@m[:3, :3].T+m[:3, 3]
                tri = get(mesh.loop_triangles, 'vertices', 3, np.int32).reshape(-1, 3)
                loops = get(mesh.loop_triangles, 'loops', 3, np.int32).reshape(-1, 3)
                slot = get(mesh.loop_triangles, 'material_index', 1, np.int32)
                corner = get(mesh.corner_normals, 'vector', 3, np.float32).reshape(-1, 3)[loops]@np.linalg.inv(m[:3, :3])
                uvs, tones = np.zeros((n, 3, 2), np.float32), np.full((n, 3, 3), -1, np.float32)
                own = np.zeros(n, np.int32)
                slots = [s.material for s in ev.material_slots] or [None]
                for i, mat in enumerate(slots):
                    on = slot==i if i<len(slots)-1 else slot>=i
                    if not on.any():
                        continue
                    mat = mat.original if mat else None
                    if mat not in self.materials:
                        self.materials.append(mat)
                    own[on] = self.materials.index(mat)
                    image, layer, attribute, flat = pigment(mat)
                    if image and mesh.uv_layers:
                        self.images[self.materials.index(mat)] = image
                        layer = mesh.uv_layers.get(layer or '') or next((u for u in mesh.uv_layers if u.active_render), mesh.uv_layers[0])
                        uvs[on] = get(layer.uv, 'vector', 2, np.float32).reshape(-1, 2)[loops[on]]
                    elif attribute and mesh.color_attributes.get(attribute):
                        a = mesh.color_attributes[attribute]
                        c = get(a.data, 'color', 4, np.float32).reshape(-1, 4)[:, :3]
                        tones[on] = vision.srgb(c[tri[on]] if a.domain=='POINT' else c[loops[on]])
                    else:
                        tones[on] = vision.srgb(flat)
                v.append(co); f.append(tri+count); kind.append(own); uv.append(uvs); tone.append(tones); normal.append(corner)
                part.append(np.full(n, len(self.parts), np.int32))
                self.parts.append(o.name)
                count += len(co)
            finally:
                ev.to_mesh_clear()
        if not v:
            raise ValueError('These parts have no faces')
        self.v, self.f, self.kind, self.uv, self.tone, self.normal, self.part = map(np.concatenate, (v, f, kind, uv, tone, normal, part))
        self.names = [m.name if m else 'No material' for m in self.materials]

    def draw(self, angle, high=HIGH, wide=None, frame=None, elevation=0, only_shape=False):
        """Every pixel's material, part, colour and normal from one side, rows from the top. -1 is empty.
        only_shape: just which pixels are covered, for laying figures over each other."""
        d, r, u = picture24.axes(angle, elevation)
        x, y, z = self.v@r, self.v@u, self.v@d
        cx, low, tall = frame or ((x.min()+x.max())/2, y.min(), np.ptp(y))
        wide = wide or int(high*1.1)
        k = high/tall
        p = np.stack([(x-cx)*k+wide/2, high-(y-low)*k, z], -1)[self.f]
        size = np.ceil(np.sqrt(np.abs(np.cross(p[:, 1, :2]-p[:, 0, :2], p[:, 2, :2]-p[:, 0, :2])))*1.25+1).clip(1, 420).astype(int)
        long = np.sqrt(((p-np.roll(p, 1, 1))[:, :, :2]**2).sum(2)).max(1)
        size = np.maximum(size, np.ceil(long*.75).clip(1, 420).astype(int))
        at, depth, tri, bary = [], [], [], []
        if only_shape:
            covered = np.zeros(high*wide, bool)
        for n in np.unique(size):
            rows = np.flatnonzero(size==n)
            i, j = np.meshgrid(np.arange(n), np.arange(n))
            i, j = i.ravel(), j.ravel()
            flip = i+j>=n
            a, b = np.where(flip, n-i-1/3, i+1/3)/n, np.where(flip, n-j-1/3, j+1/3)/n
            w = np.stack([1-a-b, a, b], -1).clip(0, 1)
            for part in np.array_split(rows, max(1, len(rows)*len(w)//4_000_000+1)):
                q = np.einsum('sk,tkc->tsc', w, p[part]).reshape(-1, 3)
                px, py = np.floor(q[:, 0]).astype(int), np.floor(q[:, 1]).astype(int)
                on = (px>=0)&(px<wide)&(py>=0)&(py<high)
                if only_shape:
                    covered[(py*wide+px)[on]] = True
                    continue
                at.append((py*wide+px)[on]); depth.append(q[on, 2]); tri.append(np.repeat(part, len(w))[on]); bary.append(np.tile(w, (len(part), 1))[on])
        if only_shape:
            return dict(kind=np.where(covered, 0, -1).reshape(high, wide), frame=(cx, low, tall))
        at, depth, tri, bary = map(np.concatenate, (at, depth, tri, bary))
        # 65536 steps of depth sort several times faster than exact numbers, a step is a hair's breadth
        near, far = depth.min(), depth.max()
        order = np.argsort(((depth-near)*(65535/max(far-near, 1e-9))).astype(np.uint16), kind='stable')
        front = np.full(high*wide, -1, np.int64)
        front[at[order]] = order
        on = front>=0
        hit, w = tri[front[on]], bary[front[on]][:, :, None].astype(np.float32)
        out = dict(kind=np.full(high*wide, -1, np.int32), part=np.full(high*wide, -1, np.int32), colour=np.zeros((high*wide, 3), np.float32),
                   normal=np.zeros((high*wide, 3), np.float32), depth=np.full(high*wide, np.nan, np.float32), frame=(cx, low, tall))
        out['kind'][on], out['part'][on], out['depth'][on] = self.kind[hit], self.part[hit], depth[front[on]]
        uv, tone = (self.uv[hit]*w).sum(1), (self.tone[hit]*w).sum(1)
        for i, image in self.images.items():
            mine = self.kind[hit]==i
            if mine.any():
                tone[mine] = texels(image, uv[mine])
        out['colour'][on] = tone.clip(0, 1)
        n = (self.normal[hit]*w).sum(1)
        n = np.stack([n@r, n@u, n@d], -1)
        out['normal'][on] = n/np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
        return {k: (a.reshape(high, wide, *a.shape[1:]) if isinstance(a, np.ndarray) else a) for k, a in out.items()}


def texels(image, uv):
    w, h = image.size
    key = (image.name, w, h, image.is_dirty)
    if key not in _pictures or image.is_dirty:
        a = np.empty(w*h*4, np.float32)
        image.pixels.foreach_get(a)
        a = a.reshape(h, w, 4)
        s = max(1, max(w, h)//1024)               # the middle of a few texels is what an eye sees at this size
        a = a[:h//s*s, :w//s*s, :3].reshape(h//s, s, w//s, s, 3).mean((1, 3))
        _pictures[key] = vision.srgb(a) if image.is_float else a
    a = _pictures[key]
    h, w = a.shape[:2]
    return a[np.floor(uv[:, 1]*h).astype(int)%h, np.floor(uv[:, 0]*w).astype(int)%w]


_pictures = {}


def view_of(sheet, crop, high, wide, tolerance):
    """One figure of a sheet at the measuring height: picture and mask, feet at the bottom, its box in the middle."""
    H, W = sheet.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in np.array(crop)*[W, H, W, H]]
    pad = max(4, H//60)
    box = sheet[max(0, y0-pad):y1+pad, max(0, x0-pad):x1+pad]
    drawn = picture24.smaller(box, 500, max(8, round(box.shape[1]*500/box.shape[0])))
    inside = np.zeros(box.shape[:2], np.float32)
    inside[min(y0, pad):box.shape[0]-(pad if y1+pad<=H else 0), min(x0, pad):box.shape[1]-(pad if x1+pad<=W else 0)] = 1
    m = picture24.figure_mask(drawn, tolerance)&(picture24.smaller(inside, *drawn.shape[:2])>.5)
    p = np.pad(m, 1).astype(int)                  # threads of paper along the edge are no figure
    m &= sum(p[1+i:p.shape[0]-1+i, 1+j:p.shape[1]-1+j] for i in (-1, 0, 1) for j in (-1, 0, 1))>=5
    m = picture24.solid(m)
    big = picture24.smaller(m.astype(np.float32), *box.shape[:2])>.5
    return picture24.centred(box, big, high, wide)


def moved(a, dx, dy, fill=0):
    out = np.full_like(a, fill)
    h, w = a.shape[:2]
    if abs(dx)<w and abs(dy)<h:
        out[max(0, dy):h+min(0, dy), max(0, dx):w+min(0, dx)] = a[max(0, -dy):h-max(0, dy), max(0, -dx):w-max(0, dx)]
    return out


def shrunk(mask, times):
    for _ in range(times):
        p = np.pad(mask, 1)
        mask = mask&p[:-2, 1:-1]&p[2:, 1:-1]&p[1:-1, :-2]&p[1:-1, 2:]
    return mask


def registered(figure, angle, want, high, wide):
    """The model drawn over a figure of the sheet: height and place that cover it best. Tips of hair and hems may differ."""
    h, w = high//4, wide//4
    first = figure.draw(angle, h, w, only_shape=True)
    cx, low, tall = first['frame']
    small = picture24.smaller(want.astype(np.float32), h, w)>.5
    own, whole = first['kind']>=0, small.sum()
    best = (-1, None)
    for scale in np.arange(.92, 1.081, .02):
        # feet stay at the bottom, the middle in the middle
        y = np.floor(h-(h-np.arange(h)-.5)/scale).astype(int)
        x = np.floor(w/2+(np.arange(w)+.5-w/2)/scale).astype(int)
        m = own[y.clip(0, h-1)][:, x.clip(0, w-1)]&(y>=0)[:, None]&((x>=0)&(x<w))[None]
        ys, xs = np.nonzero(m)
        for dy in range(-6, 7, 2):
            for dx in range(-14, 15):
                q, p = ys+dy, xs+dx
                on = (q>=0)&(q<h)&(p>=0)&(p<w)
                both = np.count_nonzero(small[q[on], p[on]])
                score = both/max(1, whole+on.sum()-both)
                if score>best[0]:
                    unit = tall/scale/h
                    best = (score, (cx-dx*unit, low+dy*unit, tall/scale))
    return best


def families(colours, most=KINDS):
    """The pigments of one material: main one first. Trims count from 4 % on, tones of one hue stay together."""
    rows = lab(colours)
    if len(rows)>6000:
        pick = np.random.default_rng(5).choice(len(rows), 6000, replace=False)
        rows, colours = rows[pick], colours[pick]
    flat = rows*[.45, 1, 1]
    left, out = np.ones(len(rows), bool), []
    while left.sum()>max(12, len(rows)*.04) and len(out)<most:
        some = flat[left][::max(1, left.sum()//500)]
        near = ((some[:, None]-some[None])**2).sum(2)<15**2
        middle = some[near.sum(1).argmax()]
        for _ in range(4):
            on = left&(((flat-middle)**2).sum(1)<21**2)
            if not on.any():
                break
            middle = np.median(flat[on], 0)
        on = left&(((flat-middle)**2).sum(1)<24**2)
        if on.sum()<max(12, len(rows)*.04):
            break
        out.append((float(on.mean()), np.median(colours[on], 0)))
        left &= ~(((flat-middle)**2).sum(1)<30**2)
    return out or [(1., np.median(colours, 0))]


def tones(sample):
    """Shadow, main and light tone of the pixels of one pigment."""
    light = lab(sample)[:, 0]
    order = np.argsort(light)
    n = len(order)
    return [np.median(sample[order[int(n*a):max(int(n*a)+1, int(n*b))]], 0) for a, b in ((.05, .22), (.40, .60), (.80, .96))]


def heap(space, own, reach):
    """The largest heap of one hue among the sheet's pixels that still looks like the model's own colour."""
    flat = space*[.45, 1, 1]
    away = np.linalg.norm((space-own)*[.35, 1, 1], axis=1)
    some = flat[::max(1, len(flat)//700)]
    near = ((some[:, None]-some[None])**2).sum(2)<13**2
    middle = some[(near.sum(1)*np.exp(-away[::max(1, len(flat)//700)]/30)).argmax()]
    on = np.zeros(len(flat), bool)
    for _ in range(5):
        on = (np.abs(space[:, 0]-middle[0]/.45)<30)&(np.linalg.norm(flat[:, 1:]-middle[1:], axis=1)<19)&(away<reach)
        if not on.any():
            break
        middle = np.median(flat[on], 0)
    return on


def metals(out, views):
    """Buckles, buttons and trims are too thin to lie on themselves. Strong colours are found by their hue on the whole figure."""
    space = np.concatenate([v['_lab'][v['want']] for v in views if '_lab' in v])
    colour = np.concatenate([v['picture'][v['want']] for v in views if '_lab' in v])
    chroma, hue = np.hypot(space[:, 1], space[:, 2]), np.degrees(np.arctan2(space[:, 2], space[:, 1]))
    for rows in out.values():
        for r in rows:
            L, a, b = lab(r['own'])
            strong, own = math.hypot(a, b), math.degrees(math.atan2(b, a))
            if 'main' in r:
                x = lab(r['main'])
                turn = abs((math.degrees(math.atan2(x[2], x[1]))-own+180)%360-180)
                if strong<18 or math.hypot(x[1], x[2])<8 or turn<32 and abs(x[0]-L)<34:
                    continue
                for q in ('shade', 'main', 'light'):
                    del r[q]
            if strong<22:
                continue
            on = (np.abs((hue-own+180)%360-180)<9)&(chroma>max(46, strong*.8))
            if on.sum()>=120:
                r.update(zip(('shade', 'main', 'light'), tones(colour[on])), pixels=int(on.sum()), by='hue')


def nearest_side(figure, picture, want, angle, high, wide):
    """A sheet does not say which way the model faces: front and back look alike in outline, their colours do not."""
    options = []
    for a in (angle, angle+180):
        score, frame = registered(figure, a, want, high, wide)
        got = figure.draw(a, high//2, wide//2, frame)
        both = (got['kind']>=0)&(picture24.smaller(want.astype(np.float32), high//2, wide//2)>.5)
        cost = np.linalg.norm((lab(picture24.smaller(picture, high//2, wide//2)[both])-lab(got['colour'][both]))*[.4, 1, 1], axis=1).mean() if both.any() else 99
        options.append((cost-score*20, a, score, frame))
    return min(options)


def read(design, figure=None):
    """Lay the figure over the sheet and collect the sheet's pixels per material. Answer: views with everything needed later."""
    tolerance = float(design.get('tolerance', .075))
    sheet = picture24.load(design['sheet']) if isinstance(design['sheet'], str) else design['sheet']
    crops = design.get('crops') or picture24.figures(sheet, tolerance)
    if not 1<=len(crops)<=5:
        raise ValueError('Found %d figures. Give crops as [left,top,right,bottom] fractions, one per view'%len(crops))
    figure = figure or Figure(picture24.parts_of(design))
    guess = VIEWS[len(crops)]
    angles = picture24.angles_of(design) if design.get('angles') else guess
    if len(angles)!=len(crops):
        raise ValueError('The sheet shows %d views, so give as many angles'%len(crops))
    wide = int(HIGH*1.1)
    views, turn = [], 0
    for i, (crop, angle) in enumerate(zip(crops, angles)):
        picture, want = view_of(sheet, crop, HIGH, wide, tolerance)
        if i==0 and not design.get('angles'):
            _, a, score, frame = nearest_side(figure, picture, want, angle, HIGH, wide)
            turn = a-angle
        else:
            a = angle+turn
            score, frame = registered(figure, a, want, HIGH, wide)
        views.append(dict(angle=a%360, overlap=float(score), picture=picture, want=want, drawn=figure.draw(a, HIGH, wide, frame)))
    return figure, views


def settle(view, i, mask):
    """Hands, tails and belts never hang exactly alike: the small shift at which the part lies on its own colour."""
    ys, xs = np.nonzero(mask)
    step = max(1, len(ys)//400)
    ys, xs = ys[::step], xs[::step]
    target = np.median(lab(view['drawn']['colour'][mask]), 0)
    if '_lab' not in view:
        view['_lab'] = lab(view['picture'])
    h, w = mask.shape
    best = (1e9, 0, 0)
    reach = 36
    for dy in range(-reach, reach+1, 4):
        for dx in range(-reach, reach+1, 4):
            y, x = ys+dy, xs+dx
            on = (y>=0)&(y<h)&(x>=0)&(x<w)
            on[on] &= view['want'][y[on], x[on]]
            if on.mean()<.6:
                continue
            off = np.linalg.norm((view['_lab'][y[on], x[on]]-target)*[.35, 1, 1], axis=1)
            cost = np.minimum(off, 45).mean()+(1-on.mean())*30+math.hypot(dx, dy)*.10
            if cost<best[0]:
                best = (cost, dx, dy)
    return best[1:]


def measure(design, figure=None, views=None):
    """{material: [{share, own, shade, main, light, pixels}]} with sRGB colours, plus the edge light and strokes of the sheet.
    views: pictures of the model itself, which already lie exactly on the drawing."""
    exact = views is not None
    if not exact:
        figure, views = read(design, figure)
    found = {i: [] for i in range(len(figure.names))}
    for view in views:
        for i in found:
            mask = view['drawn']['kind']==i
            if mask.sum()<60:
                continue
            thin = shrunk(mask, 3)
            thin = thin if thin.sum()>150 else shrunk(mask, 1)
            if thin.sum()<40:
                continue
            if '_lab' not in view:
                view['_lab'] = lab(view['picture'])
            dx, dy = (0, 0) if exact else settle(view, i, thin)
            there = moved(thin, dx, dy, False)&view['want']
            found[i].append((view['picture'][there], view['drawn']['colour'][mask]))
            view.setdefault('masks', {})[i] = there
    out = {}
    for i, rows in found.items():
        if not rows:
            continue
        theirs, own = np.concatenate([r[0] for r in rows]), np.concatenate([r[1] for r in rows])
        space = lab(theirs)
        result = []
        kinds = families(own)
        # A tone may be darker or lighter than the model's own colour. Its hue decides which pigment it is.
        which = np.linalg.norm((space[:, None]-np.array([lab(c) for _, c in kinds])[None])*[.35, 1, 1], axis=2).argmin(1)
        for k, (share, colour) in enumerate(kinds):
            row, mine = dict(share=round(share, 3), own=colour, pixels=0), which==k
            if mine.sum()>=(80 if k==0 else 40):
                on = heap(space[mine], lab(colour), 60 if k==0 else 32)
                if on.sum()>=(80 if k==0 else 40):
                    row.update(zip(('shade', 'main', 'light'), tones(theirs[mine][on])), pixels=int(on.sum()))
            result.append(row)
        out[figure.names[i]] = result
    metals(out, views)
    return out, edge(views), None if exact else strokes(views), figure, views


def edge(views):
    """The light along the outline: its side, how wide it is and its colours from the outline inwards."""
    sides = {}
    for name, flip in (('left', 1), ('right', -1)):
        rows = []
        for v in views:
            want, L = v['want'][:, ::flip], v['picture'][:, ::flip]
            start = want&~moved(want, 1, 0, False)
            run = want.copy()
            for _ in range(24):                  # narrow things have no inside to compare with
                run = run&moved(run, -1, 0, False)
            y, x = np.nonzero(start&run)
            if len(y):
                rows.append(L[y[:, None], (x[:, None]+np.arange(26)).clip(0, L.shape[1]-1)])
        sides[name] = np.concatenate(rows) if rows else np.zeros((0, 26, 3), np.float32)
    gain = {k: (lab(a[:, 2:5].mean(1))[:, 0]-lab(a[:, 18:26].mean(1))[:, 0]) if len(a) else np.zeros(1) for k, a in sides.items()}
    # Bright cloth beside the outline hides the light there, so the clearer part of each side decides.
    lit = max(gain, key=lambda k: np.quantile(gain[k], .75))
    a = sides[lit]
    if not len(a) or np.quantile(gain[lit], .75)<5:
        return None                              # a sheet without such a light
    bright = a[gain[lit]>np.quantile(gain[lit], .55)]
    L = np.median(lab(bright)[:, :, 0], 0)
    base, top = np.median(L[18:]), L[1:7].max()
    width = int(np.argmax(L[2:]<(base+top)/2))+2
    pick = lambda i, j: np.median(bright[:, i:j].reshape(-1, 3), 0)
    return dict(side=lit, gain=round(float(np.median(gain[lit])), 1), other=round(float(np.median(gain['right' if lit=='left' else 'left'])), 1),
                width=round(width/HIGH, 4), outer=pick(1, 3), inner=pick(max(3, width-2), width+1), within=pick(18, 26),
                broken=round(float((gain[lit]<4).mean()), 2))


def strokes(views):
    """Direction, spacing and strength of the brush strokes on large quiet cloth. Angle 0 is level, 90 upright, seen from the front."""
    v = views[0]
    L = lab(v['picture'])[:, :, 0]
    big = sorted(v.get('masks', {}).items(), key=lambda i: -i[1].sum())[:4]
    if not big:
        return None
    def blur(a, n):
        for axis in (0, 1):
            k = np.ones(n)/n
            a = np.apply_along_axis(lambda r: np.convolve(r, k, 'same'), axis, a)
        return a
    high = blur(L, 3)-blur(L, 13)
    gy, gx = np.gradient(high)
    on = np.zeros(L.shape, bool)
    for _, m in big:
        on |= shrunk(m, 5)
    if on.sum()<300:
        return None
    # Seams are few and strong, strokes many and even.
    power = np.hypot(gx, gy)
    on &= power<np.quantile(power[on], .93)
    xx, yy, xy = (gx[on]**2).sum(), (gy[on]**2).sum(), (gx[on]*gy[on]).sum()
    across = .5*math.atan2(2*xy, xx-yy)
    return dict(angle=round((90-math.degrees(across))%180), clear=round(float(math.hypot(xx-yy, 2*xy)/max(xx+yy, 1e-9)), 2), strength=round(float(high[on].std()), 2))


def hatch(size=1024, seed=7, count=2600):
    """A tile of brush strokes that run along x, 0.32 m wide on the figure. Red: light and dark strokes, grey is neutral. Green: the few
    warm ones that carry the edge light inwards. Blue: how far the light along the outline is broken."""
    rng = np.random.default_rng(seed)
    out = np.zeros((size, size, 3), np.float32)
    out[:, :, 0] = .5
    out[:, :, 2] = .5
    k = size/1024

    def lay(channel, value, length, width, strength):
        n, x0, y0 = int(length), rng.uniform(0, size), rng.uniform(0, size)
        half = int(width*.5)+2
        s = np.arange(n)/n
        bend = np.sin(s*math.pi)*rng.normal(0, .02*length)+s*rng.normal(0, .15*length)     # no two lie quite the same way
        taper = np.minimum(1, s*rng.uniform(5, 14))*np.clip((1-s)*rng.uniform(1.4, 4), 0, 1)**.7
        rows = np.arange(-half, half+1)[:, None]
        cover = np.clip(width*.5*taper[None]-np.abs(rows)+.7, 0, 1)
        # bristles: the stroke is made of hairs that run dry one after the other
        hairs = np.repeat(rng.uniform(.35, 1, (2*half+1, 1)), n, 1)*(1-.55*(s[None]>rng.uniform(.45, 1.1, (2*half+1, 1))))
        a = cover*hairs*strength
        y = (y0+rows+bend[None]).astype(int)%size
        x = np.broadcast_to((x0+np.arange(n)).astype(int)%size, y.shape)
        out[y, x, channel] = out[y, x, channel]*(1-a)+value*a

    for i in range(count//14):                   # broad washes below the fine strokes
        lay(0, float(np.clip(rng.normal(.5, .22), .05, .95)), rng.uniform(200, 460)*k, rng.uniform(26, 70)*k, rng.uniform(.4, .8))
    for i in range(count):
        lay(0, float(np.clip(rng.normal(.5, .27), .02, .98)), rng.uniform(70, 260)*k, rng.uniform(4, 13)*k, rng.uniform(.5, .95))
    for i in range(count//6):
        lay(1, rng.uniform(.6, 1), rng.uniform(80, 240)*k, rng.uniform(3, 9)*k, rng.uniform(.6, 1))
    for i in range(count//5):
        lay(2, rng.uniform(0, 1), rng.uniform(40, 170)*k, rng.uniform(6, 20)*k, rng.uniform(.6, 1))
    return out.clip(0, 1)


def closer(told, sheet, shown, step=.8):
    """What a renderer was told, what it showed and what the sheet has: the values that will show the sheet. told, sheet and shown are
    {material: [{own, shade, main, light}]}; parts that lie wrong (more than 30 away) are left alone."""
    out = {}
    for name, rows in told.items():
        out[name] = []
        for i, row in enumerate(rows):
            new = dict(row)
            pair = [next((r for r in (side.get(name) or []) if 'main' in r and np.linalg.norm(lab(r['own'])-lab(row['own']))<6), None) for side in (sheet, shown)]
            if all(pair):
                for k in ('shade', 'main', 'light'):
                    want, got = np.asarray(pair[0][k], float), np.asarray(pair[1][k], float)
                    if np.linalg.norm(lab(want)-lab(got))<30:
                        factor = (vision.linear(want)+.004)/(vision.linear(got)+.004)
                        new[k] = vision.srgb(np.clip(vision.linear(np.asarray(row[k], float))*factor**step, 0, 1))
                # shadow stays the darkest and light the lightest
                L = [lab(new[k])[0] for k in ('shade', 'main', 'light')]
                if not L[0]<L[1]<L[2]:
                    new = dict(row)
            out[name].append(new)
    return out
