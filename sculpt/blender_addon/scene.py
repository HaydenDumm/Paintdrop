"""The character in Blender's scene: dots as objects, pictures standing behind them, finished models; and the way back into the files."""
import ast, bpy, copy, glob, json, math, os, re, shutil, numpy as np
from mathutils import Matrix, Vector
from . import jsonkeep, marks, shapes as sh
MARK = 'dotsculpt'; FAR = .8 # metres from the figure to the pictures behind it, as in base.blend
class Fault(Exception): pass
QUIET = False # True while properties are filled in, so that their update functions stay still

# ---------------------------------------------------------------- collections
def coll(key, title, parent=None, make=True):
    """The collection with this key; its visible name may have been changed by hand."""
    for c in bpy.data.collections:
        if c.get(MARK) == key and (c in set(bpy.context.scene.collection.children_recursive)): return c
    if not make: return None
    c = bpy.data.collections.new(title); c[MARK] = key; (parent or bpy.context.scene.collection).children.link(c); return c
def root(): return coll('root', 'DotSculpt')
def dots(): return coll('dots', 'Dots', root())
def group(name): return coll('group:' + name, name, dots())
def layer_of(c, top=None):
    top = top or bpy.context.view_layer.layer_collection
    if top.collection == c: return top
    return next((q for k in top.children if (q := layer_of(c, k))), None)
def drop(objects):
    """Objects and whatever only they used."""
    data = {o.data for o in objects if o.data}; mats = {m for d in data if hasattr(d, 'materials') for m in d.materials if m}; pics = {n.image for m in mats if m.node_tree for n in m.node_tree.nodes if getattr(n, 'image', None)} | {d for d in data if isinstance(d, bpy.types.Image)}
    bpy.data.batch_remove(list(objects)); bpy.data.batch_remove([d for d in data - pics if d.users == 0]); bpy.data.batch_remove([m for m in mats if m.users == 0]); bpy.data.batch_remove([i for i in pics if i.users == 0])
def clear(key):
    """Take one of our collections away. An object somebody else put in there moves up instead."""
    c = coll(key, '', make=False)
    if not c: return
    for o in list(c.all_objects):
        if not (o.get(MARK) or o.dotsculpt.role) and o.name not in root().objects: root().objects.link(o)
    drop({o for o in c.all_objects if o.get(MARK) or o.dotsculpt.role}); [bpy.data.collections.remove(k) for k in list(c.children_recursive) + [c]]

# ---------------------------------------------------------------- the files
def folder(): return os.path.abspath(bpy.path.abspath(bpy.context.scene.dotsculpt.folder)) if bpy.context.scene.dotsculpt.folder else ''
def text_of(path):
    with open(path, encoding='utf-8', newline='') as f: return f.read()
def files(home):
    """dots.json and the regions beside it: {name inside the folder: (text, value)}."""
    if not os.path.exists(os.path.join(home, 'dots.json')): raise Fault('There is no dots.json in this folder. New starts a character.')
    out = {}
    for n in ['dots.json'] + ['parts/' + os.path.basename(f) for f in sorted(glob.glob(os.path.join(glob.escape(home), 'parts', '*.json')))]:
        try: t = text_of(os.path.join(home, n)); out[n] = t, json.loads(t)
        except ValueError as e: raise Fault(f'{n} is not valid JSON: {e}')
    return out
def in_use(F):
    """The parts that count, [(file, place in it, part)]: a region file stands in for the groups and parts it names, as in dots.py."""
    out = [('dots.json', i, p) for i, p in enumerate(F['dots.json'][1].get('parts', []))]
    for n, (_, e) in F.items():
        if n == 'dots.json': continue
        new = [(n, i, p) for i, p in enumerate(e.get('parts', []))]; gone = set(e.get('replaces', [])) | {p.get('name') for _, _, p in new}; out = [q for q in out if q[2].get('name') not in gone and q[2].get('group', 'body') not in gone] + new
    return [q for q in out if isinstance(q[2], dict) and sh.known(q[2])]
def extra(F, key): return next(((n, e[key]) for n, (_, e) in reversed(F.items()) if isinstance(e.get(key), dict)), (None, {}))
def put(home, name, text):
    path = os.path.join(home, name); shutil.copyfile(path, path + '.bak') if os.path.exists(path) else None
    with open(path + '.new', 'w', encoding='utf-8', newline='') as f: f.write(text)
    os.replace(path + '.new', path)

# ---------------------------------------------------------------- settings of a part: what stands in the panel, and what it means when it is not in the file
def soft(p): return 0. if p['kind'] in ('layer', 'plate') else 2.5 if p.get('group') == 'hair' else 12. if p['kind'] == 'ball' else 6.
FIELDS = dict(mirror=False, cut=False, relief=0., blend=soft, thick=3., puff=.5, gap=0., drop=0., hollow=0., tilt=0., flat=1., curl=.25, turn=0., cap=(0., 0.), square=lambda p: 2.2 if p['kind'] == 'rings' else 2., width=lambda p: hand_width(p), face=lambda p: 'all' if p['kind'] == 'layer' and 'dots' not in p else 'front')
SHOWN = dict(rings=('cap', 'square', 'hollow', 'tilt'), tube=('flat', 'square'), limb=('flat',), plate=('thick', 'puff'), layer=('thick', 'gap', 'tilt'), ball=('drop',), hand=('width', 'curl', 'turn'))
def fields(p): return ('mirror', 'cut', 'relief', 'blend', *SHOWN.get(p['kind'], ()), *(('face',) if p['kind'] in ('tube', 'plate', 'layer') else ()))
def hand_width(p): a, b = sh.hand_out({**p, 'width': 30})[:2]; return .4 * math.dist(a, b)
def value(p, k): d = FIELDS[k]; return p[k] if p.get(k) is not None else d(p) if callable(d) else d
def rgb(s):
    try: return tuple(int(s.lstrip('#')[i:i + 2], 16) / 255 for i in (0, 2, 4))
    except (ValueError, AttributeError): return .7, .7, .7
def fields_out(o, p):
    q = o.dotsculpt; q.part = p['name']; q.kind = p['kind']; q.group = p.get('group', 'body'); q.on = ', '.join(sh.names_on(p)); q.color = rgb(p.get('color')); q.made = p.get('is') if p.get('is') in MADE else 'auto'
    for k in fields(p): setattr(q, k, value(p, k))
def fields_in(o, p):
    q = o.dotsculpt; was = p.get('color')
    if q.group.strip() and q.group.strip() != p.get('group', 'body'): p['group'] = q.group.strip()
    on = [n.strip() for n in q.on.split(',') if n.strip()]
    if on != sh.names_on(p): p.update(on=on) if on else p.pop('on')
    if [round(v * 255) for v in q.color] != [round(v * 255) for v in rgb(was)]: p['color'] = '#%02x%02x%02x' % tuple(round(v * 255) for v in q.color)
    if q.made != (p.get('is') if p.get('is') in MADE else 'auto'): p.update({'is': q.made}) if q.made != 'auto' else p.pop('is')
    for k in fields(p):
        new, old = getattr(q, k), value(p, k)
        if isinstance(old, (bool, str)):
            if new != old: p[k] = new
        elif k == 'cap':
            if max(abs(a - b) for a, b in zip(new, old)) > 1e-4: p[k] = [sh.tidy(v) for v in new]
        elif abs(new - old) > 1e-4 * max(abs(old), 1): p[k] = sh.tidy(new)
MADE = ('auto', 'skin', 'hair', 'cloth', 'leather', 'metal', 'gem', 'eye')
def tint(col):
    """The part's colour for its lines: as bright as it gets, or they would be lost on the same colour in the picture. Blender halves it, hence the 2."""
    m = max(*col, .01); return *[2 * ((.75 * v / m + .25 + .055) / 1.055) ** 2.4 for v in col], 1.

# ---------------------------------------------------------------- part -> object
def size(): return bpy.context.scene.dotsculpt.loaded_height / 1000
def world(q, S): q = np.asarray(q, float).reshape(-1, 3); return np.c_[q[:, 0], q[:, 1], 1000 - q[:, 2]] * S
def units(q, S): q = np.asarray(q, float).reshape(-1, 3) / S; return np.c_[q[:, 0], q[:, 1], 1000 - q[:, 2]]
FRONT, SIDE = Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0))), Matrix(((0, 0, 1), (1, 0, 0), (0, 1, 0))) # local z looks at whoever looks at the picture
def helper(name, make):
    o = next((k for k in bpy.data.objects if k.get(MARK) == name), None)
    if o is None: c = coll('helpers', 'helpers', root()); o = bpy.data.objects.new(name, make()); o[MARK] = name; c.objects.link(o); l = layer_of(c); l.exclude = True if l else None
    return o
def oval(flat, S):
    """Cross-section of a flat tube."""
    def make():
        c = bpy.data.curves.new('oval', 'CURVE'); s = c.splines.new('POLY'); s.points.add(7); s.use_cyclic_u = True
        for i, v in enumerate(s.points): a = i * math.pi / 4; v.co = math.cos(a) * S, math.sin(a) * flat * S, 0, 1
        return c
    return helper(f'oval {flat:.1f} of {S * 1000:.3f} m', make)
def grid(places, faces, edges, marks, S):
    me = bpy.data.meshes.new('dots'); q = world(places, S); mid = (q.min(0) + q.max(0)) / 2 if len(q) else np.zeros(3); me.from_pydata((q - mid).tolist(), edges, faces)
    for i, n in enumerate(('dot_a', 'dot_b')): me.attributes.new(n, 'FLOAT', 'POINT').data.foreach_set('value', np.array(marks, np.float32).reshape(-1, 2)[:, i].copy())
    return me, Matrix.Translation(Vector(mid))
def line(rows, S, closed, turned, sharp=()):
    """Smooth curve through dots: rows of x, d, y, radius, depth : width, twist."""
    c = bpy.data.curves.new('dots', 'CURVE'); c.dimensions = '3D'; c.twist_mode = 'Z_UP'; c.resolution_u = 6 if closed else 3; q = world(rows[:, :3], S); mid = (q.min(0) + q.max(0)) / 2; R = SIDE if turned else FRONT; q = (q - mid) @ np.array(R); s = c.splines.new('BEZIER'); s.bezier_points.add(len(q) - 1); s.use_cyclic_u = closed
    for i, b in enumerate(s.bezier_points): b.co = q[i]; b.handle_left_type = b.handle_right_type = 'VECTOR' if len(sharp) and sharp[i] else 'AUTO'
    if rows.shape[1] > 3:
        for r, b in zip(rows, s.bezier_points): b.radius = r[3]; b.weight_softbody = r[4]; b.tilt = -math.radians(r[5])
    return c, Matrix.Translation(Vector(mid)) @ R.to_4x4()
def ball_mesh(loops=3):
    n = 32; t = np.arange(n) * 2 * np.pi / n; a, b, z = np.cos(t), np.sin(t), np.zeros(n); me = bpy.data.meshes.new('dots'); me.from_pydata(np.concatenate([np.c_[a, z, b], np.c_[a, b, z], np.c_[z, a, b]][:loops]).tolist(), [(k * n + i, k * n + (i + 1) % n) for k in range(loops) for i in range(n)], []); return me
def form(p, role, parts, S):
    """Data and placement of a part's object."""
    k = p['kind']
    if role == 'points': q = sh.points_out(p.get('points', [])); return grid(q, [], [], [(0, i) for i in range(len(q))], S)
    if k == 'rings': q = sh.rings_out(p); n = len(q); return grid(q.reshape(-1, 3), [(i * 4 + j, i * 4 + (j + 1) % 4, i * 4 + 4 + (j + 1) % 4, i * 4 + 4 + j) for i in range(n - 1) for j in range(4)], [(j, (j + 1) % 4) for j in range(4)] if n == 1 else [], [(i, j) for i in range(n) for j in range(4)], S)
    if k == 'ball': at, r, lean, pitch = sh.ball_out(p); return ball_mesh(), Matrix.LocRotScale(Vector(world(at, S)[0]), Matrix.Rotation(math.radians(lean), 3, 'Y') @ Matrix.Rotation(-math.radians(pitch), 3, 'X'), Vector(r) * S)
    if k == 'hand': return grid(sh.hand_out(p), [], [(0, 1), (0, 2)], [(0, i) for i in range(3)], S)
    if k == 'layer' and 'dots' not in p: q = sh.band_out(p, parts); n = q.shape[1]; return grid(q.reshape(-1, 3), [], [(m * n + i, m * n + (i + 1) % n) for m in (0, 1) for i in range(n)] + [(i, n + i) for i in range(0, n, n // 8)], [(m, i) for m in (0, 1) for i in range(n)], S)
    if k in ('tube','limb'):
        q = sh.tube_out(p, parts); c, M = line(q, S, False, sh.side(p)); flat = round(float(np.median(q[:, 4])) * 10) / 10
        if .85 < flat < 1.15: c.bevel_depth, c.bevel_resolution = S, 1
        else: c.bevel_mode, c.bevel_object = 'OBJECT', oval(max(flat, .1), S)
        return c, M
    q = sh.outline_out(p, parts); return line(q[:, :3], S, True, sh.side(p), q[:, 3])
def draw(file, i, p, role, parts, S):
    data, M = form(p, role, parts, S); o = bpy.data.objects.new(p['name'] + (' points' if role == 'points' else ''), data); data.name = o.name; o.matrix_basis = M; q = o.dotsculpt; q.role, q.file, q.index = role, file, i; o.display_type = 'WIRE'; o.show_in_front = True; o.hide_render = True; tell(o, p); group(p.get('group', 'body')).objects.link(o); return o
def tell(o, p):
    """Panel, colour and mirrored picture of an object from its part."""
    global QUIET
    QUIET = True
    try: o.dotsculpt.source = json.dumps(p, ensure_ascii=False); fields_out(o, p)
    finally: QUIET = False
    dress(o)
def dress(o):
    q = o.dotsculpt; o.color = tint(q.color) if q.role != 'points' else (2., 1.5, .1, 1.); m = o.modifiers.get('other side')
    if q.mirror and not m: m = o.modifiers.new('other side', 'MIRROR'); m.mirror_object = helper('middle', lambda: None); m.use_mirror_merge = False
    elif m and not q.mirror: o.modifiers.remove(m)

def mark(file, way, kind, v, depth, S):
    """Eye, mouth, joint ...: a line, an oval, or an empty with its name. "face: " or "body: " stands before it, because a part may be called shoulder too; way keeps the plain name."""
    at = np.array(marks.places(kind, v, depth), float); name = {'breast': 'chest'}.get(way[-1], ' '.join([way[1].rstrip('s')] + ['LR'[k] if isinstance(k, int) and k < 2 else str(k) for k in way[2:]])); M = None
    if kind in ('line', 'loop', 'profile'): data, M = line(at, S, kind == 'loop', kind == 'profile')
    elif kind == 'oval': data = ball_mesh(1); M = Matrix.LocRotScale(Vector(world(at, S)[0]), None, Vector((v[2], min(v[2:]), v[3])) * S)
    else: data = None; M = Matrix.Translation(Vector(world(at, S)[0]))
    o = bpy.data.objects.new(f'{way[0]}: {name}', data); coll('marks:' + way[0], way[0].capitalize(), dots()).objects.link(o); o.matrix_basis = M; q = o.dotsculpt; q.role, q.file, q.way, q.kind, q.source = 'mark', file, json.dumps(way), kind, json.dumps(v); o.show_in_front = True; o.hide_render = True; o.color = (2., .25, 1., 1.) if way[0] == 'face' else (.3, 2., 1., 1.)
    if data: o.display_type = 'WIRE'
    else: o.empty_display_type = 'SPHERE'; o.empty_display_size = (v[3] if len(v) > 3 else 6 if way[0] == 'body' else 1.5) * S; o.show_name = way[0] == 'body'
def read_mark(o, S):
    q = o.dotsculpt; v = json.loads(q.source); M = o.matrix_world if o.parent else o.matrix_basis; grown = [abs(k) for k in M.to_scale()]
    if o.type == 'CURVE': return marks.back(q.kind, v, units([(M @ b.co)[:] for b in o.data.splines[0].bezier_points], S)) if len(o.data.splines) and len(o.data.splines[0].bezier_points) > 1 else v
    if o.type == 'MESH': c = np.array([k.co[:] for k in o.data.vertices]); lo, hi = c.min(0), c.max(0); r = grown * (hi - lo) / 2 / S; return marks.back(q.kind, v, units(M @ Vector((lo + hi) / 2), S), (r[0], r[2]))
    return marks.back(q.kind, v, units(M.translation, S), (o.empty_display_size * sum(grown) / 3 / S,) if len(v) > 3 else None)

# ---------------------------------------------------------------- object -> part
def is_open(): s = bpy.context.scene.dotsculpt; return bool(s.loaded) and s.home == folder()
def ours(role=None): return sorted((o for o in bpy.context.scene.objects if o.dotsculpt.role and (role is None or o.dotsculpt.role == role)), key=lambda o: (len(o.name), o.name))
def found(o, S):
    M = np.array(o.matrix_world if o.parent else o.matrix_basis); me = o.data; o.update_from_editmode() if o.mode == 'EDIT' else None; n = len(me.vertices); q = np.empty(n * 3, np.float32); me.vertices.foreach_get('co', q); q = units(q.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3], S); marks = np.zeros((2, n), np.float32)
    for i, k in enumerate(('dot_a', 'dot_b')):
        if k in me.attributes: me.attributes[k].data.foreach_get('value', marks[i])
    return [(float(a), float(b), v.tolist()) for a, b, v in zip(*marks, q)]
def read(o, S, extra_points=()):
    """The part as the object shows it now. What was not touched is exactly what the file says."""
    q = o.dotsculpt; p = json.loads(q.source); k = p['kind']; lost = 0; fields_in(o, p) # first the settings: the shape is compared under the new ones
    if k == 'ball':
        M = o.matrix_world if o.parent else o.matrix_basis; at, rot, r = M.decompose(); v = np.array([c.co[:] for c in o.data.vertices]); lo, hi = v.min(0), v.max(0); e = rot.to_euler('XYZ'); sh.ball_in(p, units(M @ Vector((lo + hi) / 2), S)[0].tolist(), (np.abs(np.array(r)) * (hi - lo) / 2 / S).tolist(), math.degrees(e.y), -math.degrees(e.x))
    elif o.type == 'CURVE':
        M = o.matrix_world if o.parent else o.matrix_basis; s = o.data.splines[0] if len(o.data.splines) else None; b = s.bezier_points if s and s.type == 'BEZIER' else (); grown = sum(abs(v) for v in M.to_scale()) / 3
        if len(b) < 2: raise Fault(f'{o.name}: a line needs at least two dots, and it has to stay a Bezier curve')
        at = units([(M @ v.co)[:] for v in b], S)
        if k in ('tube','limb'): sh.tube_in(p, np.c_[at, [v.radius * grown for v in b], [v.weight_softbody for v in b], [-math.degrees(v.tilt) for v in b]])
        else: sh.outline_in(p, np.c_[at, [v.handle_left_type == 'VECTOR' == v.handle_right_type for v in b]])
    else:
        f = found(o, S)
        if k == 'rings':
            lost = sh.rings_in(p, f)
            if not p['rings']: raise Fault(f'{o.name}: no whole ring is left')
        elif k == 'hand': sh.hand_in(p, [(round(i), v) for _, i, v in f])
        else: sh.band_in(p, [(round(r), round(i), v) for r, i, v in f])
    if p.get('points') or extra_points:
        q = sh.points_in(p.get('points', []), [(round(i), v) for g in extra_points for _, i, v in found(g, S)])
        if q: p['points'] = q
        elif 'points' in p: del p['points']
    return p, lost
def free_name(name, taken):
    base = re.sub(r'[ ._]\d+$', '', name.replace('.', '_')); i = 2
    while f'{base}_{i}' in taken: i += 1
    return f'{base}_{i}'
def gather(S):
    """Everything in the scene as parts: {(file, place): (object, part)}, new ones, warnings."""
    have, new, say = {}, [], []; pts = {}
    for g in ours('points'): pts.setdefault((g.dotsculpt.file, g.dotsculpt.index), []).append(g)
    used = {o.dotsculpt.part for o in ours('shape')}; seen = set()
    for o in ours('shape'):
        key = o.dotsculpt.file, o.dotsculpt.index; twin = key in seen; seen.add(key); p, lost = read(o, S, () if twin else pts.get(key, ()))
        if lost: say.append(f'{o.name}: {lost} points between the dots left out')
        if twin: p.pop('points', None); p['name'] = free_name(o.dotsculpt.part, used); used.add(p['name']) # copied by hand
        if twin or key[1] < 0: new.append((o, p))
        else: have[key] = o, p
    return have, new, say

# ---------------------------------------------------------------- open and save
SEEN = {} # folder: the state of its files as last read or written here. Not in the scene, where an undo would turn it back
def stamp(F): return hash('\n'.join(t for t, _ in F.values()))
def load(keep=False):
    """Draw every part of the character's files. keep: the same objects stay selected."""
    s = bpy.context.scene.dotsculpt; home = folder(); F = files(home); D = F['dots.json'][1]; was = [o.name for o in bpy.context.selected_objects] if keep else []; act = getattr(bpy.context.view_layer.objects.active, 'name', None); hidden = {o.name for o in ours() if o.hide_get()}; shut = {c.name for c in root().children_recursive if (l := layer_of(c)) and l.hide_viewport}
    drop(set(ours())); clear('dots'); global QUIET
    QUIET = True; s.height = s.loaded_height = float(D.get('height', 1.7)); QUIET = False; S = size(); use = in_use(F); parts = [p for _, _, p in use]
    for f, i, p in use:
        draw(f, i, p, 'shape', parts, S)
        if p.get('points'): draw(f, i, p, 'points', parts, S)
    (ff, face), (fb, body) = extra(F, 'face'), extra(F, 'body'); on = {'kind': 'tube', 'name': '', 'on': [face.get('on', 'head')]}; front = lambda x, y: sh.lie(on, parts, x, y) - 2
    for way, kind, v in marks.listing(face, body): mark(ff if way[0] == 'face' else fb, way, kind, v, front, S)
    s.loaded = json.dumps([[f, i, p['name']] for f, i, p in use]); s.home = home; SEEN[home] = stamp(F)
    for o in ours(): o.hide_set(o.name in hidden); o.select_set(o.name in was)
    for c in root().children_recursive:
        if c.name in shut and (l := layer_of(c)): l.hide_viewport = True
    if keep and act and act in bpy.data.objects: bpy.context.view_layer.objects.active = bpy.data.objects[act]
    return len(use)
def store(home, F, new):
    out = [n for n, (_, v) in F.items() if not jsonkeep.same(v, new[n])]; [put(home, n, jsonkeep.patch(F[n][0], new[n])) for n in out]; return out
def amend(key, change):
    """Rewrite one entry of the character: change(what is there, the parts in use) gives the new value."""
    save(); home = folder(); F = files(home); new = {n: copy.deepcopy(v) for n, (_, v) in F.items()}; f, v = extra(F, key); new[f or 'dots.json'][key] = change(copy.deepcopy(v), [p for _, _, p in in_use(F)]); store(home, F, new); load(True)
def save():
    """Changes go into the file each part came from; everything else in there stays letter for letter. Returns what happened, in words."""
    s = bpy.context.scene.dotsculpt; home = folder(); F = files(home); S = size(); have, new, say = gather(S); value_ = {n: copy.deepcopy(v) for n, (_, v) in F.items()}; count = dict(changed=0, new=0, gone=0); held, rest, fresh = {}, [], []
    mine = SEEN.get(home) == stamp(F) # nobody else wrote since: the scene is the truth, also after an undo. Otherwise only what was changed here is written
    shown = [(f, i) for f, i, _ in in_use(F)]; part_at = lambda f, i: value_[f]['parts'][i] if f in value_ and i < len(value_[f].get('parts', [])) else {}
    for (f, i), (o, p) in have.items():
        if part_at(f, i).get('name') == o.dotsculpt.part: held[f, i] = o, p
        else: rest.append((o, p))
    for o, p in rest + new:
        at = next((k for k in shown if k not in held and part_at(*k)['name'] == p['name']), None) if mine or (o, p) in rest else None
        if at: held[at] = o, p
        else: fresh.append((o, p))
    was = shown if mine else [k for f, i, name in json.loads(s.loaded or '[]') if (k := next((k for k in [(f, i)] + shown if part_at(*k).get('name') == name), None))]; dead = set(was) - set(held)
    for (f, i), (o, p) in held.items():
        if not jsonkeep.same(p, part_at(f, i) if mine else json.loads(o.dotsculpt.source)): value_[f]['parts'][i] = p; count['changed'] += 1
    for f in value_: gone = {i for g, i in dead if g == f}; count['gone'] += len(gone); value_[f].update(parts=[p for i, p in enumerate(value_[f]['parts']) if i not in gone]) if gone else None
    for o, p in fresh:
        f = next((n for n in reversed(value_) if any(isinstance(q, dict) and q.get('group', 'body') == p.get('group', 'body') for q in value_[n].get('parts', []))), 'dots.json'); parts = value_[f].setdefault('parts', []); at = max((i + 1 for i, q in enumerate(parts) if isinstance(q, dict) and q.get('group', 'body') == p.get('group', 'body')), default=len(parts)); parts.insert(at, p); count['new'] += 1
    for o in ours('mark'):
        v = read_mark(o, S); d = value_.get(o.dotsculpt.file); *way, last = json.loads(o.dotsculpt.way)
        try:
            for k in way: d = d[k]
            if not jsonkeep.same(v, d[last] if mine else json.loads(o.dotsculpt.source)): d[last] = v; count['changed'] += 1
        except (KeyError, IndexError, TypeError): say.append(f'{o.name} is no longer in the file')
    if abs(s.height - s.loaded_height) > 1e-5: value_['dots.json']['height'] = round(s.height, 4); say.append('height changed')
    wrote = store(home, F, value_)
    if wrote: load(True)
    return ', '.join([f'{v} {k}' for k, v in count.items() if v] + say + [('written: ' + ', '.join(wrote)) if wrote else 'nothing to write']), bool(wrote)

# ---------------------------------------------------------------- pictures
def pictures(work):
    """The canvas of every view as a picture in the scene, so that a pixel and a dot with the same numbers lie in the same place."""
    S = size(); clear('pictures'); clear('body pictures'); n = 0
    for f, key, title in (('canvas.npz', 'pictures', 'Pictures'), ('canvas_body.npz', 'body pictures', 'Body pictures')):
        path = os.path.join(work, f)
        if not os.path.exists(path): continue
        c = coll(key, title, root())
        with np.load(path) as d:
            for v in map(str, d['views']):
                img, mask, Q, x0, y0 = (d[f'{v}_{k}'] for k in ('img', 'mask', 'Q', 'x0', 'y0')); h, w = mask.shape; a = np.concatenate([img[..., :3], np.where(mask, 1., .35)[..., None]], 2).astype(np.float32)[::-1]; to = os.path.join(work, f'scene_{key.split()[0]}_{v}.png'); im = bpy.data.images.new('x', w, h, alpha=True); im.pixels.foreach_set(a.ravel()); im.filepath_raw = to; im.file_format = 'PNG'; im.save(); bpy.data.images.remove(im)
                o = bpy.data.objects.new(f'{title.split()[0].lower()} {v}', None); c.objects.link(o); o[MARK] = key; o.empty_display_type = 'IMAGE'; o.data = bpy.data.images.load(to); o.empty_display_size = max(h, w) / float(Q) * S; o.hide_select = True; o.hide_render = True; o.use_empty_image_alpha = True; o.color[3] = .55; o.empty_image_side = 'BACK' if v == 'back' else 'FRONT'
                mid, z = (float(x0) + (w - 1) / 2 / float(Q)) * S, (1000 - float(y0) - (h - 1) / 2 / float(Q)) * S; o.location = {'front': (mid, FAR, z), 'back': (mid, -FAR, z), 'side': (-FAR, mid, z)}[v]; o.rotation_euler = (math.pi / 2, 0, math.pi / 2 if v == 'side' else 0); n += 1
        if key != 'pictures' and (l := layer_of(c)): l.hide_viewport = True
    return n
def stale(home, work):
    """Has a picture changed since the canvas was made, or is there none?"""
    path = os.path.join(work, 'canvas.npz')
    if not os.path.exists(path): return True
    D = files(home)['dots.json'][1]; pics = [v['file'] if isinstance(v, dict) else v for k in ('pictures', 'body_pictures') for v in (D.get(k) or {}).values() if v]; return any(os.path.exists(f := os.path.join(home, p)) and os.path.getmtime(f) > os.path.getmtime(path) for p in pics) or bool(D.get('body_pictures')) != os.path.exists(os.path.join(work, 'canvas_body.npz'))

def spots(p):
    """Places in a view that lie on the part, to read its colour from: (view, [(x, d, y), ...])."""
    k = p['kind']; v = 'side' if sh.side(p) else 'back' if p.get('face') == 'back' else 'front'
    if k == 'rings': q = sh.rings_out(p); q = np.concatenate([q[:, 1], (q[1:, 1] + q[:-1, 1]) / 2])
    elif k == 'ball': q = [sh.ball_out(p)[0]]
    elif k == 'hand': a = np.array(sh.hand_out(p)); q = [(a[0] + a[1]) / 2, a[0] * .7 + a[1] * .3]
    elif 'dots' not in p: q = [[0, 0, sum(p['rows']) / 2]]
    else:
        q = sh.tube_out(p, ())[:, :3] if k in ('tube','limb') else sh.outline_out(p, ())[:, :3]
        q = np.concatenate([q, (q[1:] + q[:-1]) / 2]) if k in ('tube','limb') else np.concatenate([q.mean(0)[None], (q + q.mean(0)) / 2])
    return v, np.asarray(q, float)
def pick(work, view, places):
    """The colour the picture shows at these places, or None."""
    path = os.path.join(work, 'canvas.npz')
    if not os.path.exists(path): return None
    with np.load(path) as d:
        view = view if view in d['views'] else str(d['views'][0]); img, mask, Q, x0, y0 = (d[f'{view}_{k}'] for k in ('img', 'mask', 'Q', 'x0', 'y0')); got = []
        for x, dep, y in places:
            i, j = int(((dep if view == 'side' else x) - x0) * Q), int((y - y0) * Q); r = max(int(1.5 * Q), 1); w = (slice(max(j - r, 0), max(j + r + 1, 0)), slice(max(i - r, 0), max(i + r + 1, 0))); m = mask[w]; got += [np.median(img[w][m][:, :3], 0)] if m.any() else []
    return tuple(np.median(got, 0).tolist()) if got else None

# ---------------------------------------------------------------- results
def bring(path, key, title, want, before=''):
    """Objects out of a finished file, in place of the ones from last time. before: goes in front of their names, where a part may have the same one."""
    if not os.path.exists(path): return 0
    clear(key)
    with bpy.data.libraries.load(path, link=False) as (src, dst): names = [n for n in src.objects if want(n)]; dst.objects = list(names)
    c = coll(key, title, root()); got = [o for o in dst.objects if o]; [c.objects.link(o) for o in got]
    for o in got: o[MARK] = key; o.select_set(False)
    for n, o in zip(names, dst.objects):
        if o and before: o.name = before + n
    return sum(sum(len(f.vertices) - 2 for f in o.data.polygons) for o in got if o.type == 'MESH')
def base(home):
    try: names = set(json.load(open(os.path.join(home, 'base.labels.json'), encoding='utf-8'))['groups'])
    except (OSError, ValueError, KeyError): names = None
    n = bring(os.path.join(home, 'base.blend'), 'base', 'Base', lambda k: k in names if names else k != 'dots' and not k.startswith(('picture ', 'cam')), 'base: '); show('game', False); show('base', True); return n
def unbuilt(home, work):
    """Were the dots written after the last build?"""
    try: at = os.path.getmtime(os.path.join(work, 'base.npz')); return any(os.path.getmtime(os.path.join(home, n)) > at for n in files(home))
    except OSError: return True
def no_face(home):
    """Is there a face the rig can move? It wants the outlines of eyes, brows and lips."""
    path = os.path.join(home, 'character.py')
    if os.path.exists(path): t = text_of(path); return not all(re.search(rf'^{k} *=', t, re.M) for k in ('EYES', 'BROWS', 'LIPS'))
    f = extra(files(home), 'face')[1]; return not all(f.get(k) for k in ('eyes', 'brows', 'lips'))
def game(home, work, out):
    """The furthest the clean-up has come: the rigged model, or the reduced one with its paint."""
    try: name = next(l.split('=', 1)[1] for l in open(os.path.join(home, 'character.py'), encoding='utf-8') if l.startswith('NAME')); name = ast.literal_eval(name.strip()); name = name if isinstance(name, str) else name[0]
    except (OSError, StopIteration, SyntaxError, ValueError): name = os.path.basename(home)
    done, low = os.path.join(out, f'{name}.blend'), os.path.join(work, 'low.blend'); fresh = lambda a, b: os.path.exists(a) and (not os.path.exists(b) or os.path.getmtime(a) >= os.path.getmtime(b))
    if fresh(done, low): n = bring(done, 'game', 'Game model', lambda k: True)
    else:
        n = bring(low, 'game', 'Game model', lambda k: k == 'low'); paint = os.path.join(work, 'paint.png')
        for o in coll('game', '', make=False).objects if n else ():
            o.name = 'reduced'; m = bpy.data.materials.new('paint'); m.use_nodes = True; o.data.materials.clear(); o.data.materials.append(m)
            if fresh(paint, low): t = m.node_tree.nodes.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(paint); m.node_tree.links.new(t.outputs[0], next(k for k in m.node_tree.nodes if k.type == 'BSDF_PRINCIPLED').inputs['Base Color']); m.node_tree.nodes.active = t
    if n: show('base', False); show('dots', False); show('game', True)
    return n
def show(key, on=None):
    """Switch one of our collections on or off; without on: tell."""
    c = coll(key, '', make=False); l = layer_of(c) if c else None
    if l is None: return None
    if on is not None: l.hide_viewport = not on
    return not l.hide_viewport
