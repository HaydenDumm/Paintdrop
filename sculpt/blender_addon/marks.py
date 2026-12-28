"""Face and landmarks of the body (the entries "face" and "body" of dots.json): what can be grabbed, first guesses to start from, and back. No Blender in here."""
import numpy as np
from . import shapes as sh
EYE = ('top', 'lid', 'out', 'low', 'bed'); LIPS = ('top', 'bottom', 'line'); LINKS = ('shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle', 'toe', 'breast', 'seat')

def listing(face, body):
    """(way into the file, kind, value): oval = [x, y, half width, half height], dot = [x, y], row = [y], joint = [x, y, d, radius], line and loop = [[x, y], ...], profile = [[d, y], ...]"""
    num = lambda v, *n: isinstance(v, list) and len(v) in n and all(isinstance(k, (int, float)) for k in v); path = lambda v: isinstance(v, list) and len(v) > 1 and all(num(k, 2) for k in v); out = []
    if num(face.get('eye'), 4): out.append((('face', 'eye'), 'oval', face['eye']))
    out += [(('face', k), 'dot' if len(face[k]) == 2 else 'row', face[k]) for k in ('nose', 'mouth', 'chin') if num(face.get(k), 1, 2)]
    if path(face.get('profile')): out.append((('face', 'profile'), 'profile', face['profile']))
    for i, e in enumerate(face.get('eyes') or []): out += [(('face', 'eyes', i, k), 'line', e[k]) for k in EYE if path(e.get(k))] + ([(('face', 'eyes', i, 'iris'), 'oval', e['iris'])] if num(e.get('iris'), 4) else [])
    out += [(('face', 'brows', i), 'loop', b) for i, b in enumerate(face.get('brows') or []) if path(b)] + [(('face', 'lips', k), 'line', face['lips'][k]) for k in LIPS if path((face.get('lips') or {}).get(k))]
    return out + [(('body', k), 'joint', body[k]) for k in LINKS if num(body.get(k), 3, 4)] + ([(('body', 'waist'), 'row', body['waist'])] if num(body.get('waist'), 1) else [])
def places(kind, v, depth):
    """x, d, y of its points; depth(x, y) = where the face lies."""
    if kind == 'joint': return [[v[0], v[2], v[1]]]
    if kind == 'row': return [[0, depth(0, v[0]), v[0]]]
    if kind == 'profile': return [[0, *k] for k in v]
    q = v if kind in ('line', 'loop') else [v]; d = min(depth(*k[:2]) for k in q); return [[k[0], d, k[1]] for k in q]
def back(kind, v, new, size=None):
    """The value after its points were moved to new (x, d, y); size = half width and height of an oval, or a joint's radius."""
    ax = {'joint': (0, 2, 1), 'row': (2,), 'profile': (1, 2)}.get(kind, (0, 2)); put = lambda row, at: [sh.tidy(at[a]) if i >= len(row) or sh.moved(at[a], row[i]) else row[i] for i, a in enumerate(ax)] + list(row[len(ax):])
    if kind in ('line', 'loop', 'profile'):
        old = np.zeros((len(v), 3)); old[:, ax] = v; q = np.zeros((len(new), 3)); q[:, ax] = np.asarray(new, float)[:, ax]; return [put([], n) if i is None else put(v[i], n) for n, i in zip(q, sh.follow(old, q))]
    v = put(v, new[0]); n = len(ax)
    if size is not None: v[n:] = [sh.tidy(a) if sh.moved(a, b, .02) else b for a, b in zip(size, v[n:])]
    return v

# ---------------------------------------------------------------- first guesses, to be moved onto the picture
def face_at(head):
    """Eye, nose, mouth and chin in the usual places of a head made of rings."""
    y = [r[0] for r in head['rings']]; y0, y1 = min(y), max(y); h = y1 - y0; w = sh.section(head, y0 + .55 * h)[1]; t = sh.tidy; return dict(on=head['name'], eye=[t(.42 * w), t(y0 + .55 * h), t(.2 * w), t(.11 * w)], nose=[0, t(y0 + .72 * h)], mouth=[0, t(y0 + .81 * h)], mouth_width=t(.2 * w), chin=[0, t(y0 + .97 * h)])
def outlines(face):
    """Eyes, brows and lips round the marks. Order of the dots as in references/dots.md: top inner to outer, lid outer to inner, out from the outer tip to the lowest point, low from there to the outer corner, bed from the inner corner to the lowest point."""
    x, y, w, h = face['eye']; mx, my = face['mouth'] if len(face['mouth']) > 1 else (0, face['mouth'][0]); m = face.get('mouth_width', 9); t = sh.tidy; at = lambda q, s: [[t(s * (x + a * w)), t(y + b * h)] for a, b in q]
    eye = dict(top=((-1.05, .3), (-.55, -.95), (0, -1.35), (.6, -1.15), (1.2, -.4)), lid=((.95, -.1), (.5, -.8), (0, -1), (-.5, -.65), (-1, .35)), out=((1.2, -.4), (1, .2), (.55, .85), (0, 1.02)), low=((0, .9), (.5, .72), (.95, -.1)), bed=((-1, .35), (-.5, .75), (0, .9))); brow = ((-1, -2.5), (-.2, -3.1), (.6, -3.05), (1.35, -2.4), (.6, -2.65), (-.2, -2.65), (-.95, -2.1)); mouth = lambda q: [[t(mx + a * m), t(my + b * m)] for a, b in q]
    return dict(eyes=[dict({k: at(q, s) for k, q in eye.items()}, iris=[t(s * x), t(y), t(.5 * w), t(.9 * h)]) for s in (-1, 1)], brows=[at(brow, s) for s in (-1, 1)], lips=dict(top=mouth(((-1, 0), (-.55, -.2), (-.15, -.32), (0, -.26), (.15, -.32), (.55, -.2), (1, 0))), bottom=mouth(((1, 0), (.55, .3), (0, .42), (-.55, .3), (-1, 0))), line=mouth([(a / 5 * 1.06, .05 - .05 * abs(a) / 5) for a in range(-5, 6)])))
def twin(face):
    """The eye and brow with positive x, turned over for the other side."""
    f = lambda q: [[-v[0], *v[1:]] for v in q]; mid = lambda q: np.mean([v[0] for v in q]); e, b = face.get('eyes') or [], face.get('brows') or []
    for k, q, m, turn in (('eyes', e, lambda e: e['iris'][0], lambda e: {n: [-v[0], *v[1:]] if n == 'iris' else f(v) if isinstance(v, list) else v for n, v in e.items()}), ('brows', b, mid, f)):
        if q: r = max(q, key=m); face[k] = [turn(r), r]
def body_at(soft):
    """Joints of somebody who stands upright with the arms a little away; the side with positive x."""
    return dict(shoulder=[78, 195, 0], elbow=[96, 335, 5], wrist=[106, 465, 0], waist=[395], hip=[42, 490, 0], knee=[40, 715, 0], ankle=[38, 935, 8], toe=[42, 978, -45], **(dict(breast=[34, 272, -32, 20], seat=[38, 500, 34, 32]) if soft else {}))
