"""What a part of dots.json looks like as points to grab, and back again. No Blender in here; places are x, d, y in canvas units.
Reading back compares with what the part itself gives: only what was really moved is written, everything else keeps the number it had."""
import copy, json, numpy as np
from .engine import dotkit as dk
EPS = .006 # units; a hundredth of a millimetre
SHAPES = {'rings': 'rings', 'tube': 'dots', 'limb': 'dots', 'ball': 'size', 'hand': 'wrist', 'plate': 'dots', 'layer': None}

def tidy(v): v = round(float(v), 2); return int(v) if v == int(v) else v
def moved(new, old, eps=EPS): return abs(new - old) > eps
def known(p):
    """Can this part be shown? Anything else stays in the file as it is."""
    k = p.get('kind'); return isinstance(p.get('name'), str) and k in SHAPES and (SHAPES[k] in p if SHAPES[k] else 'dots' in p or 'rows' in p)
def side(p): return p.get('view') == 'side'
def names_on(p): on = p.get('on') or []; return [on] if isinstance(on, str) else list(on)
def laid(p): return p['kind'] == 'layer' or bool(p.get('on')) and p['kind'] in ('tube', 'plate') and 'from' not in p

# ---------------------------------------------------------------- where the surface below lies, for dots without a depth of their own
def section(p, y):
    """Middle and half widths of a rings part in one row, or None."""
    r = dk.ring_table(p);
    if not r[0][0] - 4 <= y <= r[0][-1] + 4: return None
    l, r_, f, b, e = (float(dk.curve(r[0], v, y)) for v in r[1:6]); return (l + r_) / 2, max((r_ - l) / 2, .3), (f + b) / 2, max((b - f) / 2, .3), max(e, 1.)
def surface(p, parts, a, y, seen=()):
    """Depth (x for a side view) at which something laid on other parts meets them, seen from its own side; roughly, for showing it."""
    s = side(p); far = (p.get('face') == 'back') != s; sg = 1 if far else -1; on = names_on(p); hit = []
    for q in parts:
        if q is p or q['name'] in seen or not known(q) or q.get('cut') or (on and q['name'] not in on and q.get('group', 'body') not in on) or (not on and (q['kind'] == 'layer' or q.get('group', 'body') != p.get('group', 'body'))): continue
        for m in ((1, -1) if q.get('mirror') else (1,)):
            u = a if s else a * m # mirrored parts lie on the other side of x = 0
            if q['kind'] == 'rings':
                c = section(q, y)
                if c is None: continue
                cx, hx, cd, hd, e = c; w = abs(u - (cd if s else cx)) / (hd if s else hx)
                if w < 1.05: v = max(1 - w ** e, 0) ** (1 / e); hit.append((cx * m + sg * hx * v) if s else cd + sg * hd * v)
            elif q['kind'] == 'layer' and on: v = surface(q, parts, a, y, (*seen, p['name'])); hit += [v + sg * q.get('thick', 3.)] if v is not None else []
            elif q['kind'] in ('limb','tube') and not laid(q): C, r, rb, _ = dk.tube_line(dict(q)); g = np.hypot(C[:, 1 if s else 0] - u, C[:, 2] - y); i = int(np.argmin(g)); hit += [float(C[i, 0] * m + sg * r[i] if s else C[i, 1] + sg * rb[i])] if g[i] < max(r[i], rb[i]) * 1.1 else []
            elif q['kind'] == 'ball': c, r = q['at'], q['size']; w = ((u - c[2 if s else 0]) / r[2 if s else 0]) ** 2 + ((y - c[1]) / r[1]) ** 2; hit += [(c[0] * m + sg * r[0] * (1 - w) ** .5) if s else c[2] + sg * r[2] * (1 - w) ** .5] if w < 1 else []
            elif q['kind'] == 'plate' and 'from' not in q and np.ptp([v[1] for v in q['dots']]) > 0 and min(v[1] for v in q['dots']) <= y <= max(v[1] for v in q['dots']) and min(v[0] for v in q['dots']) <= u <= max(v[0] for v in q['dots']): hit.append(np.mean([v[2] if len(v) > 2 else q.get('d', 0.) for v in q['dots']]) + sg * q.get('thick', 3.))
    return (max if far else min)(hit) if hit else None
def lie(p, parts, a, y):
    v = surface(p, parts, a, y); return p.get('d', 0.) if v is None else v

# ---------------------------------------------------------------- rings: four points each, left front right back
SIDES = ((0, 1, 0), (1, 3, 1), (2, 2, 0), (3, 4, 1)) # role, its place in the ring's list, the axis that counts
def rings_out(p):
    t = dk.ring_table(p); o = np.argsort([float(r[0]) for r in p['rings']], kind='stable'); q = np.empty((len(o), 5)); q[o] = np.stack([np.asarray(v, float) for v in t[:5]], 1); y, l, r, f, b = q.T; m, c = (f + b) / 2, (l + r) / 2
    return np.stack([np.c_[l, m, y], np.c_[c, f, y], np.c_[r, m, y], np.c_[c, b, y]], 1)
def rings_in(p, found):
    """found: [(ring, role, place), ...]. Ring 2.5 came out of a loop cut between 2 and 3; a ring found twice was extruded or copied; one not found was deleted."""
    old = rings_out(p); by = {}; out = []; lost = 0
    for t, k, at in found:
        if abs(k - round(k)) > .01: lost += 1; continue
        by.setdefault(round(t, 3), {}).setdefault(int(round(k)), []).append(at)
    for t in sorted(by):
        for n in range(max(map(len, by[t].values()))):
            q = {k: v[n] for k, v in by[t].items() if len(v) > n}; i = int(round(t))
            if n == 0 and abs(t - i) < .002 and i < len(old): # a ring that was there
                row = list(p['rings'][i]); dy = max((q[k][2] - old[i, k, 2] for k in q), key=abs)
                if abs(dy) > EPS: row[0] = tidy(row[0] + dy)
                for k, col, ax in SIDES:
                    if k in q and moved(q[k][ax], old[i, k, ax]): row += [None] * (col + 1 - len(row)); row[col] = tidy(q[k][ax])
            elif len(q) == 4:
                row = [np.mean([v[2] for v in q.values()]), q[0][0], q[2][0], q[1][1], q[3][1]]; near = [p['rings'][k][5] for k in {int(np.floor(t)), int(np.ceil(t))} if k < len(old) and len(p['rings'][k]) > 5 and p['rings'][k][5] is not None]; row = [tidy(v) for v in row + ([np.mean(near)] if near else [])]
            else: lost += 1; continue
            for a, b in ((1, 2), (3, 4)):
                if len(row) > b and row[a] is not None and row[b] is not None and row[a] > row[b]: row[a], row[b] = row[b], row[a]
            out.append((t, n, row))
    if [o[2] for o in out] != p['rings']: p['rings'] = [o[2] for o in (sorted(out, key=lambda o: o[2][0]) if len(out) != len(old) else out)]
    return lost
def band_out(p, parts, n=24):
    """A layer given by rows only: one loop for each of its two rows, laid round what is below."""
    q = [r for r in parts if known(r) and r['kind'] == 'rings' and not r.get('cut') and (r['name'] in names_on(p) or r.get('group', 'body') in (names_on(p) or [p.get('group', 'body')])) and r is not p]; t = np.arange(n) * 2 * np.pi / n; out = []
    for y in p['rows']:
        c = [s for r in q if (s := section(r, y))]; cx, hx, cd, hd, e = max(c, key=lambda s: s[1]) if c else (0, 60, 0, 40, 2); h = p.get('thick', 3.); f = lambda v: np.sign(v) * np.abs(v) ** (2 / e); d = cd + (hd + h) * f(np.sin(t)); out.append(np.c_[cx + (hx + h) * f(np.cos(t)), d, y - (d - p.get('d', 0.)) * p.get('tilt', 0.)])
    return np.stack(out)
def band_in(p, found):
    rows = list(p['rows'])
    for k in (0, 1):
        dy = [at[2] + (at[1] - p.get('d', 0.)) * p.get('tilt', 0.) - rows[k] for r, i, at in found if r == k]
        if dy and abs(v := max(dy, key=abs)) > EPS: rows[k] = tidy(rows[k] + v)
    if rows != p['rows']: p['rows'] = rows

# ---------------------------------------------------------------- lines: tubes and outlines
def follow(old, new):
    """For each point of the new line the point of the old one it was, or None. Points may have been added, deleted and moved since."""
    n, m = len(old), len(new)
    if n == m: return list(range(n))
    eq = np.abs(np.asarray(old)[:, None] - np.asarray(new)[None]).max(2) < 2 * EPS; L = np.zeros((n + 1, m + 1), int)
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1): L[i, j] = L[i + 1, j + 1] + 1 if eq[i, j] else max(L[i + 1, j], L[i, j + 1])
    out = [None] * m; i = j = 0; gaps = [[-1, -1]]
    while i < n and j < m:
        if eq[i, j]: out[j] = i; gaps.append([i, j]); i += 1; j += 1
        elif L[i + 1, j] >= L[i, j + 1]: i += 1
        else: j += 1
    for (a, b), (c, d) in zip(gaps, gaps[1:] + [[n, m]]): # as many gone as new in between: they were moved
        if c - a == d - b: out[b + 1:d] = range(a + 1, c)
    return out
def ratio(p, v): return max(v[2] * p.get('flat', 1.), .6) / max(v[2], 1e-3) if len(v) < 5 or v[4] is None else v[4] / max(v[2], 1e-3)
def turns(p): t = p.get('twist', 0.); return [float(t)] * len(p['dots']) if not isinstance(t, list) else [float(t[min(i, len(t) - 1)]) if t else 0. for i in range(len(p['dots']))]
def tube_out(p, parts):
    """One row for each dot: x, d, y, half width, half depth : half width, twist in degrees."""
    s = side(p); out = []
    for v, w in zip(p['dots'], turns(p)): d = lie(p, parts, *v[:2]) if laid(p) else p.get('d', 0.) if len(v) < 4 or v[3] is None else v[3]; out.append([*((d, v[0]) if s else (v[0], d)), v[1], v[2], ratio(p, v), w])
    return np.array(out, float)
def tube_in(p, new):
    old = tube_out(p, ()); new = np.array(new, float); s = side(p); ia, id_ = (1, 0) if s else (0, 1); new[:, id_] = p.get('d', 0.) if laid(p) else new[:, id_]; frm = follow(old[:, :3], new[:, :3]); dots, tw = [], []
    for n, i in zip(new, frm):
        if i is None:
            v = [tidy(n[ia]), tidy(n[2]), tidy(n[3])]; d = None if laid(p) or not moved(n[id_], p.get('d', 0.)) else tidy(n[id_]); h = tidy(n[3] * n[4]) if abs(n[4] - ratio(p, v)) > .01 else None; v += [d, h] if h is not None else [d] if d is not None else []; tw.append(tidy(n[5]))
        else:
            o = old[i]; v = list(p['dots'][i])
            for k, a in ((0, ia), (1, 2)): v[k] = tidy(n[a]) if moved(n[a], o[a]) else v[k]
            if moved(n[id_], o[id_]) and not laid(p): v += [None] * (4 - len(v)); v[3] = tidy(n[id_])
            r, h = moved(n[3], o[3], 1e-4 * max(o[3], 1)), moved(n[4], o[4], 1e-3)
            if r: v[2] = tidy(n[3])
            if h or (r and len(v) > 4 and v[4] is not None): v += [None] * (5 - len(v)); v[4] = tidy(n[3] * n[4])
            tw.append(tidy(n[5]) if moved(n[5], o[5], .02) else turns(p)[i])
        dots.append(v)
    if dots != p['dots']:
        if isinstance(p.get('twist'), list): p['twist'] = tw
        p['dots'] = dots
    if any(moved(a, b, .02) for a, b in zip(tw, turns(p))): p['twist'] = tw[0] if len(set(tw)) == 1 else tw
def corners(p):
    """The outline's dots as single points: which entries belong to each, and is it a sharp corner (given twice)?"""
    q, out = p['dots'], []
    for i, v in enumerate(q):
        if out and q[out[-1][-1]][:2] == v[:2]: out[-1].append(i)
        else: out.append([i])
    if len(out) > 1 and q[0][:2] == q[-1][:2]: out[0] = out.pop() + out[0]
    return out
def near_end(p): return min((p['from'], p['to']), key=abs) # of a cut that reaches from one depth to another
def outline_out(p, parts):
    """x, d, y, corner for each point of a closed outline."""
    s = side(p); hard = not p.get('smooth', True); out = []
    for c in corners(p): v = p['dots'][c[0]]; d = lie(p, parts, *v[:2]) if laid(p) else near_end(p) if 'from' in p else v[2] if len(v) > 2 and v[2] is not None else p.get('d', 0.); out.append([*((d, v[0]) if s else (v[0], d)), v[1], hard or len(c) > 1])
    return np.array(out, float)
def outline_in(p, new):
    old = outline_out(p, ()); new = np.array(new, float); c = corners(p); s = side(p); ia, id_ = (1, 0) if s else (0, 1); hard = not p.get('smooth', True); free = not laid(p); new[:, id_] = new[:, id_] if free else p.get('d', 0.); frm = follow(old[:, :3], new[:, :3]); shift = [n[id_] - old[i][id_] for n, i in zip(new, frm) if i is not None]
    if free and shift and np.ptp(shift) < 2 * EPS and abs(shift[0]) > EPS: # the whole outline went to another depth
        dz = float(np.mean(shift)); new[:, id_] -= dz
        if 'from' in p: p['from'], p['to'] = tidy(p['from'] + dz), tidy(p['to'] + dz)
        else:
            if any(len(v) < 3 for v in p['dots']) or 'd' in p: p['d'] = tidy(p.get('d', 0.) + dz)
            p['dots'] = [v[:2] + [tidy(v[2] + dz)] + v[3:] if len(v) > 2 else v for v in p['dots']]
        old = outline_out(p, ())
    put, out = {}, []; free &= 'from' not in p
    for n, i in zip(new, frm):
        if i is None: v = [tidy(n[ia]), tidy(n[2])] + ([tidy(n[id_])] if free and (moved(n[id_], p.get('d', 0.)) or len(p['dots'][0]) > 2) else []); out.append([v] + ([list(v)] if n[3] > .5 and not hard else [])); continue
        o, rows = old[i], []
        for k in c[i]:
            v = list(p['dots'][k]); v[0] = tidy(n[ia]) if moved(n[ia], o[ia]) else v[0]; v[1] = tidy(n[2]) if moved(n[2], o[2]) else v[1]
            if free and moved(n[id_], o[id_]): v[2:3] = [tidy(n[id_])]
            rows.append(v); put[k] = v
        if not hard and (n[3] > .5) != (len(rows) > 1): rows = rows[:1] * (2 if n[3] > .5 else 1); put = None if put is None else {'new': 1}
        out.append(rows)
    q = [put[k] for k in range(len(p['dots']))] if len(put) == len(p['dots']) and 'new' not in put and None not in frm else [list(v) for r in out for v in r]
    if q != p['dots']: p['dots'] = q

# ---------------------------------------------------------------- balls, hands, loose dots
def ball_out(p): c, r = p['at'], p['size']; return [c[0], c[2] if len(c) > 2 else 0., c[1]], [r[0], r[2], r[1]], p.get('lean', 0.), p.get('pitch', 0.)
def ball_in(p, at, size, lean, pitch):
    a, s, l, t = ball_out(p); q, r = list(p['at']), list(p['size'])
    for k, j in ((0, 0), (1, 2), (2, 1)): # x, y, d in the file
        if moved(at[j], a[j]): q += [0] * (k + 1 - len(q)); q[k] = tidy(at[j])
        if moved(size[j], s[j]): r[k] = tidy(size[j])
    if q != p['at']: p['at'] = q
    if r != p['size']: p['size'] = r
    for k, new, old in (('lean', lean, l), ('pitch', pitch, t)):
        if abs((new - old + 180) % 360 - 180) > .05: p[k] = tidy(new)
def hand_out(p):
    q = [p[k] if k in p else None for k in ('wrist', 'tip', 'thumb')]
    if q[1] is None: q[1] = [q[0][0], q[0][1] + 90, *q[0][2:]]
    if q[2] is None: v = dk.hand({**p, 'tip': q[1]})[-1]['_raw'][0][-1]; q[2] = [float(v[0]), float(v[2]), float(v[1])]
    return [[v[0], v[2] if len(v) > 2 else 0., v[1]] for v in q]
def hand_in(p, found):
    old = hand_out(p)
    for i, at in found:
        if i > 2 or not any(moved(a, b) for a, b in zip(at, old[i])): continue
        k = ('wrist', 'tip', 'thumb')[i]; v = list(p.get(k) or [old[i][0], old[i][2], old[i][1]]); v += [0] * (3 - len(v)); p[k] = [tidy(at[a]) if moved(at[a], old[i][a]) else v[j] for j, a in enumerate((0, 2, 1))]
def points_out(q): return [[v[0], v[2] if len(v) > 2 else 0., v[1]] for v in q]
def points_in(q, found):
    """found: [(number of the dot or None, place), ...]; a number that comes twice is a copy, so a new dot."""
    old = points_out(q); have, more = {}, []
    for i, at in found:
        if i is None or i in have or not 0 <= i < len(q): more.append([tidy(at[0]), tidy(at[2]), tidy(at[1])]); continue
        v = list(q[i]); v += [0] * (3 - len(v)) if moved(at[1], old[i][1]) else []; [v.__setitem__(j, tidy(at[a])) for j, a in ((0, 0), (1, 2), (2, 1)) if j < len(v) and moved(at[a], old[i][a])]; have[i] = v
    return [have[i] for i in sorted(have)] + more
