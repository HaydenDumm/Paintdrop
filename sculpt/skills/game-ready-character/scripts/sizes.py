"""Compare snapped outlines with built part extents from their own cameras.

The measured box includes only vertices with an unobstructed ray to that view.
The unoccluded geometric extents are kept too, so an occluded part is never
automatically enlarged to fill its partially visible box.
"""
import json
from pathlib import Path

from mathutils.bvhtree import BVHTree
import numpy as np


def view_of(p):
    view = p.get('view', 'front')
    if view == 'side':
        return 'side_' if p['name'].endswith("'") else 'side'
    return 'back' if p.get('face') == 'back' else view


def drawn(p, parts):
    """Box of the traced control points after snapping, in canvas units."""
    view = view_of(p)
    side = view.startswith('side')
    kind = p['kind']
    if 'at' in p and 'size' in p:
        axes = [2 if side else 0, 1]
        c = np.asarray(p['at'])[axes]
        r = np.asarray(p['size'])[axes]
        return np.array([c-r, c+r])
    if p.get('rings'):
        lo, hi = (3, 4) if side else (1, 2)
        rows = p['rings']
        return np.array([[min(r[lo] for r in rows), min(r[0] for r in rows)],
                         [max(r[hi] for r in rows), max(r[0] for r in rows)]])
    if p.get('dots'):
        dots = p['dots']
        q = np.asarray([r[:2] for r in dots], float)
        if kind in ('tube', 'limb', 'lock'):
            r = np.array([v[2] for v in dots])[:, None]
            # Include rounded end caps and the traced half-widths.
            return np.stack([(q-r).min(0), (q+r).max(0)])
        if kind in ('strap', 'ribbon') and len(q)>1:
            half = np.broadcast_to(p.get('wide', 3.), (len(q),))
            u = np.gradient(q, axis=0)
            out = u[:, ::-1]*[1., -1.]*half[:, None]/(np.linalg.norm(u, axis=1)[:, None]+1.e-9)
            q = np.vstack([q-out, q+out])
        return np.stack([q.min(0), q.max(0)])
    if 'rows' in p:
        # A belt drawn as two heights inherits its width from its parent.
        lo, hi = (3, 4) if side else (1, 2)
        rows = sorted(p['rows'])
        for index in p.get('_on', ()):
            parent = parts[index]
            if parent.get('rings'):
                ring = np.array([r[:5] for r in sorted(parent['rings'])])
                heights = np.clip(np.r_[ring[:, 0], rows], rows[0], rows[-1])
                left = np.interp(heights, ring[:, 0], ring[:, lo]).min()
                right = np.interp(heights, ring[:, 0], ring[:, hi]).max()
                h = p.get('thick', 3.)
                return np.array([[left-h, rows[0]], [right+h, rows[-1]]])
    return None


def bounds(points, view, tree):
    """Return full and unoccluded boxes. Start each ray 0.05 mm above a vertex."""
    if len(points) == 0:
        return None, None
    direction = {'side': (1., 0., 0.), 'side_': (-1., 0., 0.),
                 'front': (0., -1., 0.), 'back': (0., 1., 0.)}[view]
    q = points[:, [int(view.startswith('side')), 2]].copy()
    z = (points+np.array(direction)*.00005).tolist()
    visible = np.fromiter((tree.ray_cast(point, direction)[0] is None for point in z),
                          count=len(points), dtype=bool)
    def box(v):
        return np.array([v.min(0), v.max(0)]) if len(v) else None
    return box(q), box(q[visible])


def metrics(lohi):
    if lohi is None:
        return None
    lo, hi = lohi
    return dict(width=round(float(hi[0]-lo[0]), 2), height=round(float(hi[1]-lo[1]), 2),
                centre=((lo+hi)/2).round(2).tolist())


def compare(parts, height, X, T, lab, inventory):
    """X in metres, height in metres, centre relative to the crown in the canvas."""
    tree = BVHTree.FromPolygons(X.tolist(), T.tolist(), all_triangles=True)
    rows = []
    order = np.argsort(lab, kind='stable')
    edges = np.searchsorted(lab[order], np.arange(len(parts)+1))
    for i, p in enumerate(parts):
        if p.get('cut'):
            continue
        view = view_of(p)
        goal = drawn(p, parts)
        ids = np.unique(T[order[edges[i]:edges[i+1]]])
        full, shown = bounds(X[ids], view, tree)
        def canvas(box):
            if box is not None:
                return metrics(np.sort(box*[1000, -1000]+[0, 1000*height], axis=0))
        row = dict(name=p['name'], group=p.get('group', 'body'), view=view,
                   drawn=metrics(goal*height if goal is not None else None),
                   actual=canvas(full), visible=canvas(shown))
        if full is None:
            row['status'] = 'missing'
        elif shown is None:
            row['status'] = 'hidden'
        elif goal is None:
            row['status'] = 'no outline'
        else:
            goal, built = row['drawn'], row['visible']
            extent = np.array([goal['width'], goal['height']])
            delta = np.array([built['width'], built['height']])-extent
            centre = np.subtract(built['centre'], goal['centre'])
            tol = np.maximum(extent*.05, 3.)
            off = np.any((np.abs(delta)>tol) | (np.abs(centre)>tol))
            row.update(size_delta=delta.round(2).tolist(), centre_delta=centre.round(2).tolist(),
                       status='check' if off else 'ok')
        rows.append(row)
    items = {}
    for name in inventory:
        label = name.casefold()
        exact = [r for r in rows if r['name'].rstrip("'").casefold() == label]
        group = [r for r in rows if label == r['group'].casefold().rstrip('s')]
        match = exact or group or [r for r in rows if label in r['name'].casefold()]
        items[name] = dict(parts=[r['name'] for r in match],
                           checks=sum(r['status']!='ok' for r in match),
                           status='missing' if not match else
                           ('ok' if all(r['status']=='ok' for r in match) else 'check'))
    return dict(units='mm', origin='canvas centreline at crown, down positive',
                tolerance='greater of 5% and 3 mm per axis', inventory=items, parts=rows)


def sizes(doc, parts):
    from kit import CHAR, w
    base = Path(w('base.npz'))
    if not base.is_file():
        raise SystemExit('Build first with dots build. Sizes need a labelled base.')
    known = json.loads((Path(CHAR)/'base.labels.json').read_text(encoding='utf-8'))
    if known['names'] != [p['name'] for p in parts]:
        raise SystemExit('Part labels changed. Run dots build again.')
    with np.load(base) as mesh:
        data = compare(parts, float(doc['height']), mesh['X'], mesh['T'], mesh['lab'],
                       doc.get('inventory', []))
    target = Path(w('sizes.json'))
    target.write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    report = data['inventory']
    def fmt(m):
        if m is None:
            return '-'
        x, y = m['centre']
        return f"{m['width']:.1f}x{m['height']:.1f} @ {x:.1f},{y:.1f}"
    print('Largest visible part     drawn mm @ centre            visible mm @ centre          verdict')
    def line(name, row, status):
        print(f"{name:<24} {fmt(row['drawn']):<28} {fmt(row['visible']):<28} {status}")
    if report:
        for name, item in report.items():
            rows = [r for r in data['parts'] if r['name'] in item['parts']]
            if not rows:
                print(name, 'missing')
                continue
            def area(row):
                v = row['visible']
                return v['width']*v['height'] if v else 0.
            chosen = max(rows, key=area)
            status = f"{item['checks']}/{len(rows)} to review" if item['checks'] else 'ok'
            line(name+' / '+chosen['name'] if name!=chosen['name'] else name, chosen, status)
    else:
        for row in data['parts']:
            line(row['name'], row, row['status'])
    print(f"{len(report)} inventory entries, {len(data['parts'])} parts. See {target}.")
    return data
