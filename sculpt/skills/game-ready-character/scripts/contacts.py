"""Intersection checks for surfaces that have a common unit and layer order.

Triangles are in metres, z up. Distances reported to the artist are mm.
A BVH overlap establishes an actual crossing. Distance to the neighbouring
surface estimates penetration locally, it is not a convex hull distance.
"""
from itertools import combinations

from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np


def _unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True)+1.e-20)


class Surface:
    def __init__(self, name, X, T):
        self.name = name
        self.X = np.asarray(X, float)
        self.T = np.asarray(T, np.int32)
        self.lo, self.hi = self.X.min(0), self.X.max(0)
        self.tree = BVHTree.FromPolygons(self.X.tolist(), self.T.tolist(), all_triangles=True)
        self._normals = None

    @property
    def normals(self):
        if self._normals is None:
            a, b, c = self.X[self.T].transpose(1, 0, 2)
            n = np.cross(b-a, c-a)
            v = self.T.ravel()
            self._normals = _unit(np.stack([
                np.bincount(v, weights=np.repeat(x, 3), minlength=len(self.X))
                for x in n.T], axis=1))
        return self._normals

    def sample(self, faces):
        """Sample the actual crossed triangles, never sheets one ring away."""
        ids = self.T[faces]
        ring = np.unique(ids)
        x = np.vstack([self.X[ring], self.X[ids].mean(axis=1)])
        n = np.vstack([self.normals[ring], _unit(self.normals[ids].mean(axis=1))])
        return zip(x.tolist(), n.tolist())


class Policy:
    """Expand authored part names to the physical layer they are fused to."""
    def __init__(self, doc, names):
        self.names = list(dict.fromkeys([*doc.get('order', []), *names]))
        self.skin = {'body', 'hands', 'skin'}
        self.allow = {}
        self.allowed = set()
        self.soft = set()
        self.garments = set()
        parts = [p for p in doc.get('parts', []) if not p.get('cut')]
        owner = {p['name']: p.get('group', 'body') for p in parts}

        def resolve(name):
            return name if name in self.names else owner.get(name, name)

        for row in doc.get('touch', []):
            if not isinstance(row, (list, tuple)) or len(row)!=2 or not all(isinstance(s, str) for s in row):
                raise ValueError('touch needs pairs of part or group names, e.g. [["clip","strap"]].')
            self.allowed.add(frozenset(map(resolve, row)))
        for p in parts:
            group = p.get('group', 'body')
            if p.get('is')=='skin':
                self.skin.add(group)
            if p.get('kind') in ('fitted', 'lock', 'ruffle', 'strap', 'ribbon'):
                self.soft.add(group)
            if p.get('kind') in ('rings', 'fitted', 'ruffle', 'layer', 'strap'):
                self.garments.add(group)
            on = p.get('on') or ()
            for support in ([on] if isinstance(on, str) else on):
                key = frozenset((group, resolve(support)))
                self.allow[key] = max(self.allow.get(key, 0.), float(p.get('thick', 0.))*doc.get('height', 1.7))


def _depth(a, faces, b, opposing, exposed):
    """Find outward leaks of skin, or the signed inward sink of a solid."""
    best, at, axis = 0., None, None
    lo, hi = (b.lo-.0001).tolist(), (b.hi+.0001).tolist()
    # A strip wrapping both sides of a limb can have an open interior. A
    # remote triangle there says nothing about the local crossing.
    rim = np.zeros(len(b.X), bool)
    rim[b.T[opposing]] = True
    local = rim[b.T].any(1)
    for point, normal in a.sample(faces):
        q, n, j, distance = b.tree.find_nearest(point)
        if q is None or distance <= best or not local[j]:
            continue
        offset = Vector(point)-q
        signed = offset.dot(n)
        if exposed:
            # The two surfaces should face the same way. Reject end-caps at
            # collars and hems, and points beyond an open edge of the garment.
            if signed <= best or signed < .95*distance or n.dot(Vector(normal)) < .65:
                continue
            # Confirm the cloth is behind the skin along the outward normal.
            hit, facing, _, _ = b.tree.ray_cast(point, -n, distance*1.12+.0001)
            if hit is None or facing.dot(n) < .5:
                continue
            value = signed
        else:
            # A genuine sink is inside the other mesh's bounds. The sign of
            # the nearest normal alone is meaningless beyond a torn/open hem.
            if -signed < .95*distance or any(x<l or x>h for x,l,h in zip(point,lo,hi)):
                continue
            hit, facing, _, _ = b.tree.ray_cast(point, n, distance*1.05+.0001)
            if hit is None or facing.dot(n) < .7:
                continue
            value = -signed
        if value > best:
            best, at, axis = value, point, list(n)
    return best, at, axis


def measure(a, b, *, exposed=False, allowed=False, allowance=0., skip=None):
    """Measure a pair. For skin-to-cloth, pass skin first and exposed=True.

    skip contains face indices already crossing at rest. A new contact can
    appear elsewhere on the same garment so comparing pair names is not enough.
    """
    if np.any(np.maximum(a.lo, b.lo)-np.minimum(a.hi, b.hi) > 1.e-7):
        return None, None
    cross = a.tree.overlap(b.tree)
    if not cross:
        return None, None
    pairs = np.asarray(cross, np.int32)
    if skip is not None:
        pairs = pairs[~(np.isin(pairs[:, 0], skip[0]) & np.isin(pairs[:, 1], skip[1]))]
        if not len(pairs):
            return None, None
    left, right = (np.unique(f) for f in pairs.T)
    current = left, right
    value, at, axis = _depth(a, left, b, right, exposed)
    if not exposed:
        other = _depth(b, right, a, left, False)
        if other[0] > value:
            value, at, axis = other
    if at is None:
        at = a.X[a.T[left[0]]].mean(axis=0).tolist()
        axis = [0., -1., 0.]
    depth = value*1000
    status = 'touches' if allowed or depth <= allowance+.25 else 'clips'
    return dict(pair=[a.name, b.name], status=status,
                depth_mm=round(depth, 3), crossings=len(pairs),
                allowance_mm=round(allowance, 3), allowed=allowed,
                kind='breakthrough' if exposed else 'intersection',
                point_m=np.round(at, 6).tolist(), normal=np.round(axis, 5).tolist()), current


def inspect(parts, policy, rest=None):
    """Run narrow-phase tests only on pairs with overlapping bounds."""
    names = [g for g in policy.names if g in parts]
    names.extend(sorted(parts.keys()-set(names)))
    layers = {k: Surface(k, *parts[k]) for k in names}
    seen, found = {}, []
    for first, second in combinations(names, 2):
        a, b = layers[first], layers[second]
        key = frozenset((first, second))
        if b.name in policy.skin:
            a, b = b, a
        # Two clothing shells can intentionally enclose one another. As with
        # skin, only a leak from the inner to the outer layer is actionable.
        layered = ((a.name in policy.skin and b.name not in policy.skin)
                   or (a.name in policy.garments and b.name in policy.garments))
        row, faces = measure(a, b, exposed=layered,
                             allowed=key in policy.allowed, allowance=policy.allow.get(key, 0.),
                             skip=rest.get(key) if rest else None)
        if row:
            seen[key] = faces
            found.append(row)
    return found, seen
