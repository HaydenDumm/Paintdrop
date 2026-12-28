"""Fit a reduced mesh to its dense sculpt without changing the edge graph or triangle budget."""
import numpy as np


def dot(a, b):
    return np.einsum('ij,ij->i', a, b)


def faces(x, f):
    a, b, c = (x[f[:, j]] for j in range(3))
    return np.cross(b - a, c - a)


def refine(x, f, source, targets, tri_ids):
    """Solve a damped least squares step on fixed nearest-triangle correspondences.
    Each closest point follows a barycentric combination of its three vertices.
    """
    t = f[tri_ids]
    a, b, c = (x[t[:, j]] for j in range(3))
    u, v, r = b - a, c - a, targets - a
    uu, uv, vv = dot(u, u), dot(u, v), dot(v, v)
    det = np.maximum(uu * vv - uv * uv, 1e-30)
    j = (vv * dot(r, u) - uv * dot(r, v)) / det
    k = (uu * dot(r, v) - uv * dot(r, u)) / det
    weights = np.clip(np.column_stack((1 - j - k, j, k)), 0., 1.)
    weights /= weights.sum(1)[:, None]
    residual = source - targets
    # Prefer the unambiguous, close matches. A loose tip cannot pull a
    # neighbouring surface through itself, even if they share a material.
    distance = np.linalg.norm(residual, axis=1)
    scale = np.maximum(np.sqrt((uu + vv - uv) * (2 / 3)), 1e-8)
    confidence = 1 / (1 + (distance / (.12 * scale)) ** 2)
    flat = t.ravel()
    mass = (weights * confidence[:, None]).ravel()
    denom = np.bincount(flat, mass, len(x)) + .35
    delta = np.zeros_like(x)
    for _ in range(3):
        error = residual - np.einsum('ij,ijk->ik', weights, delta[t])
        for axis in range(3):
            gradient = np.bincount(flat, mass * np.repeat(error[:, axis], 3), len(x))
            delta[:, axis] += (gradient - .35 * delta[:, axis]) / denom
    # A displacement budget tied to local edge length, with a second cap
    # relative to overall scale. Lock unstable faces and verify again.
    limit = np.full(len(x), np.ptp(x, axis=0).max() * .0007)
    for j in range(3):
        a, b = f[:, j], f[:, (j + 1) % 3]
        cap = .18 * np.linalg.norm(x[a] - x[b], axis=1)
        np.minimum.at(limit, a, cap)
        np.minimum.at(limit, b, cap)
    delta *= np.minimum(1., limit / np.maximum(np.linalg.norm(delta, axis=1), 1e-12))[:, None]
    ref = faces(x, f)
    for _ in range(6):
        candidate = x + delta
        new = faces(candidate, f)
        bad = dot(ref, new) < .55 * dot(ref, ref)
        if not bad.any():
            # Reject any step that increases the total squared distance.
            after = residual - np.einsum('ij,ijk->ik', weights, delta[t])
            return candidate if dot(after, after).sum() < dot(residual, residual).sum() else x
        delta[f[bad]] = 0.
    return x


def fit_mesh(me, points, high_faces, high_parts, normals):
    """Use the cleaned sculpt as reference, before UV unwrapping and baking."""
    from mathutils.bvhtree import BVHTree
    x = np.empty(len(me.vertices) * 3, np.float32)
    f = np.empty(len(me.loops), np.int32)
    labels = np.empty(len(me.polygons), np.int32)
    me.vertices.foreach_get('co', x)
    me.loops.foreach_get('vertex_index', f)
    me.polygons.foreach_get('material_index', labels)
    x = x.reshape(-1, 3).astype(float)
    f = f.reshape(-1, 3)
    if not len(f) or len(f) >= len(high_faces):
        return 0, 0., 0.
    tree = BVHTree.FromPolygons(x.tolist(), f.tolist(), all_triangles=True)
    source_labels = np.full(len(points), -1, np.int32)
    source_labels[high_faces[:, 0]] = high_parts
    source_labels[high_faces[:, 1]] = high_parts
    source_labels[high_faces[:, 2]] = high_parts
    normals_high = normals(points, high_faces)
    sample_count = min(480000, len(points))
    indices = np.random.default_rng(827).choice(len(points), sample_count, replace=False)
    selected, targets, tri_ids = [], [], []
    # Chunk Python/Blender conversions, including mathutils.Vectors.
    for block in np.array_split(indices, max(1, len(indices) // 16000)):
        hits = [tree.find_nearest(q) for q in points[block].tolist()]
        ids = np.array([h[2] for h in hits])
        aligned = dot(normals_high[block], np.array([h[1] for h in hits])) > .65
        use = aligned & (labels[ids] == source_labels[block])
        selected.append(block[use])
        tri_ids.append(ids[use])
        targets.append(np.array([h[0] for h in hits])[use])
    source = points[np.concatenate(selected)]
    if not len(source):
        return 0, 0., 0.
    y = refine(x, f, source, np.concatenate(targets), np.concatenate(tri_ids))
    me.vertices.foreach_set('co', y.astype(np.float32).ravel())
    me.update()
    moved = np.linalg.norm(y - x, axis=1) * 1000
    return len(source), moved.mean(), moved.max()
