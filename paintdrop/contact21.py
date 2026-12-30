"""Sample contact witnesses on evaluated, world-space triangles."""
import bpy
import numpy as np
from mathutils import Vector, geometry


def surface(obj):
    from . import forms
    transform = np.asarray(obj.matrix_world)
    xyz = forms.field(obj.data.vertices) @ transform[:3, :3].T + transform[:3, 3]
    faces = forms.faces(obj)
    if not len(faces) or not np.isfinite(xyz).all():
        raise ValueError('Need a finite, non-empty surface on ' + obj.name)
    if obj.matrix_world.to_3x3().determinant() < 0:
        faces = faces[:, ::-1]
    return forms.tree(xyz, faces), xyz, faces


def _witness(first, second):
    """Edge-plane intersections within each triangle, including a tangency."""
    pts = []
    for corners, target in ((first, second), (second, first)):
        for n, start in enumerate(corners):
            edge = corners[n-1] - start
            hit = geometry.intersect_ray_tri(*target, edge, start)
            if hit is not None and (hit-start).length_squared <= edge.length_squared * 1.00001:
                pts.append(hit)
    return sum(pts, Vector())/len(pts) if pts else sum(first, Vector())/3


def details(a, b, hits, occluders=(), limit=256):
    """Estimated depth at crossing triangles and outside visibility on the named surfaces."""
    report = dict(samples=0, visible_samples=0, depth_mm=0., visible=False)
    if not hits:
        return report
    mm = bpy.context.scene.unit_settings.scale_length * 1000.
    epsilon = 0.01/mm
    trees = [a[0], b[0], *occluders]
    # Stratified by source triangle so a single tangled patch cannot consume all samples.
    if len(hits) > limit:
        hits = sorted(hits)[::(len(hits)+limit-1)//limit]
    report['samples'] = len(hits)
    worst = -1
    for i, j in hits:
        va = [Vector(a[1][k]) for k in a[2][i]]
        vb = [Vector(b[1][k]) for k in b[2][j]]
        na, nb = geometry.normal(*va), geometry.normal(*vb)
        w = _witness(va, vb)
        axis = (na+nb).normalized()
        # Only consider directions on the exterior of both intersecting faces.
        normals = [axis, na, nb]
        if axis.length_squared:
            side = axis.cross(na).normalized()
            normals += [(axis+sign*side).normalized() for sign in (-1., 1.)]
        visible = any(
            direction.dot(na) >= 0 and direction.dot(nb) >= 0 and direction.length_squared and
            all(tree.ray_cast(w+direction*epsilon, direction)[0] is None for tree in trees)
            for direction in normals)
        report['visible_samples'] += int(visible)
        depths = []
        for vertices, tree in ((va, b[0]), (vb, a[0])):
            d = 0.
            # A broad triangle can cross a tight sleeve even when its corners sit
            # on an adjacent edge. Include an interior and near-crossing sample.
            center = sum(vertices, Vector()) / 3
            for v in (*vertices, center, center.lerp(w, .75)):
                p, normal, _, distance = tree.find_nearest(v)
                if p is not None and (v-p).dot(normal) < 0:
                    d = max(d, distance)
            if d > epsilon:
                depths.append(d)
        depth = min(depths, default=0.) * mm
        if depth > worst:
            worst = depth
            report.update(depth_mm=round(depth, 4), location=list(w), deepest_visible=visible)
    report['visible'] = bool(report['visible_samples'])
    return report
