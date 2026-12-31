"""One look around the finished figure: cloth through armor, faces that are inside out, shared meshes, leftovers.

Rays come from outside, like a player's eye. Nothing has to be named: when a shirt lies under a breastplate
almost everywhere, the few places where it lies on top are the fault.
"""
import json
import math
import time

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import keep24, picture24

VIEWS = [(a, 0) for a in range(0, 360, 30)]+[(a, 38) for a in range(15, 375, 60)]+[(a, -28) for a in range(45, 405, 90)]


def sweep(objects, step, depth):
    """Every visible surface point on a grid, seen from all sides."""
    deps = bpy.context.evaluated_depsgraph_get()
    cast = bpy.context.scene.ray_cast
    names = {o.name for o in objects}
    p = picture24.corners(objects)
    center, reach = (p.min(0)+p.max(0))/2, float(np.linalg.norm(np.ptp(p, axis=0)))/2+step
    face, over, places, count = {}, {}, {}, 0
    slots = {o.name: {} for o in objects}
    for angle, elevation in VIEWS:
        d, r, u = picture24.axes(angle, elevation)
        x, y = (p-center)@r, (p-center)@u
        away, back = Vector(d), Vector(-d)
        xs = np.arange(x.min()+step*.37, x.max(), step)
        ys = np.arange(y.min()+step*.41, y.max(), step)
        starts = center+d*reach+xs[:, None, None]*r+ys[None, :, None]*u
        for start in starts.reshape(-1, 3).tolist():
            at, far = Vector(start), 2*reach
            for _ in range(4):                                             # past things that do not belong to the figure
                hit, loc, n, index, o, _m = cast(deps, at, back, distance=far)
                if not hit or o.name in names:
                    break
                at = loc+back*1e-5
            if not hit or o.name not in names:
                continue
            count += 1
            slant = n.dot(away)
            key = (o.name, index)
            row = slots[o.name].get(index)
            if row is None:
                row = slots[o.name][index] = [0, 0]
            row[slant<-.02] += 1
            if slant<.2:
                # A back face means a look into a collar or a hem, where the order of the layers is the other way round.
                continue
            top, at, left = o.name, loc-n*1e-5, depth
            for _ in range(4):
                hit, low, m, _i, below, _m = cast(deps, at, -n, distance=left)
                if not hit:
                    break
                if below.name!=top and below.name in names and m.dot(n)>.5:
                    pair = (top, below.name)
                    over[pair] = over.get(pair, 0)+1
                    places.setdefault(pair, []).append((*loc, angle, elevation, (loc-low).length))
                    break
                left -= (low-at).length+1e-5
                at = low-n*1e-5
                if left<=0:
                    break
    return dict(faces=slots, over=over, places=places, rays=count)


def thickest(points, radius):
    """The spot where most of the points lie together."""
    p = np.array(points)
    q = p[np.linspace(0, len(p)-1, min(len(p), 400)).astype(int)]
    near = (np.linalg.norm(q[:, None, :3]-q[None, :, :3], axis=2)<radius).sum(1)
    c = q[np.argmax(near)]
    group = p[np.linalg.norm(p[:, :3]-c[:3], axis=1)<radius]
    view = group[:, 3:5][np.argmin(np.abs(group[:, 4]))]
    return group[:, :3].mean(0), int(len(group)), view


def shell(name, cache):
    """World triangles of a part as it stands now, with modifiers and pose."""
    if name not in cache:
        e = bpy.context.view_layer.objects[name].evaluated_get(bpy.context.evaluated_depsgraph_get())
        m = e.to_mesh()
        v = np.empty(len(m.vertices)*3, np.float32)
        m.vertices.foreach_get('co', v)
        w = np.array(e.matrix_world)
        m.calc_loop_triangles()
        f = np.empty(len(m.loop_triangles)*3, np.int32)
        m.loop_triangles.foreach_get('vertices', f)
        cache[name] = (v.reshape(-1, 3)@w[:3, :3].T+w[:3, 3]).astype(np.float32)[f.reshape(-1, 3)]
        e.to_mesh_clear()
    return cache[name]


def cuts(a, b, points, radius, cache):
    """How many triangles of the two parts really go through each other around these points. Plates that only overlap give 0."""
    p = np.array(points, np.float32)[:, :3]
    p = p[np.linspace(0, len(p)-1, min(len(p), 48)).astype(int)]
    trees = []
    for name in (a, b):
        t = shell(name, cache)
        c = t.mean(1)
        c_in = np.flatnonzero(((c>p.min(0)-radius)&(c<p.max(0)+radius)).all(1))
        close = np.zeros(len(c_in), bool)
        for q in p:
            close |= ((c[c_in]-q)**2).sum(1)<radius**2
        t = t[c_in[close]]
        if not len(t):
            return 0
        trees.append(BVHTree.FromPolygons(t.reshape(-1, 3).tolist(), np.arange(len(t)*3).reshape(-1, 3).tolist(), all_triangles=True))
    return len(trees[0].overlap(trees[1]))


def poking(seen, step, scale):
    """Places where the lower part of a pair comes out on top and cuts through the upper one. seen['mixed'] gets the pairs
    without a clear upper part, such as locks of hair on a collar."""
    out, cache = [], {}
    seen['mixed'] = []
    for (a, b), n in seen['over'].items():
        other = seen['over'].get((b, a), 0)
        share = n/(n+other)
        if n<3 or share>=.3 or (n==other):
            continue
        at, near, view = thickest(seen['places'][(a, b)], step*6)
        if near<3 or not cuts(a, b, seen['places'][(a, b)], step*2, cache):
            continue
        if share>=.12:
            seen['mixed'].append('%s / %s'%(a, b))
            continue
        depth = max(row[5] for row in seen['places'][(a, b)])
        out.append(dict(part=a, through=b, hits=n, share=round(share, 3), at=[round(float(v), 3) for v in at],
                        angle=int(view[0]), mm=round(depth*scale, 1)))
    return sorted(out, key=lambda r: -r['hits']*r['mm']**.5)


def turned(seen, objects):
    """Faces whose back is what one sees from outside, by material, since a rim or a lining is usually one material."""
    deps = bpy.context.evaluated_depsgraph_get()
    out = []
    for o in objects:
        faces = seen['faces'][o.name]
        if not faces:
            continue
        mesh = o.evaluated_get(deps).data
        table = {}
        for index, (good, bad) in faces.items():
            slot = mesh.polygons[index].material_index if index<len(mesh.polygons) else 0
            row = table.setdefault(slot, [0, 0])
            row[0] += good; row[1] += bad
        for slot, (good, bad) in table.items():
            share = bad/(good+bad)
            if bad>=4 and share>.5 or bad>=15 and share>.12:        # a few rays always slip past an edge
                mat = o.material_slots[slot].material if slot<len(o.material_slots) else None
                out.append(dict(part=o.name, material=mat.name if mat else None, share=round(share, 2), hits=bad))
    return sorted(out, key=lambda r: -r['hits'])


def triangles(objects):
    deps = bpy.context.evaluated_depsgraph_get()
    rows = {}
    for o in objects:
        mesh = o.evaluated_get(deps).data
        rows[o.name] = len(mesh.loops)-2*len(mesh.polygons) if hasattr(mesh, 'loops') else 0
    return rows


def leftovers(objects):
    """What is easy to forget: meshes that two things share, parts without the rig, missing materials, a pose."""
    out = {}
    shared = {}
    for o in objects:
        if o.data.users>1:
            twins = [x.name for x in bpy.data.objects if x.data==o.data and x!=o]
            if twins:
                shared[o.name] = twins[:3]
    if shared:
        out['shared_mesh'] = shared
    rig = keep24.rig_of(objects)
    if rig:
        loose = [o.name for o in objects if keep24.rig_of([o]) is None]
        if loose:
            out['not_on_rig'] = loose[:12]
        from mathutils import Matrix
        moved = [b.name for b in rig.pose.bones if any(abs(b.matrix_basis[i][j]-(i==j))>1e-4 for i in range(4) for j in range(4))]
        if moved:
            out['posed_bones'] = len(moved)
        bare = [o.name for o in objects if keep24.rig_of([o]) and o.vertex_groups and not any(v.groups for v in o.data.vertices[:200])]
        if bare:
            out['no_weights'] = bare[:12]
    empty = [o.name for o in objects if not o.material_slots or any(s.material is None for s in o.material_slots)]
    if empty:
        out['no_material'] = empty[:12]
    return out


def run(design):
    """design: parts, hide, poses, detail (0.5 to 3), depth_mm, show, budget."""
    began = time.perf_counter()
    unit = bpy.context.scene.unit_settings.scale_length*1000
    with keep24.kept():
        objects = picture24.parts_of(design)
        picture24.alone(objects)                     # rays and poses take twice as long with the rest of the scene around
        p = picture24.corners(objects)
        tall = float(np.ptp(p, axis=0).max())
        detail = float(np.clip(design.get('detail', 1.), .5, 3))
        step = tall/120/detail
        depth = float(design['depth_mm'])/unit if design.get('depth_mm') else tall*.008
        seen = sweep(objects, step, depth)
        out = dict(parts=len(objects), rays=seen['rays'], poking=poking(seen, step, unit)[:12], turned=turned(seen, objects)[:12])
        if seen['mixed']:
            out['mixed'] = seen['mixed'][:6]
        counts = triangles(objects)
        total = sum(counts.values())
        out['triangles'] = dict(total=total, most=dict(sorted(counts.items(), key=lambda x: -x[1])[:5]))
        budget = design.get('budget')
        if not budget and design.get('character'):
            from . import brief22
            budget = (brief22.read(design['character']) or {}).get('budget')
        if budget:
            out['triangles']['budget'] = budget
        out.update(leftovers(objects))
        rest = {(r['part'], r['through']) for r in out['poking']}
        for name in design.get('poses', []):
            rig = keep24.rig_of(objects)
            with keep24.kept():
                missing = keep24.pose(rig, name)
                posed = [r for r in poking(sweep(objects, step*1.3, depth), step*1.3, unit) if (r['part'], r['through']) not in rest]
                out.setdefault('posed', {})[name if isinstance(name, str) else 'custom'] = dict(poking=posed[:5], **({'missing_bones': missing} if missing else {}))
        out['ok'] = not out['poking'] and not out['turned'] and not any(v['poking'] for v in out.get('posed', {}).values())
        out['seconds'] = round(time.perf_counter()-began, 1)
        if design.get('show') and out['poking']:
            _, area, _ = picture24.viewport()
            with picture24.shaded(area.spaces.active, design.get('shading')):
                size = tall*.13
                sheet = np.concatenate([picture24.shoot(np.array(r['at']), r['angle'], 6, size, size, 440, 440) for r in out['poking'][:5]], 1)
            return picture24.answer(sheet, dict(order='worst places first', **out))
    return out
