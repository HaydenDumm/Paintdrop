"""orient.py <file.blend> [names to repair, comma separated]: is a mesh inside out? Rays from outside; share of first hits on a face that looks away. Blender: -b -P orient.py -- file names"""
import bpy, sys, numpy as np, bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree
a = sys.argv[sys.argv.index('--') + 1:]; fix = a[1].split(',') if len(a) > 1 else []
bpy.ops.wm.open_mainfile(filepath=a[0]); rng = np.random.default_rng(1)
def bad(o):
    me = o.data; me.calc_loop_triangles(); co = [v.co.copy() for v in me.vertices]; t = BVHTree.FromPolygons(co, [tuple(p.vertices) for p in me.polygons]); n = b = 0; c = sum(co, Vector()) / len(co)
    for k in rng.integers(0, len(me.polygons), 1500):
        p = me.polygons[k]
        for s in (1, -1):
            d = p.normal * s; h = t.ray_cast(p.center + d * 1.0, -d, 2)
            if h[0]: n += 1; b += h[1].dot(d) < 0
    return b / max(n, 1)
for o in bpy.data.objects:
    if o.type != 'MESH': continue
    x = bad(o); print('ORI %-16s %5d faces, first hit looks away %.1f%%' % (o.name, len(o.data.polygons), x * 100))
    if o.name in fix and x > .3:
        bm = bmesh.new(); bm.from_mesh(o.data); seen = set(); isl = []
        for f in bm.faces:
            if f in seen: continue
            st = [f]; seen.add(f); q = []
            while st:
                g = st.pop(); q.append(g)
                for e in g.edges:
                    for h in e.link_faces:
                        if h not in seen: seen.add(h); st.append(h)
            isl.append(q)
        t = BVHTree.FromBMesh(bm); fl = 0
        for q in isl:
            s = b = 0
            for f in q[::max(1, len(q) // 200)]:
                for sg in (1, -1):
                    d = f.normal * sg; h = t.ray_cast(f.calc_center_median() + d, -d, 2)
                    if h[0] and bm.faces.ensure_lookup_table() is None and bm.faces[h[2]] in q[:0] + q if len(q) < 50 else h[0]: s += 1; b += h[1].dot(d) < 0
            if s and b / s > .5: bmesh.ops.reverse_faces(bm, faces=q); fl += 1
        bm.to_mesh(o.data); bm.free(); print('FLIPPED', fl, 'of', len(isl), '-> now %.1f%%' % (bad(o) * 100));
if fix: bpy.ops.wm.save_mainfile()
