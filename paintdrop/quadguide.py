"""Independent, hidden retopology guides. Never swap a keyed production mesh."""
import bmesh
import bpy
import numpy as np

from . import forms, motion, tailor
from .portrait import bounded


def mesh_object(source, label, vertices, faces):
    data = bpy.data.meshes.new(label)
    data.from_pydata(vertices.tolist(), [], faces)
    data.update()
    guide = bpy.data.objects.new(label, data)
    bpy.context.scene.collection.objects.link(guide)
    guide.matrix_world = source.matrix_world.copy()
    guide.display_type = 'WIRE'
    guide.hide_render = True
    guide['pd_guide_source'] = source.name
    return guide


def features(face, frame):
    """Fit closed rings by casting onto the actual front or lateral relief.

    Each concentric patch is a connected quad strip with open boundaries.
    Skip a patch if its rays miss the intended side of the head.
    """
    q, origin, scale, markers = frame
    tree = forms.tree(q, forms.faces(face))
    points, faces, groups, missed = [], [], {}, []
    n = 24
    for item in markers:
        label = item['label']
        side = item['side']
        a, b = item['center']
        rw, rh = item['radii']
        corner = .026*np.sign(a) if label.startswith('Eye') else 0.
        direction = (-side,0,0) if side else (0,-1,0)
        bands = (.36,.57,.79,1.) if side else (.74,1.,1.28)
        if label.startswith('Eye'):
            bands = (.91,1.04,1.17,1.30,1.43,1.56)
        patch = []
        for size in bands:
            strip = []
            for i in range(n):
                angle = 2.*np.pi*i/n
                v = b + rh*size*np.sin(angle) + corner*np.cos(angle)
                width = min(.343,rw*size)+.045*(size-.91) if label.startswith('Eye') else rw*size
                u = a + width*np.cos(angle) + item.get('slope',0.)*(v-b)
                start = (3.*side,u,v) if side else (u,3.,v)
                hit, _, _, _ = tree.ray_cast(start,direction,3.24 if not side else 2.08)
                if hit is not None:
                    strip.append(np.array(hit))
            if len(strip)==n:
                patch.extend(strip)
                if len(patch)==3*n:
                    break
        if len(patch) != n*3:
            missed.append(label)
            continue
        ring = np.array(patch).reshape(-1,n,3)
        # Trim tiny depth spikes where a ray passes through the eyelid opening.
        axis = 0 if side else 1
        for _ in range(2):
            z = ring[:,:,axis]
            mean = .5*(np.roll(z,1,axis=1)+np.roll(z,-1,axis=1))
            z[:] = .4*z + .6*mean
        start = len(points)
        points.extend(ring.reshape(-1,3))
        groups[label] = list(range(start,len(points)))
        for off in (start,start+n):
            for i in range(n):
                j = (i+1)%n
                poly = (off+i,off+j,off+j+n,off+i+n)
                if (-side or 1)*scale[1] < 0:
                    poly = poly[::-1]
                faces.append(poly)
    if not faces:
        return dict(skipped=missed)
    obj = mesh_object(face,'PD | Feature loops',origin+np.array(points)*scale,faces)
    for name, ids in groups.items():
        obj.vertex_groups.new(name=name).add(ids,1.,'REPLACE')
    obj.hide_set(True)
    return dict(object=obj.name, patches=list(groups), skipped=missed, rings=3, quads=len(faces))


def fingers(obj, rig, aliases):
    """Build open-root digit strips with three joint rings and quad tip caps.

    Estimate the cross section from weighted samples rather than assuming
    that the bones are centred. Each ring receives a smooth phalanx blend.
    """
    q, _ = motion.local(obj,rig)
    matrix = np.array(obj.matrix_world.inverted() @ rig.matrix_world)
    rows, faces, groups = [], [], {}
    count = 8
    theta = np.arange(count)*2.*np.pi/count
    circle = np.column_stack((np.cos(theta),np.sin(theta)))
    for side in 'LR':
        for index in range(5):
            ids = [f'f{side}{index}_{j}' for j in range(3)]
            chain = [rig.data.bones.get(aliases.get(k,k)) for k in ids]
            if not all(b and obj.vertex_groups.get(b.name) for b in chain):
                continue
            weight = sum(forms.weights(obj,b.name) for b in chain)
            root = np.array(chain[0].head_local)
            direction = np.array(chain[-1].tail_local)-root
            length = np.linalg.norm(direction)
            if length < 1.e-6 or np.count_nonzero(weight>.36) < 18:
                continue
            direction /= length
            joints = [float((np.array(b.head_local)-root) @ direction / length) for b in chain[1:]]
            if min(np.diff([0., *joints, 1.])) < .14:
                continue
            # The two axes span the plane perpendicular to the digit shaft.
            first = np.cross(direction, np.eye(3)[np.argmin(abs(direction))])
            first /= np.linalg.norm(first)
            plane = np.array([first,np.cross(direction,first)])
            local = (q[weight>.36]-root)/length
            t, radial = local @ direction, local @ plane.T
            knots = np.linspace(.12,.92,9)
            centers, radii = [], []
            for k in knots:
                subset = radial[np.argsort(abs(t-k))[:max(10,len(t)//5)]]
                low, high = np.percentile(subset,[6,94],axis=0)
                centers.append((low+high)*.5)
                radii.append(.5*(high-low))
            centers = np.asarray(centers)
            radii = np.asarray(radii)
            ref = np.median(radii[2:6])
            if not .018 < ref < .32:
                continue
            radii = np.clip(radii, .65*ref,1.28*ref)
            for data in (centers,radii):
                for _ in range(2):
                    data[1:-1] = .25*(data[:-2]+2.*data[1:-1]+data[2:])
            def at(values, z):
                return np.array([np.interp(z,knots,col) for col in values.T])
            a,b = joints
            start = len(rows)
            levels = [.045, .5*a, a-.052, a, a+.052, .5*(a+b),
                      b-.05, b, b+.05, .5*(1.+b), .95, .988]
            if min(np.diff(levels)) < .008:
                continue
            for i,z in enumerate(levels):
                size = .52 if i==len(levels)-1 else .88 if i==len(levels)-2 else 1.
                ring = at(centers,z) + circle*at(radii,z)*size
                coords = root + (ring@plane + z*direction)*length
                rows.extend(coords)
                if i:
                    off = len(rows)-2*count
                    for j in range(count):
                        k = (j+1)%count
                        faces.append((off+j,off+k,off+k+count,off+j+count))
            end = len(rows)
            rows.append(root+(at(centers,1.)@plane+direction)*length)
            off = end-count
            for j in range(0,count,2):
                faces.append((off+j,off+j+1,off+(j+2)%count,end))
            window = np.r_[np.repeat(levels,count),1.]
            w0 = forms.ramp(a-.08,a+.08,window)
            w1 = forms.ramp(b-.08,b+.08,window)
            for bone, blend in zip(chain,(1.-w0,w0-w1,w1)):
                groups[bone.name] = (start,blend)
    if not rows:
        return dict(digits=0)
    points = np.array(rows)@matrix[:3,:3].T + matrix[:3,3]
    guide = mesh_object(obj,'PD | Digit loops',points,faces)
    for name,(start,values) in groups.items():
        weights = np.zeros(len(rows))
        weights[start:start+len(values)] = values
        tailor.mask(guide,name,weights)
    arm = guide.modifiers.new('PD | Finger weights','ARMATURE')
    arm.object = rig
    arm.use_deform_preserve_volume = True
    guide.hide_set(True)
    return dict(object=guide.name, digits=len(groups)//3, quads=len(faces))


def density(obj, prefix, v):
    """Reversible axis stretch. Increase edge sampling at mapped landmarks."""
    weighted = [(g.index, g.name[len(prefix):]) for g in obj.vertex_groups if g.name.startswith(prefix)]
    fields = {}
    for index, name in weighted:
        for axis, labels in ((0, ('elbow','wrist','thumb','index','ring','little','middle','ear')),
                             (2, ('knee','ankle','hip','deltoid','shoulder','mouth','upper lid','lower lid','lips','jaw','cheek'))):
            if name.startswith(labels):
                fields[index] = (axis,.72)
        if name.startswith(('thumb','index','middle','ring','little')):
            fields[index] = (None,2.4)
    maps = []
    for axis in range(3):
        p = v[:,axis]
        if np.ptp(p)<1.e-8:
            continue
        levels = np.zeros(len(v))
        for vertex in obj.data.vertices:
            for g in vertex.groups:
                if g.group in fields and fields[g.group][0] in (None,axis):
                    levels[vertex.index] = max(levels[vertex.index],g.weight*fields[g.group][1])
        if not levels.any():
            continue
        x = np.linspace(p.min(),p.max(),129)
        knots = np.zeros(128)
        np.maximum.at(knots,np.searchsorted(x[1:-1],p),levels)
        for _ in range(3):
            knots = np.convolve(knots,[.25,.50,.25],'same')
        # Positive derivative guarantees an invertible warp.
        y = x[0] + np.r_[0.,np.cumsum((1.+knots)*np.diff(x))]
        maps.append((axis,x,y))
    return maps


def untangle(guide, p):
    """Diffuse only active crossings on the guide. Retain the best sweep."""
    def inspect(q):
        guide.data.vertices.foreach_set('co',q.astype('f').ravel())
        guide.data.update()
        f = forms.faces(guide)
        tree = forms.tree(q,f)
        pairs = [(a,b) for a,b in tree.overlap(tree) if a<b and not set(f[a]).intersection(f[b])]
        return f,pairs
    f,hits = inspect(p)
    before = best = len(hits)
    size = np.ptp(p,axis=0).max()
    current = p.copy()
    for _ in range(9):
        if not hits:
            break
        weight = np.zeros(len(p))
        weight[np.unique(f[np.array(hits).ravel()])] = 1.
        mask = .8*weight+.2*forms.smooth(weight,f,2)
        avg = np.column_stack([forms.smooth(k,f,2) for k in current.T])
        current += .48*(avg-current)*mask[:,None]
        if np.max(np.linalg.norm(current-p,axis=1))>.009*size:
            break
        f,hits = inspect(current)
        if len(hits)<best:
            best,p = len(hits),current.copy()
    return p,[before,best]


def project(guide, obj, v, faces, p, prefix):
    """Attach guide regions and deform weights with closest-triangle interpolation."""
    tree = forms.tree(v, faces)
    hits = [tree.find_nearest(x) for x in p]
    if any(h[0] is None for h in hits):
        raise ValueError('No surface to fit the topology guide')
    tri = faces[[x[2] for x in hits]]
    nearest = np.array([tuple(x[0]) for x in hits])
    # Keep most of the projected relief, limiting around small triangles.
    d = bounded(p,forms.faces(guide),.76*(nearest-p))
    p = p + d
    p,contacts = untangle(guide,p)
    guide.data.vertices.foreach_set('co',p.astype('f').ravel())
    guide.data.update()
    a,b,c = v[tri].transpose(1,0,2)
    e = np.stack((b-a,c-a),axis=-1)
    uv = np.einsum('nij,nj->ni',np.linalg.pinv(e,rcond=.001),nearest-a)
    weights = np.column_stack((1.-uv.sum(axis=1),uv)).clip(0.,1.)
    arms = [m for m in obj.modifiers if m.type=='ARMATURE' and m.object]
    rig = arms[0].object if arms else None
    deform = {b.name for b in rig.data.bones if b.use_deform} if rig else set()
    ids = {g.index:g.name for g in obj.vertex_groups if g.name in deform or g.name.startswith(prefix)}
    values = {}
    for i, row in enumerate(tri):
        for j, value in zip(row,weights[i]):
            if value <= .001:
                continue
            for g in obj.data.vertices[int(j)].groups:
                name = ids.get(g.group)
                if name:
                    if name not in values:
                        values[name] = np.zeros(len(p))
                    values[name][i] += value*g.weight
    for name, w in values.items():
        if w.max()>.005:
            tailor.mask(guide,name,w)
    if rig and any(name in values for name in deform):
        arm = guide.modifiers.new('PD | Test weights','ARMATURE')
        arm.object = rig
        arm.use_deform_preserve_volume = arms[0].use_deform_preserve_volume
    # Bidirectional sampling avoids hiding a dropped finger in a one-way score.
    mm = forms.cf._scale(obj)*1000
    guide_tree = forms.tree(p,forms.faces(guide))
    source = v[::max(1,len(v)//4000)]
    a = [tree.find_nearest(x)[3] for x in p]
    b = [guide_tree.find_nearest(x)[3] for x in source]
    return dict(guide_to_source_mm=round(float(np.percentile(a,95)*mm),3),
                source_to_guide_mm=round(float(np.percentile(b,95)*mm),3),
                self_contacts=contacts,groups=len(guide.vertex_groups))


def separate_fans(guide, bm):
    """Split scans that touch only at a point, retaining every face corner."""
    bm.verts.index_update()
    bm.faces.index_update()
    coords = [v.co[:] for v in bm.verts]
    faces = [[v.index for v in f.verts] for f in bm.faces]
    for v in bm.verts:
        if v.is_manifold:
            continue
        remaining = set(v.link_faces)
        first = True
        while remaining:
            stack = [remaining.pop()]
            i = v.index if first else len(coords)
            if not first:
                coords.append(v.co[:])
            first = False
            while stack:
                f = stack.pop()
                row = faces[f.index]
                row[row.index(v.index)] = i
                for e in f.edges:
                    if v not in e.verts:
                        continue
                    for neighbor in e.link_faces:
                        if neighbor in remaining:
                            stack.append(neighbor)
                            remaining.remove(neighbor)
    guide.data.clear_geometry()
    guide.data.from_pydata(coords,[],faces)
    guide.data.update()
    bm.clear()
    bm.from_mesh(guide.data)


def topology(guide):
    bm = bmesh.new()
    try:
        bm.from_mesh(guide.data)
        degenerate = [f for f in bm.faces if f.calc_area()<=0]
        dropped = len(degenerate)
        if dropped:
            bmesh.ops.delete(bm,geom=degenerate,context='FACES')
        wires = [e for e in bm.edges if e.is_wire]
        if wires:
            bmesh.ops.delete(bm,geom=wires,context='EDGES')
        loose = [v for v in bm.verts if not v.link_edges]
        if loose:
            bmesh.ops.delete(bm,geom=loose,context='VERTS')
        if dropped or wires or loose:
            bm.to_mesh(guide.data)
            guide.data.update()
        if not bm.faces or any(len(f.verts)!=4 or f.calc_area()<=0 for f in bm.faces):
            raise ValueError('Invalid quadrilateral result. Change the face count')
        if any(not (e.is_manifold or e.is_boundary) for e in bm.edges):
            raise ValueError('Ambiguous guide edges. Split intersecting components first')
        if any(not v.is_manifold for v in bm.verts):
            separate_fans(guide,bm)
        remaining = set(bm.verts)
        components = 0
        while remaining:
            queue = [remaining.pop()]
            components += 1
            while queue:
                v = queue.pop()
                for edge in v.link_edges:
                    other = edge.other_vert(v)
                    if other in remaining:
                        remaining.remove(other)
                        queue.append(other)
        return dict(components=components, dropped=dropped,boundary_edges=sum(e.is_boundary for e in bm.edges),
                    nonmanifold_vertices=sum(not v.is_manifold for v in bm.verts),
                    quads=len(bm.faces))
    finally:
        bm.free()


def collapse(guide, target):
    """Preserve thin appendages with a coarse surface and shared midpoints."""
    def apply(mod):
        if 'FINISHED' not in bpy.ops.object.modifier_apply(modifier=mod.name):
            raise ValueError('Could not construct the quad cage')
    simplify = guide.modifiers.new('PD | Keep relief','DECIMATE')
    simplify.use_collapse_triangulate = True
    simplify.ratio = min(1., target/(2.4*len(guide.data.loop_triangles)))
    apply(simplify)
    bm = bmesh.new()
    try:
        bm.from_mesh(guide.data)
        bmesh.ops.join_triangles(bm,faces=list(bm.faces),angle_face_threshold=.7,angle_shape_threshold=.7)
        bm.to_mesh(guide.data)
        guide.data.update()
    finally:
        bm.free()
    split = guide.modifiers.new('PD | Quad split','SUBSURF')
    split.subdivision_type = 'SIMPLE'
    split.levels = 1
    apply(split)


def generate(obj, target, prefix, method='collapse'):
    """Produce a separate animation-test cage with no source keys or UV edits."""
    v = forms.coords(obj)
    f = forms.faces(obj)
    if len(f)<8 or len(f)>750000 or not np.isfinite(v).all():
        raise ValueError('Choose a finite surface with 8 to 750000 triangles')
    maps = density(obj,prefix,v)
    p = v.copy()
    for axis,x,y in maps:
        p[:,axis] = np.interp(p[:,axis],x,y)
    # Normalize only the temporary proxy. Blender rejects extremely short
    # edges in scene coordinates even on valid, metre-scale character scans.
    origin = p.mean(axis=0)
    scale = np.ptp(p,axis=0).max()/100.
    if scale < 1.e-10:
        raise ValueError('Degenerate source dimensions')
    guide = mesh_object(obj, 'PD | Quad cage ' + obj.name, (p-origin)/scale,
                        [poly.vertices[:] for poly in obj.data.polygons])
    layer = bpy.context.view_layer
    original = layer.objects.active
    try:
        bm = bmesh.new()
        try:
            bm.from_mesh(guide.data)
            bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=.0002)
            bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
            bm.to_mesh(guide.data)
        finally:
            bm.free()
        guide.data.update()
        layer.objects.active = guide
        guide.select_set(True)
        layer.update()
        if method == 'flow':
            status = bpy.ops.object.quadriflow_remesh(use_mesh_symmetry=False,
                      use_preserve_sharp=False,use_preserve_boundary=True,preserve_attributes=False,
                      smooth_normals=True,mode='FACES',target_faces=target,seed=18)
            if 'FINISHED' not in status:
                raise ValueError('QuadriFlow declined this surface. Check nonmanifold edges or loose geometry')
        elif method == 'collapse':
            collapse(guide,target)
        else:
            raise ValueError('Choose collapse or flow for the quad cage')
        report = topology(guide)
        p = forms.coords(guide)*scale+origin
        for axis,x,y in maps:
            p[:,axis] = np.interp(p[:,axis],y,x)
        report.update(project(guide,obj,v,f,p,prefix))
        report.update(object=guide.name, target=target, method=method, density_axes=[k[0] for k in maps])
        guide.select_set(False)
        guide.hide_set(True)
        return report
    except Exception:
        bpy.data.objects.remove(guide,do_unlink=True)
        raise
    finally:
        layer.objects.active = original
