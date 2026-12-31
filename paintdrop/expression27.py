"""Modelled lashes and brows. Transfer expressions and rig weights from the nearest skin."""
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree
from . import core26, lids26


def ribbon(lids, eye, tree, brow, scale):
    """Walk the rim from the inner to the outer corner. Keep the wedge tips in the same sheet."""
    ids = eye.rim[eye.upper]
    right, front, up = lids.axes
    sign = 1 if eye.side=='left' else -1
    outward = sign*right
    if sign<0:
        ids = ids[::-1]
    points = lids.w[ids]
    width = (points[-1]-points[0])@outward
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if width<1e-5 or arc[-1]<1e-5:
        raise ValueError('The eye rim is too small to follow')
    t = np.linspace(0, 1, 33)
    line = np.stack([np.interp(t*arc[-1], arc, p) for p in points.T], axis=1)
    if brow:
        # Consecutive points on a low arch with a shorter, tapering tail.
        arch = np.sin(np.pi*t**1.45)
        q = points[0]+width*((1.19*t-.05)[:,None]*outward+(.39+.12*arch+.035*t)[:,None]*up)
        hits = [tree.ray_cast(p+front*width*1.8, -front, width*3.) for p in q]
        if any(h[0] is None for h in hits):
            raise ValueError('The brow would leave the face. Check the eye placement')
        line = np.array([h[0] for h in hits])
        lift = width*scale*(.018+.097*(1-t**2)*(.68+.32*np.sin(np.pi*t)))
        line += front*width*.007
        outer = line+up*lift[:,None]
    else:
        line += front*width*.009
        lift = width*scale*(.01+.055*t**.7)
        outer = line+lift[:,None]*(up+front*.62+outward*t[:,None]*.55)
    verts = list(np.stack((line,outer),1).reshape(-1,3))
    attach = list(np.repeat(line, 2, axis=0))
    faces = [(i,i+2,i+3,i+1) for i in range(0,len(verts)-2,2)]
    if not brow:
        for start, stop, reach in ((16,18,.055),(21,24,.089),(26,28,.116),(29,32,.195)):
            tip = outer[stop]+width*scale*reach*(outward+.46*up+.23*front)
            j = len(verts)
            verts.append(tip)
            attach.append(line[stop])
            faces.extend((2*i+1, 2*i+3, j) for i in range(start,stop))
    if sign<0:
        faces = [f[::-1] for f in faces]
    return np.asarray(verts), faces, np.asarray(attach)


def piece(lids, tree, brow, scale):
    verts, faces, anchors = [], [], []
    for eye in lids.openings:
        v, f, q = ribbon(lids, eye, tree, brow, scale)
        faces.extend(tuple(k+len(verts) for k in face) for face in f)
        verts.extend(v)
        anchors.extend(q)
    # Map to the three corners of each supporting triangle. This preserves a
    # blink even if the head has a non-uniform parent or a posed head bone.
    support = [tree.find_nearest(q) for q in anchors]
    ids = np.array([lids.skin_faces[h[2]] for h in support])
    tri = lids.w[ids]
    origin = tri[:,0]
    edges = tri[:,1:]-origin[:,None]
    weights = [np.linalg.lstsq(e.T, np.array(h[0])-a, rcond=None)[0] for e,h,a in zip(edges,support,origin)]
    weights = np.column_stack([1-np.sum(weights,axis=1),weights])
    st, head = lids.stage, lids.head
    matrices = np.einsum('nk,nkij->nij',weights,st.matrices(head)[ids])
    co = np.linalg.solve(matrices[:,:3,:3], (verts-matrices[:,:3,3])[:,:,None])[:,:,0]
    keys = {}
    for name in st.blocks(head):
        key = head.data.shape_keys.key_blocks[name]
        delta = st.coords(head,name)-st.coords(head,key.relative_key.name)
        move = np.einsum('nk,nki->ni',weights,delta[ids])
        if np.max(np.abs(move))>1e-8:
            keys[name] = co+move
    groups = {}
    for j, (indices, factors) in enumerate(zip(ids, weights)):
        for i, w in zip(indices, factors):
            for g in head.data.vertices[int(i)].groups:
                values = groups.setdefault(head.vertex_groups[g.group].name, {})
                values[j] = values.get(j, 0.)+w*g.weight
    return co, faces, keys, groups


def expression(d, stage):
    style = d.get('part', 'both')
    scale = float(d.get('thickness', 1))
    if style not in ('both','lashes','brows') or not .25<=scale<=3:
        raise ValueError('Use part lashes, brows or both, thickness 0.25 to 3')
    lids = lids26.Lids(d, stage)
    head = lids.head
    if head.data.shape_keys and not head.data.shape_keys.use_relative:
        raise ValueError('Relative expression keys are required')
    tree = BVHTree.FromPolygons(lids.w.tolist(), lids.skin_faces, all_triangles=True)
    pieces = {}
    for label in ('lashes','brows'):
        if style in (label,'both'):
            name = label.title()+' | '+head.name
            if bpy.data.objects.get(name):
                raise ValueError('Already present: '+name+'. Keep or rename it before making another')
            pieces[name] = piece(lids, tree, label=='brows', scale)
    source, token = head.name, head.data.session_uid
    made = {}

    def undo():
        for name, uid in made.items():
            obj = bpy.data.objects.get(name)
            if obj and obj.session_uid==uid:
                mesh = obj.data
                mat = obj.active_material
                bpy.data.objects.remove(obj, do_unlink=True)
                if not mesh.users:
                    bpy.data.meshes.remove(mesh)
                if mat and not mat.users:
                    bpy.data.materials.remove(mat)

    def apply():
        current = core26.mesh(source)
        if current.data.session_uid!=token or core26.in_use(source) or any(bpy.data.objects.get(n) for n in pieces):
            raise ValueError('The head changed or is in use. Ask again')
        try:
            for name,(co, faces, keys, groups) in pieces.items():
                mesh = bpy.data.meshes.new(name)
                obj = bpy.data.objects.new(name, mesh)
                made[obj.name] = obj.session_uid
                (current.users_collection[0] if current.users_collection else bpy.context.scene.collection).objects.link(obj)
                obj.parent = current
                mesh.from_pydata(co.tolist(), [], faces)
                mesh.update()
                mat = bpy.data.materials.new(name)
                mesh.materials.append(mat)
                mat.diffuse_color = (.045,.019,.03,1) if name.startswith('Brows') else (.012,.005,.016,1)
                mat.use_nodes = True
                mat.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value = mat.diffuse_color
                if keys:
                    obj.shape_key_add(name='Basis')
                    for title, coords in keys.items():
                        block = obj.shape_key_add(name=title, from_mix=False)
                        block.data.foreach_set('co', coords.astype(np.float32).ravel())
                        ref = current.data.shape_keys.key_blocks[title]
                        block.slider_min, block.slider_max = ref.slider_min, ref.slider_max
                        driver = block.driver_add('value').driver
                        driver.type = 'AVERAGE'
                        var = driver.variables.new()
                        var.type = 'SINGLE_PROP'
                        target = var.targets[0]
                        target.id_type, target.id = 'KEY', current.data.shape_keys
                        target.data_path = ref.path_from_id('value')
                for group, values in groups.items():
                    vg = obj.vertex_groups.new(name=group)
                    for index, weight in values.items():
                        if weight>1e-6:
                            vg.add([index], min(1., weight), 'REPLACE')
                for mod in current.modifiers:
                    if mod.type=='ARMATURE' and mod.object:
                        copied = obj.modifiers.new('Follow face','ARMATURE')
                        copied.object = mod.object
                        copied.use_deform_preserve_volume = mod.use_deform_preserve_volume
                edge = obj.modifiers.new('Edge depth','SOLIDIFY')
                edge.thickness = (.00048 if name.startswith('Brows') else .00018)*scale
                edge.offset = 0.
        except Exception:
            undo()
            raise

    stage.also(apply, undo)
    return dict(parts=list(pieces), vertices=sum(len(v[0]) for v in pieces.values()),
                expressions={n:len(v[2]) for n,v in pieces.items()})


OPS = dict(lash_brow=expression)
READS = set()
