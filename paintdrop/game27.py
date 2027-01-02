"""Hair Studio game export. Only the copy in a scratch scene gets joined and rigged.
The ticket contains the layout and geometry. Picture reads wait until apply so a
hair_paint earlier in the same request can supply the strips.
"""
import json
from pathlib import Path
import shutil
import tempfile

import bpy
import numpy as np
from mathutils import Matrix
from mathutils.bvhtree import BVHTree

from . import core26, export22, hair26, hair27, strand26, tips29


def reduce_locks(locks, budget):
    """Price rings before building them. One tube has rows*sides-2 quads, caps included."""
    points = np.maximum(5, [int(l.settings['points']) for l in locks])
    sides = np.maximum(4, np.rint([l.settings['sides']/2 for l in locks]).astype(int)*2)
    braid = np.array([l.settings['braid']>.5 for l in locks])

    layered = [(i, l.settings) for i, l in enumerate(locks) if l.settings.get('forks')]

    def cost(p, s):
        rows = np.where(braid, (p*1.6).astype(int), p)
        total = 2*(s*rows-2)*np.where(braid, 3, 1)
        for i, settings in layered:
            total[i] += tips29.extra(settings, int(rows[i]), int(s[i]))
        return total

    def scaled(f):
        # Keep extra samples along long curves as the circumference loses sides.
        return np.maximum(5, np.rint(points*f).astype(int)), np.maximum(4, np.rint(sides*f**.5/2).astype(int)*2)

    minimum = cost(*scaled(0)).sum()
    if budget<minimum:
        raise ValueError('These locks need at least %d triangles. Raise the budget or choose fewer locks'%minimum)
    full = int(cost(points, sides).sum())
    if full>budget:
        low, high = 0., 1.
        for _ in range(20):
            f = (low+high)/2
            if cost(*scaled(f)).sum()<=budget:
                low = f
            else:
                high = f
        p, s = scaled(low)
        # Identical locks cross a rounding boundary together. Spend remaining
        # triangles on extra rings, starting with the longest guides.
        left = budget-cost(p, s).sum()
        order = np.argsort([-l.settings['length'] for l in locks])
        while left>0:
            more = cost(p+1, s)-cost(p, s)
            before = left
            for i in order:
                if p[i]<points[i] and more[i]<=left:
                    p[i] += 1
                    left -= more[i]
            if before==left:
                break
        for lock, n, k in zip(locks, p, s):
            lock.settings.update(points=int(n), sides=int(k))
    return full


def reduction_error(hair, chosen, out):
    """One-way distance, in mm, from original vertices to their own lock's
    reduced surface. A close neighbour must not hide a miss."""
    ids = out['lock']
    bounds = np.arange(len(chosen)+1)
    vertex = np.searchsorted(ids, bounds)
    face = np.searchsorted(ids[out['faces'][:, 0]], bounds)
    distances = []
    for i, name in enumerate(chosen):
        a, b = vertex[i:i+2]
        quads = out['faces'][face[i]:face[i+1]]-a
        tree = BVHTree.FromPolygons(out['verts'][a:b].tolist(), quads.tolist())
        original = strand26.build(hair.lock(name), hair.scalp.solid)
        distances.extend(tree.find_nearest(p)[3] for p in original['verts'].tolist())
    mm = np.asarray(distances)*1000
    return dict(mean=round(float(mm.mean()), 3), p95=round(float(np.percentile(mm, 95)), 3))


def source_sheet(keys, nx, ny):
    """Read live strips once per material. A plain lock uses its diffuse colour,
    or the Hair Studio root-to-tip ramp when no material was specified."""
    h, w = hair27.CH, hair27.CW
    rgba = np.ones((ny*h, nx*w, 4), 'f')
    atlas = {}
    for i, (name, cell) in enumerate(keys):
        m = bpy.data.materials.get(name or '')
        if cell is not None:
            cell = int(cell)
            if name not in atlas:
                image = hair27.pixels_of(name) if m and 'pd_strips' in m else None
                if image is None:
                    raise ValueError('Missing painted strips for %s'%name)
                atlas[name] = image, json.loads(m['pd_strips'])
            image, info = atlas[name]
            if not 0<=cell<info['count'] or image.shape[:2]!=(info['ny']*h, info['nx']*w):
                raise ValueError('Missing strip %d in %s'%(cell, name))
            x, y = cell%info['nx']*w, cell//info['nx']*h
            tile = image[y:y+h, x:x+w, :3]
        elif m:
            tile = export22._srgb(m.diffuse_color[:3])
        elif name:
            raise ValueError('Missing hair material '+name)
        else:
            tile = export22._srgb(np.linspace([.05, .028, .02], [.21, .12, .08], h))[:, None]
        x, y = i%nx*w, i//nx*h
        rgba[y:y+h, x:x+w, :3] = tile
    image = bpy.data.images.new('PD source strips', nx*w, ny*h)
    image.pixels.foreach_set(rgba[::-1].ravel())
    image.update()
    return image


def atlas_grid(count):
    """Fewest unused tiles, then closest to square. A tile is twice as tall
    as it is wide. Keep the longer texture dimension within twice the shorter."""
    layouts = []
    for nx in range(1, count+1):
        ny = -(-count//nx)
        aspect = max(nx, 2*ny)/min(nx, 2*ny)
        if aspect<=2:
            layouts.append((nx*ny, aspect, nx, ny))
    _, _, nx, ny = min(layouts)
    w = min(256, 4096//nx, 2048//ny)
    return nx, ny, (nx*w, ny*w*2)


def atlas_uv(local, index, nx, ny):
    """One island per used strip. Leave a gutter and keep +V towards the tip."""
    return (np.c_[index%nx, index//nx]+[.012, .006]+local*[.976, .988])/[nx, ny]


def pictures(stage, path, keys, nx, ny, width, height):
    """Bake unlit brush dabs once per strip, then coverage and strand relief.
    The plate's Hair UV drives the original material and Atlas receives the bake.
    """
    image = source_sheet(keys, nx, ny)
    mesh = bpy.data.meshes.new('PD strip plate')
    plate = stage.add(bpy.data.objects.new('PD strip plate', mesh))
    n = len(keys)
    local = np.tile([[0., 0.], [1., 0.], [1., 1.], [0., 1.]], (n, 1))
    cell = np.repeat(np.arange(n), 4)
    uv = atlas_uv(local, cell, nx, ny)
    mesh.from_pydata(np.c_[uv, np.zeros(n*4)].tolist(), [], np.arange(n*4).reshape(-1, 4).tolist())
    for name, a in [('Hair', local), ('Atlas', uv)]:
        mesh.uv_layers.new(name=name).data.foreach_set('uv', a.astype('f').ravel())
    mesh.uv_layers.active_index = 1
    mesh.uv_layers.active.active_render = True
    for name, values in [('strip', cell), ('lock_random', np.random.default_rng(5).random(n)[cell])]:
        mesh.attributes.new(name, 'FLOAT', 'POINT').data.foreach_set('value', values.astype('f'))
    mesh.update()
    mat = bpy.data.materials.new('PD game brushwork')
    mesh.materials.append(mat)
    paint, alpha, fine = hair27.silk(mat, image, nx, ny, bake=True)
    tree = mat.node_tree
    new, link = tree.nodes.new, tree.links.new
    channels = new('ShaderNodeCombineXYZ')
    link(alpha, channels.inputs[0])
    link(fine, channels.inputs[1])
    emit = new('ShaderNodeEmission')
    link(emit.outputs[0], new('ShaderNodeOutputMaterial').inputs[0])
    target = new('ShaderNodeTexImage')
    target.image = bpy.data.images.new('PD game bake', width, height, alpha=True, float_buffer=True)
    target.image.colorspace_settings.name = 'Non-Color'
    tree.nodes.active = target
    scene = stage.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.samples, scene.cycles.device = 1, 'CPU'

    def bake(socket):
        link(socket, emit.inputs['Color'])
        with stage.context(plate):
            status = bpy.ops.object.bake(type='EMIT', margin=3, margin_type='EXTEND', uv_layer='Atlas', use_clear=True)
        if 'FINISHED' not in status:
            raise ValueError('Could not bake the hair brushwork')
        return export22._pixels(target.image, max(width, height))

    colour = bake(paint)
    relief = bake(channels.outputs[0])
    # Release the Cycles targets before converting a potentially 4k atlas.
    baked = target.image
    bpy.data.objects.remove(plate)
    bpy.data.meshes.remove(mesh)
    bpy.data.materials.remove(mat)
    bpy.data.images.remove(baked)
    bpy.data.images.remove(image)
    if relief[..., 0].max()<.5 or np.ptp(relief[..., 1])<.01:
        raise ValueError('No brushwork reached the hair atlas')
    for row in np.split(colour, ny):
        row[..., :3] = export22._srgb(row[..., :3])
    colour[..., 3] = relief[..., 0]
    export22._save(colour, path.with_name(path.stem+'_paint.png'), True)
    del colour
    # A slight ridge on each fibre. Take derivatives inside each island, +V up.
    for row in np.split(relief, ny):
        for tile in np.split(row, nx, axis=1):
            dy, dx = np.gradient(tile[..., 1])
            normal = np.dstack([-.46*dx, -.46*dy, np.ones_like(dx)])
            normal /= np.linalg.norm(normal, axis=2, keepdims=True)
            tile[..., :3], tile[..., 3] = normal*.5+.5, 1.
    export22._save(relief, path.with_name(path.stem+'_normal.png'))
    # ORM: more occlusion near the roots and more shine on the raised strands.
    v = (np.arange(height)[:, None]+.5)%(height//ny)/(height//ny)
    relief[..., 1] = .48+.24*np.abs(relief[..., 0]-.5)
    relief[..., 0] = .7+.3*strand26.smooth(v/.4)
    relief[..., 2] = 0.
    export22._save(relief, path.with_name(path.stem+'_mask.png'))


def plan_chains(locks, out, loose, budget, to_rest):
    """Use each loose lock's own chain when it fits. Otherwise distribute
    chains over the hairstyle, comparing whole curves so locks at the same
    root that fall in different directions can move independently."""
    if budget<0:
        raise ValueError('Give a non-negative bone_budget, excluding the head')
    owners = np.full(len(locks), -1)
    ids = np.flatnonzero(loose)
    if not len(ids) or not budget:
        return owners, {}
    joints = np.bincount([b['lock'] for b in out['bones']])
    if joints[ids].sum()<=budget:
        owners[ids] = ids
    else:
        paths = np.array([strand26.resample(locks[i].x, 7).ravel() for i in ids])
        distance = np.full(len(ids), np.inf)
        seed = int(np.argmax(np.linalg.norm(paths-paths.mean(0), axis=1)))
        while budget>0 and distance[seed]>1e-8:
            i = ids[seed]
            # Prefer complete chains. A smaller explicit limit can still
            # make a short chain, even if no full one would fit.
            if budget<3 and np.isfinite(distance[seed]):
                break
            joints[i] = min(joints[i], budget)
            budget -= joints[i]
            d = np.linalg.norm(paths-paths[seed], axis=1)
            closer = d<distance
            owners[ids[closer]] = i
            distance[closer] = d[closer]
            seed = int(np.argmax(distance))
    chains = {i: hair26.turn(to_rest, strand26.resample(locks[i].x, joints[i]+1))
              for i in np.unique(owners[ids])}
    return owners, chains


def skeleton(stage, obj, head, rest, length, out, owners, chains):
    """Work in armature rest space. Only loose lengths swing, with roots held by the head."""
    rig = stage.add(bpy.data.objects.new('PD hair rig', bpy.data.armatures.new('PD hair rig')))
    groups = {}
    with stage.context(rig):
        bpy.ops.object.mode_set(mode='EDIT')
        try:
            bones = rig.data.edit_bones
            root = bones.new(head)
            root.tail = (0, 0, length)
            root.matrix = Matrix(rest)
            for i, path in chains.items():
                groups[i] = []
                parent = root
                for j, (a, b) in enumerate(zip(path, path[1:])):
                    bone = bones.new('Hair_%02d_%d'%(i+1, j+1))
                    bone.head, bone.tail = a.tolist(), b.tolist()
                    bone.parent, bone.use_connect = parent, j>0
                    groups[i].append(obj.vertex_groups.new(name=bone.name))
                    parent = bone
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')
    obj.parent = rig
    obj.modifiers.new('Hair skin', 'ARMATURE').object = rig
    anchor = obj.vertex_groups.new(name=head)
    owner = owners[out['lock']]
    along = hair26.along_of(out)
    swing = strand26.smooth(along/.35)*(owner>=0)
    anchor.add(np.flatnonzero(swing==0).tolist(), 1., 'REPLACE')
    for i in np.flatnonzero(swing>0):
        if swing[i]<1:
            anchor.add([int(i)], 1-swing[i], 'REPLACE')
        # Recompute the two nearest joints along the chosen chain. The
        # shared chain can have a different joint count from the original.
        group = groups[owner[i]]
        at = min(len(group)-1, max(0., along[i]*len(group)-.5))
        k, f = int(at), at-int(at)
        group[k].add([int(i)], float(swing[i]*(1-f)), 'REPLACE')
        if f>0:
            group[k+1].add([int(i)], float(swing[i]*f), 'REPLACE')
    return rig


def write(stage, path, out, uv, centre, binding, owners, chains):
    mesh = bpy.data.meshes.new('PD game hair')
    obj = stage.add(bpy.data.objects.new('PD game hair', mesh))
    mesh.from_pydata(out['verts'].tolist(), [], out['faces'].tolist())
    mesh.polygons.foreach_set('use_smooth', np.ones(len(mesh.polygons), bool))
    mesh.uv_layers.new(name='Hair').data.foreach_set('uv', uv.astype('f').ravel())
    mesh.update()
    radial = strand26.unit(out['verts']-centre)
    normals = strand26.unit(.42*core26.read(mesh.vertices, 'normal')+.58*radial)
    mesh.normals_split_custom_set_from_vertices(normals.tolist())
    mat = export22._material('PD hair paint', path.stem, path.parent, True)
    mesh.materials.append(mat)
    rig = skeleton(stage, obj, *binding, out, owners, chains)
    export22._write(stage, path, False)
    export22._rename(path, {obj.name: 'Hair', rig.name: 'Hair rig', mat.name: 'Painted hair'}, {mat.name})
    co = out['verts'][:, [0, 2, 1]]*[1, 1, -1]
    expected = dict(Hair=dict(triangles=out['tris'], bounds=[co.min(0), co.max(0)], keys=[], colours=False))
    _, failures, _, _ = export22._verify(path, expected, {'Hair': path.stem}, False, {'Hair': [4096]*3}, True)
    if failures:
        raise ValueError('Hair GLB failed read-back: '+', '.join(failures))


def destination(d):
    path = Path(str(d.get('file') or ''))
    if not path.is_absolute() or path.suffix.lower()!='.glb':
        raise ValueError('Give an absolute .glb file path')
    if not path.parent.is_dir():
        raise ValueError('Choose an existing export folder')
    files = [path.with_name(path.stem+'_'+kind+'.png') for kind in export22.PAIRS]+[path]
    for target in files:
        if target.exists():
            raise ValueError('Choose a new file name. Already exists: '+str(target))
    return files


def publish(folder, files, saved):
    """Exclusive creation protects files made between preview and approval."""
    for target in files:
        source = folder/target.name
        digest = export22._digest(source)
        dst = target.open('xb')
        try:
            with dst, source.open('rb') as src:
                shutil.copyfileobj(src, dst)
        except Exception:
            target.unlink(missing_ok=True)
            raise
        saved[target] = digest


def hair_game(d, stage):
    files = destination(d)
    hair = hair26.studio(d, stage)
    chosen = list(dict.fromkeys(hair.pick(d.get('locks'))))
    if not chosen:
        raise ValueError('There is no lock to export')
    budget, long = int(d.get('budget', 26000)), float(d.get('long', .2))
    if not np.isfinite(long) or long<=0:
        raise ValueError('Give a positive long lock threshold in metres')
    locks = [hair.lock(n) for n in chosen]
    loose = np.array([bool(d.get('bones', True)) and not l.frozen and not l.pins and
                      np.linalg.norm(np.diff(l.x, axis=0), axis=1).sum()>=long for l in locks])
    full = reduce_locks(locks, budget)
    s = hair.scalp
    out = strand26.bake(locks, s.solid)
    if out['tris']>budget:
        raise ValueError('The reduced mesh still exceeds the triangle budget')
    error = reduction_error(hair, chosen, out) if full>budget else dict(mean=0., p95=0.)
    if s.bone:
        bone = s.rig.data.bones[s.bone]
        binding = s.bone, np.array(bone.matrix_local), bone.length
        to_rest = binding[1]@np.linalg.inv(np.array(s.rig.matrix_world@s.rig.pose.bones[s.bone].matrix))
    else:
        to_rest = np.linalg.inv(np.array(s.head.matrix_world))
        rest = np.eye(4)
        rest[:3, 3] = hair26.turn(to_rest, s.centre-s.up*s.radius)
        rest[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
        binding = 'head', rest, 2*s.radius
    out['verts'] = hair26.turn(to_rest, out['verts'])
    centre = hair26.turn(to_rest, s.centre)
    bone_budget = int(d.get('bone_budget', 64))
    owners, chains = plan_chains(locks, out, loose, bone_budget, to_rest)
    keys = [(hair.rows[n].get('material'), hair.rows[n].get('strip')) for n in chosen]
    index = {key: i for i, key in enumerate(dict.fromkeys(keys))}
    nx, ny, dimensions = atlas_grid(len(index))
    corner = np.asarray(out['faces']).ravel()
    cells = np.asarray([index[k] for k in keys])[out['lock'][corner]]
    uv = atlas_uv(out['local'], cells, nx, ny)
    saved = {}

    def undo():
        for target, digest in saved.items():
            if target.is_file() and export22._digest(target)==digest:
                target.unlink()
        saved.clear()

    def do():
        if bpy.context.mode!='OBJECT':
            raise ValueError('Leave edit or sculpt mode before exporting hair')
        with tempfile.TemporaryDirectory(prefix='pd-hair-') as folder:
            path = Path(folder)/files[-1].name
            temp = export22.Stage()
            try:
                pictures(temp, path, index, nx, ny, *dimensions)
                write(temp, path, out, uv, centre, binding, owners, chains)
            finally:
                temp.close()
            try:
                publish(path.parent, files, saved)
            except FileExistsError as exc:
                undo()
                raise ValueError('File already exists: '+str(exc.filename)) from None
            except Exception:
                undo()
                raise

    stage.also(do, undo)
    report = dict(file=str(files[-1]), locks=len(locks), triangles=out['tris'], before=full, budget=budget,
                  strips=len(index), atlas=dimensions, bone=binding[0], chains=len(chains), vertex_error_mm=error,
                  bone_budget=bone_budget, swing_bones=sum(len(q)-1 for q in chains.values()),
                  shared_chains=int(np.count_nonzero(owners>=0))-len(chains), radial_percent=58)
    if any(k[1] is None for k in index):
        report['note'] = 'Unpainted locks use their diffuse colour or the default hair ramp'
    return report


OPS = dict(hair_game=hair_game)
READS = set()
