"""Exercise a DotSculpt rig in an unsaved scene and read each evaluated pose.

A bone has its own local axes. Specify turns in the figure's rest axes and
convert before applying, including the half-angle helpers used in the game.
"""
import json
from math import radians

import bpy
from mathutils import Matrix
import numpy as np


def running(left):
    front, back = ('L', 'R') if left else ('R', 'L')
    return {
        'thigh'+front: ('X', -54), 'shin'+front: ('X', 65),
        'thigh'+back: ('X', 27), 'shin'+back: ('X', 48),
        'uarm'+front: ('X', 38), 'farm'+front: ('X', -58),
        'uarm'+back: ('X', -32), 'farm'+back: ('X', -64),
        'spine': ('X', 10), 'chest': ('Z', 12 if left else -12),
    }


POSES = {
    'rest': {},
    'run_left': running(True), 'run_right': running(False),
    'crouch': {'thighL': ('X', -62), 'thighR': ('X', -62),
               'shinL': ('X', 90), 'shinR': ('X', 90),
               'footL': ('X', -28), 'footR': ('X', -28),
               'spine': ('X', 24), 'chest': ('X', 9)},
    'arms_up': {'uarmL': ('Y', -145), 'uarmR': ('Y', 145)},
    'turn_40': {'spine': ('Z', 20), 'chest': ('Z', 20)},
    'leg_80': {'thighL': ('X', -80)},
}


def pose(arm, turns):
    bones = arm.pose.bones
    for b in bones:
        b.matrix_basis = Matrix.Identity(4)
    for key, (axis, angle) in turns.items():
        if key not in bones:
            raise ValueError(f'Missing bone {key}. Rebuild the rig or use clips rest.')
        for name, amount in [(key, angle), ('h_'+key, angle*.5)]:
            if name in bones:
                bone = bones[name]
                basis = bone.bone.matrix_local.to_3x3()
                turn = Matrix.Rotation(radians(amount), 3, axis)
                bone.matrix_basis = (basis.inverted() @ turn @ basis).to_4x4()
    bpy.context.view_layer.update()


def surfaces(objects, layers):
    """Return evaluated vertex positions in metres, triangulation and original layer IDs."""
    dep = bpy.context.evaluated_depsgraph_get()
    parts = {}
    for ob in objects:
        obj = ob.evaluated_get(dep)
        mesh = obj.data
        mesh.calc_loop_triangles()
        if not len(mesh.loop_triangles):
            continue
        pos = np.empty((len(mesh.vertices), 3), np.float32)
        mesh.vertices.foreach_get('co', pos.ravel())
        world = np.asarray(obj.matrix_world, float)
        pos = pos @ world[:3, :3].T + world[:3, 3]
        tris = np.empty((len(mesh.loop_triangles), 3), np.int32)
        mesh.loop_triangles.foreach_get('vertices', tris.ravel())
        group = mesh.attributes.get('dot_group')
        if group is None:
            # Imported accessories never went through the main mesh's reduction.
            parts.setdefault(ob.name, []).append((pos, tris))
            continue
        face = np.empty(len(mesh.polygons), np.int32)
        ids = np.empty(len(tris), np.int32)
        mesh.loop_triangles.foreach_get('polygon_index', ids)
        group.data.foreach_get('value', face)
        labels = face[ids]-1
        for i in np.unique(labels):
            if i < 0:  # Generated mouth, hole fills and other patches
                continue
            if i >= len(layers):
                raise ValueError('Layer labels are stale. Rebuild the rig and its materials.json.')
            verts, local = np.unique(tris[labels == i], return_inverse=True)
            parts.setdefault(layers[i], []).append((pos[verts], local.reshape(-1, 3)))
    result = {}
    for name, chunks in parts.items():
        offsets = np.cumsum([0]+[len(x) for x, _ in chunks[:-1]])
        result[name] = (np.vstack([x for x, _ in chunks]),
                        np.vstack([t+off for (_, t), off in zip(chunks, offsets)]))
    return result


def exercise(path, layers, rest_only=False):
    """Open the saved rig in this standalone background process. Never save it."""
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    rig = next((o for o in scene.objects if o.type == 'ARMATURE' and 'hips' in o.pose.bones), None)
    if not rig:
        raise ValueError('No DotSculpt armature found. Run rig first.')
    if 'dot_layers' in rig:
        layers = json.loads(rig['dot_layers'])
    objects = sorted((o for o in scene.objects if o.type == 'MESH' and not o.hide_render
                      and o.find_armature() == rig), key=lambda o: o.name)
    if not any('dot_group' in o.data.attributes for o in objects):
        raise ValueError('Rig predates layer tracking. Run rig once to preserve named groups.')
    for name, turns in POSES.items():
        if rest_only and name != 'rest':
            break
        pose(rig, turns)
        yield name, surfaces(objects, layers)
