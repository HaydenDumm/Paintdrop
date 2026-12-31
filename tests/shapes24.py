"""Generated test figure: a rounded body on two bones, a vest around it, no artist files."""
import bpy
import numpy as np


def tube(name, radius, z0, z1, rings=40, around=48, offset=0., bump=None):
    a = np.linspace(0, 2*np.pi, around, endpoint=False)
    v, f = [], []
    for i, z in enumerate(np.linspace(z0, z1, rings)):
        r = (radius(z) if callable(radius) else radius)+offset
        for t in a:
            k = r+(bump(t, z) if bump else 0)
            v.append((k*np.sin(t), -.72*k*np.cos(t), z))
    for i in range(rings-1):
        for j in range(around):
            k = (j+1)%around
            f.append((i*around+j, i*around+k, (i+1)*around+k, (i+1)*around+j))
    m = bpy.data.meshes.new(name)
    m.from_pydata(v, [], f)
    m.update()
    o = bpy.data.objects.new(name, m)
    bpy.context.scene.collection.objects.link(o)
    m.materials.append(bpy.data.materials.get(name) or bpy.data.materials.new(name))
    return o


def shape(z):
    return .17+.035*np.cos((z-1.0)*7)


def figure():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    body = tube('Body', shape, .02, 1.8, 90)
    data = bpy.data.armatures.new('Rig')
    rig = bpy.data.objects.new('Rig', data)
    bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode='EDIT')
    low = data.edit_bones.new('hips'); low.head, low.tail = (0, 0, 0), (0, 0, .9)
    high = data.edit_bones.new('spine'); high.head, high.tail = (0, 0, .9), (0, 0, 1.8); high.parent = low
    bpy.ops.object.mode_set(mode='OBJECT')
    vest = tube('Vest', shape, 1.0, 1.5, 30, offset=.012)
    for o in (body, vest):
        z = np.array([v.co.z for v in o.data.vertices])
        for name, w in (('hips', np.clip((1.0-z)/.2+.5, 0, 1)), ('spine', np.clip((z-1.0)/.2+.5, 0, 1))):
            g = o.vertex_groups.new(name=name)
            for i in np.flatnonzero(w>0):
                g.add([int(i)], float(w[i]), 'REPLACE')
        o.parent = rig
        o.modifiers.new('Armature', 'ARMATURE').object = rig
    bpy.context.view_layer.update()
    return body, vest, rig
