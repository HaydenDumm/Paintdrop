"""A generated figure with a badge on its front, and a painted turnaround sheet of it with known tones. No artist files."""
import bpy
import numpy as np
import shapes24

# shadow, main and light tone painted for each part, far from the colours on the model
TONES = {'Body': ('#8A4A3C', '#D98F72', '#F6C4A0'), 'Vest': ('#2A2140', '#4C3C78', '#7E68B0'), 'Badge': ('#B06A18', '#F0B030', '#FFCB58')}
OWN = {'Body': (.72, .40, .28), 'Vest': (.10, .06, .22), 'Badge': (.80, .42, .04)}
EDGE = '#FFB080'


def figure(turned=False):
    body, vest, rig = shapes24.figure()
    x, z = np.meshgrid(np.linspace(-.07, .07, 9), np.linspace(1.18, 1.36, 9))
    y = -.72*(shapes24.shape(z)+.02)*np.sqrt(np.maximum(1-(x/(shapes24.shape(z)+.02))**2, 0))
    v = np.stack([x, y, z], -1).reshape(-1, 3)
    f = [(i*9+j, i*9+j+1, i*9+j+10, i*9+j+9) for i in range(8) for j in range(8)]
    m = bpy.data.meshes.new('Badge')
    m.from_pydata(v.tolist(), [], f); m.update()
    badge = bpy.data.objects.new('Badge', m)
    bpy.context.scene.collection.objects.link(badge)
    m.materials.append(bpy.data.materials.get('Badge') or bpy.data.materials.new('Badge'))
    badge.parent = rig
    for o in (body, vest, badge):
        mat = o.data.materials[0]
        mat.use_nodes = True
        mat.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (*OWN[o.name], 1)
        mat.diffuse_color = (*OWN[o.name], 1)
        for p in o.data.polygons:
            p.use_smooth = True
    if turned:
        rig.rotation_euler.z = np.pi
    bpy.context.view_layer.update()
    return [body, vest, badge], rig


def sheet(path, objects, front=0, edge=True):
    """Front, side and back on paper that fades, each part in three known tones, warm light along the left outline."""
    from paintdrop import match25, sheets25, swatches
    drawn = match25.Figure(objects)
    high, wide = 640, 420
    out = np.empty((760, wide*3+60, 3), np.float32)
    out[:] = (np.array([.46, .41, .41])+np.linspace(.02, -.02, 760)[:, None])[:, None]
    for n, turn in enumerate((0, 90, 180)):
        d = drawn.draw(front+turn, high, wide)
        want = d['kind']>=0
        light = d['normal']@np.array([-.46, .60, .66])
        cell = out[60:60+high, 30+n*wide:30+(n+1)*wide]
        for i, name in enumerate(drawn.names):
            on = d['kind']==i
            if on.any():
                low, top = np.quantile(light[on], (.3, .7))
                a, b, c = (np.array(swatches.from_hex(h)) for h in TONES[name])
                cell[on] = np.where((light[on]<low)[:, None], a, np.where((light[on]>top)[:, None], c, b))
        if edge:
            inner = want.copy()
            for _ in range(5):
                inner &= np.pad(inner, ((0, 0), (1, 0)))[:, :-1]
            cell[want&~inner] = swatches.from_hex(EDGE)
    sheets25.save(path, out)
    return out


def distance(a, b):
    from paintdrop import match25, swatches
    return float(np.linalg.norm(match25.lab(np.array(swatches.from_hex(a)))-match25.lab(np.array(swatches.from_hex(b)))))
