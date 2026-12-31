"""A generated stylised head with eyes, ears, rig, expressions and two UV islands. No artist files."""
import bpy
import numpy as np

SIZE = np.array([.075, .092, .11])
CENTRE = np.array([0, 0, 1.6])
EYE, OPENING = (.40, .06), (.20, .085)      # azimuth and height of an eye, half size of its opening, in radians
MOUTH = -.56


def bump(x, y, a, b):
    return np.exp(-(x/a)**2-(y/b)**2)


def skin(az, up):
    """Point of the skin. Azimuth 0 looks along -Y, positive is +X."""
    r = 1+.27*bump(az, up+.12, .11, .20)+.10*bump(az, up+.98, .30, .16)-.05*bump(az, up+.36, .5, .09)
    r = r+.035*bump(az, up-MOUTH, .24, .055)-.03*bump(az, up-MOUTH, .22, .016)
    for s in (-1, 1):
        r = r-.05*bump(az-s*EYE[0], up-EYE[1], .30, .20)
        r = r+.30*np.exp(-np.maximum(np.abs(az-s*1.62)/.13, 0)**4-(np.abs(up+.10)/.30)**4)
    p = np.stack([np.sin(az)*np.cos(up), -np.cos(az)*np.cos(up), np.sin(up)], -1)*r[..., None]
    return p*SIZE+CENTRE


def ball(name, centre, radius, forward=(0, -1, 0), iris=.42, collection=None):
    rows, cols = 16, 24
    f = np.array(forward, float); f /= np.linalg.norm(f)
    x = np.cross(f, [0, 0, 1]); x /= np.linalg.norm(x)
    y = np.cross(x, f)
    v, q, slots = [centre+f*radius], [], []
    for i in range(1, rows):
        t = np.pi*i/rows
        for j in range(cols):
            a = 2*np.pi*j/cols
            v.append(centre+radius*(f*np.cos(t)+np.sin(t)*(x*np.cos(a)+y*np.sin(a))))
    v.append(centre-f*radius)
    ring = lambda i, j: 1+(i-1)*cols+j%cols
    for j in range(cols):
        q.append((0, ring(1, j), ring(1, j+1))); slots.append(1)
    for i in range(1, rows-1):
        for j in range(cols):
            q.append((ring(i, j), ring(i+1, j), ring(i+1, j+1), ring(i, j+1))); slots.append(int(np.pi*(i+.5)/rows<iris))
    for j in range(cols):
        q.append((len(v)-1, ring(rows-1, j+1), ring(rows-1, j))); slots.append(0)
    o = solid(name, np.array(v), q, collection)
    for n in ('Eye white', 'Iris'):
        o.data.materials.append(bpy.data.materials.get(n) or bpy.data.materials.new(n))
    o.data.polygons.foreach_set('material_index', slots)
    return o


def solid(name, v, faces, collection=None):
    m = bpy.data.meshes.new(name)
    m.from_pydata(np.asarray(v).tolist(), [], faces); m.update()
    m.polygons.foreach_set('use_smooth', [True]*len(m.polygons))
    o = bpy.data.objects.new(name, m)
    (collection or bpy.context.scene.collection).objects.link(o)
    return o


def rigged(name, at, drop):
    data = bpy.data.armatures.new(name+' rig')
    rig = bpy.data.objects.new(name+' rig', data)
    bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode='EDIT')
    for bone, low, high in (('neck', 1.40, 1.50), ('head', 1.50, 1.72)):
        b = data.edit_bones.new(bone)
        b.head, b.tail = (0, 0, low), (0, 0, high)
        if bone=='head':
            b.parent = data.edit_bones['neck']
    bpy.ops.object.mode_set(mode='OBJECT')
    rig.location = at
    if drop:
        rig.pose.bones['head'].location = (0, -drop, 0)     # the bone's own Y points up
    return rig


def follow(o, rig, neck=None):
    o.parent = rig
    head = o.vertex_groups.new(name='head')
    n = len(o.data.vertices)
    low = neck if neck is not None else np.zeros(n)
    for i, w in enumerate(low):
        if w<1:
            head.add([i], float(1-w), 'REPLACE')
    if neck is not None:
        g = o.vertex_groups.new(name='neck')
        for i in np.flatnonzero(low>0):
            g.add([int(i)], float(low[i]), 'REPLACE')
    o.modifiers.new('Armature', 'ARMATURE').object = rig


def head(name, rig_at=(0, 0, 0), drop=0., dense=1.0, seed=0):
    """Objects 'Head | name', 'Eye.L/.R | name', 'Earrings | name' and 'name rig'. `drop` lowers the posed head by metres. `seed` adds small noise."""
    cols, rows = int(round(60*dense))*2, int(round(74*dense))
    az = np.linspace(-np.pi, np.pi, cols+1)[:-1]
    # more rows and columns towards the face
    az = az-.45*np.sin(az)
    up = np.linspace(-1.25, np.pi/2-.03, rows)
    A, U = np.meshgrid(az, up)
    A0, U0 = A.copy(), U.copy()
    hole = np.zeros_like(A, bool)
    for s in (-1, 1):
        x, y = (A-s*EYE[0])/OPENING[0], (U-EYE[1])/OPENING[1]
        r = np.hypot(x, y)
        hole |= r<.80
        rim = (r>=.80)&(r<1.35)
        push = 1+np.clip(1.35-r, 0, .35)/.35*(1/np.maximum(r, 1e-6)-1)*(r<1.0)
        A[rim], U[rim] = (s*EYE[0]+x*push*OPENING[0])[rim], (EYE[1]+y*push*OPENING[1])[rim]
    v = skin(A, U).reshape(-1, 3)
    if seed:
        v += np.random.default_rng(seed).normal(0, 4e-5, v.shape)
    bare = hole.reshape(-1)
    index = lambda i, j: i*cols+j%cols
    faces, uv = [], []
    half = cols//2
    for i in range(rows-1):
        for j in range(cols):
            q = (index(i, j), index(i, j+1), index(i+1, j+1), index(i+1, j))
            if bare[list(q)].any():
                continue
            faces.append(q)
            left = j<half
            a, b = (j, j+1) if left else (j-half, j+1-half)
            x0, x1 = a/half*.46+(.02 if left else .52), b/half*.46+(.02 if left else .52)
            y0, y1 = i/(rows-1)*.94+.03, (i+1)/(rows-1)*.94+.03
            uv += [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    top = len(v)
    v = np.vstack([v, [[0, 0, v[:, 2].max()+.0004]]])
    for j in range(cols):
        faces.append((index(rows-1, j), index(rows-1, j+1), top))
        x = (j/half*.46+.02) if j<half else ((j-half)/half*.46+.52)
        uv += [(x, .97), (x+.46/half, .97), (x+.23/half, .995)]
    used = np.zeros(len(v), bool)
    used[np.unique(np.concatenate([np.array(f) for f in faces]))] = True
    to = np.cumsum(used)-1
    v = v[used]
    faces = [tuple(int(to[k]) for k in f) for f in faces]
    A, U = np.append(A.ravel(), 0)[used], np.append(U.ravel(), 1.55)[used]
    o = solid('Head | '+name, v, faces)
    for layer in ('Skin', 'Face Paint'):
        o.data.uv_layers.new(name=layer).data.foreach_set('uv', np.array(uv, np.float32).ravel())
    o.data.materials.append(bpy.data.materials.get('Skin') or bpy.data.materials.new('Skin'))
    o.shape_key_add(name='Basis')

    def expression(key, a, u):
        o.shape_key_add(name=key).data.foreach_set('co', (v+skin(a, u)-skin(A, U)).astype('f').ravel())
    # The lids meet on a line a little below the middle.
    a, u = A.copy(), U.copy()
    for s in (-1, 1):
        x, y = (A-s*EYE[0])/OPENING[0], (U-EYE[1])/OPENING[1]
        line = -.35*np.clip(1-x*x, 0, 1)
        near = np.clip((2.4-np.hypot(x, y))/1.4, 0, 1)
        edge = np.sign(y)*np.sqrt(np.clip(1-x*x, 0, 1))
        u += (np.abs(x)<1.05)*near*(line-edge)*OPENING[1]
    expression('blink', a, u)
    expression('smile', A*(1+.12*bump(np.abs(A)-.24, U-MOUTH, .12, .10)), U+.07*bump(np.abs(A)-.24, U-MOUTH, .14, .12))
    jaw = np.clip((MOUTH-U)/.05, 0, 1)*np.clip((1.5-np.abs(A))/.5, 0, 1)
    expression('open', A, U-.14*jaw)
    rig = rigged(name, rig_at, drop)
    follow(o, rig, np.clip((-1.12-U)/.13, 0, 1))
    eyes = []
    for side, s in (('L', -1), ('R', 1)):
        at = skin(np.array(s*EYE[0]), np.array(EYE[1]))
        out = np.array([np.sin(s*EYE[0])*.35, -1, 0])
        e = ball('Eye.%s | %s'%(side, name), at-out/np.linalg.norm(out)*.0158, .0160, (0, -1, 0))
        follow(e, rig)
        eyes.append(e)
    v2, f2 = [], []
    for s in (-1, 1):
        lobe = skin(np.array(s*1.62), np.array(-.42))
        n = len(v2)
        for i in range(6):
            for j in range(8):
                t, b = np.pi*(i+.5)/6, 2*np.pi*j/8
                v2.append(lobe+[.0035*np.sin(t)*np.cos(b), .0035*np.sin(t)*np.sin(b), .0035*np.cos(t)-.0045])
        f2 += [(n+i*8+j, n+(i+1)*8+j, n+(i+1)*8+(j+1)%8, n+i*8+(j+1)%8) for i in range(5) for j in range(8)]
        f2 += [tuple(n+j for j in range(8)), tuple(n+40+j for j in reversed(range(8)))]
    ring = solid('Earrings | '+name, v2, f2)
    follow(ring, rig)
    bpy.context.view_layer.update()
    return dict(head=o, eyes=eyes, rig=rig, earrings=ring)
