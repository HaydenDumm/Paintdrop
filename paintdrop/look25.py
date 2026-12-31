"""The light of a reference sheet as a Blender material: the same shadow, main and light tone per material, brush strokes and broken edge
light that the game's shader draws. The light stands still in the picture, as on a turnaround, so front, side and back can be compared.
The artist's materials are never edited: every slot gets a copy while the look is on."""
import json

import bpy
import numpy as np

from . import match25, swatches, vision

KEY = 'paintdrop_sheet'                          # on a material: {tones, edge}
WAS = 'paintdrop_look_was'                       # on an object: its own materials by slot
VIEW = 'paintdrop_view_was'
END = ' | Sheet look'
LUMA = (.30, .55, .15)
LIGHT = np.array((-.46, .60, .66))/np.linalg.norm((-.46, .60, .66))


def linear(colour):
    return tuple(float(v) for v in vision.linear(np.asarray(swatches.from_hex(colour) if isinstance(colour, str) else colour, float)))


def stored(mat):
    try:
        return json.loads(mat[KEY]) if mat and KEY in mat else None
    except (TypeError, ValueError):
        return None


def tile():
    image = bpy.data.images.get('Paintdrop | Strokes')
    if not image:
        a = match25.hatch(1024)
        image = bpy.data.images.new('Paintdrop | Strokes', 1024, 1024)
        image.colorspace_settings.name = 'Non-Color'
        image.pixels.foreach_set(np.dstack([a, np.ones(a.shape[:2])]).astype(np.float32).ravel())
        image.update()
        image.pack()
    return image


class Nodes:
    """Short words for a long node tree."""
    def __init__(self, tree):
        self.tree, self.n = tree, 0

    def add(self, kind, **settings):
        node = self.tree.nodes.new(kind)
        node.location = (self.n%14*170-2600, -(self.n//14)*230-600)
        self.n += 1
        for k, v in settings.items():
            setattr(node, k, v)
        return node

    def put(self, socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        elif value is not None:
            if hasattr(socket.default_value, '__len__'):
                value = (value,)*3 if not hasattr(value, '__len__') else tuple(value)
                socket.default_value = value if len(socket.default_value)==len(value) else (*value, 1.)[:len(socket.default_value)]
            else:
                socket.default_value = value

    def math(self, op, a, b=None, clamp=False):
        n = self.add('ShaderNodeMath', operation=op, use_clamp=clamp)
        self.put(n.inputs[0], a)
        if b is not None:
            self.put(n.inputs[1], b)
        return n.outputs[0]

    def vector(self, op, a, b=None):
        n = self.add('ShaderNodeVectorMath', operation=op)
        self.put(n.inputs[0], a)
        if b is not None:
            self.put(n.inputs['Scale'] if op=='SCALE' else n.inputs[1], b)
        return n.outputs['Value'] if op in ('DOT_PRODUCT', 'DISTANCE', 'LENGTH') else n.outputs['Vector']

    def smooth(self, x, low, high, to=(0, 1)):
        n = self.add('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP')
        for i, v in enumerate((x, low, high, *to)):
            self.put(n.inputs[i], v)
        return n.outputs[0]

    def mix(self, factor, a, b):
        return self.vector('ADD', self.vector('SCALE', a, self.math('SUBTRACT', 1., factor)), self.vector('SCALE', b, factor))


def paint(mat, data, skin, hair, scale):
    """Lay the look over the colour that feeds the Principled shader of `mat` (a copy)."""
    tree = mat.node_tree
    shader = next((n for n in tree.nodes if n.type=='BSDF_PRINCIPLED'), None)
    out = next((n for n in tree.nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output), None) or tree.nodes.new('ShaderNodeOutputMaterial')
    N = Nodes(tree)
    base, bump = (.5, .5, .5), None
    if shader:
        base = match25.base_of(shader)
        if shader.inputs['Normal'].is_linked:
            bump = shader.inputs['Normal'].links[0].from_socket
    geometry = N.add('ShaderNodeNewGeometry')
    turn = N.add('ShaderNodeVectorTransform', vector_type='NORMAL', convert_from='WORLD', convert_to='CAMERA')
    N.put(turn.inputs[0], bump or geometry.outputs['Normal'])
    normal = turn.outputs[0]                      # x right, y up, z away from the eye
    smooth = N.add('ShaderNodeVectorTransform', vector_type='NORMAL', convert_from='WORLD', convert_to='CAMERA')
    N.put(smooth.inputs[0], geometry.outputs['Normal'])
    c = N.vector('ADD', base, (0., 0., 0.))

    # strokes: up to the right, from the front and from the side
    place = N.add('ShaderNodeSeparateXYZ'); N.put(place.inputs[0], geometry.outputs['Position'])
    faces = N.add('ShaderNodeSeparateXYZ'); N.put(faces.inputs[0], geometry.outputs['True Normal'])
    x, y, z = place.outputs
    strokes = []
    for along, sign in ((x, N.math('MULTIPLY', N.math('SIGN', faces.outputs[1]), -1.)), (y, N.math('SIGN', faces.outputs[0]))):
        q = N.math('MULTIPLY', along, sign)
        u = N.math('ADD', N.math('MULTIPLY', q, .64*3.1*scale), N.math('MULTIPLY', z, .77*3.1*scale))
        v = N.math('SUBTRACT', N.math('MULTIPLY', z, .64*3.1*scale), N.math('MULTIPLY', q, .77*3.1*scale))
        uv = N.add('ShaderNodeCombineXYZ'); N.put(uv.inputs[0], u); N.put(uv.inputs[1], v)
        t = N.add('ShaderNodeTexImage', image=tile()); N.put(t.inputs[0], uv.outputs[0])
        strokes.append(t.outputs['Color'])
    side = N.smooth(N.math('SUBTRACT', N.math('ABSOLUTE', faces.outputs[0]), N.math('ABSOLUTE', faces.outputs[1])), -.15, .15)
    parted = N.add('ShaderNodeSeparateXYZ'); N.put(parted.inputs[0], N.mix(side, *strokes))
    fine, warm, broken = parted.outputs

    key = (LIGHT[0], LIGHT[1], -LIGHT[2])
    ndl = N.vector('DOT_PRODUCT', normal, key)
    rough = .16 if skin else .14 if hair else .95
    t = N.math('ADD', N.math('MULTIPLY', N.math('SUBTRACT', ndl, .52), .95 if skin else 1.25),
               N.math('ADD', N.math('MULTIPLY', N.math('SUBTRACT', fine, .5), rough), .52), True)
    luma = N.math('MAXIMUM', N.vector('DOT_PRODUCT', c, LUMA), .0006)
    hue = N.vector('SCALE', c, N.math('DIVIDE', 1., luma))
    # what is none of the measured pigments keeps its own colour under a plain light
    result = N.vector('SCALE', c, N.math('ADD', N.math('MULTIPLY', t, .75), .42))
    for row in reversed(data.get('tones') or []):
        own = np.maximum(linear(row['own']), .0012)
        lum = float(own@np.array(LUMA))
        ramp = N.add('ShaderNodeValToRGB'); N.put(ramp.inputs[0], t)
        ramp.color_ramp.interpolation = 'LINEAR'
        ramp.color_ramp.elements.new(.5)
        for stop, at, k in zip(ramp.color_ramp.elements, (0., .5, 1.), ('shade', 'main', 'light')):
            stop.position, stop.color = at, (*linear(row[k]), 1.)
        detail = N.vector('MINIMUM', N.vector('MAXIMUM', N.vector('DIVIDE', c, tuple(own)), (.25,)*3), (3.2,)*3)
        off = N.math('ADD', N.math('MULTIPLY', N.vector('DISTANCE', hue, tuple(own/lum)), .45),
                     N.math('MULTIPLY', N.math('ABSOLUTE', N.math('LOGARITHM', N.math('DIVIDE', luma, lum), 2.71828)), .16))
        result = N.mix(N.smooth(off, .34, .62, (1, 0)), result, N.vector('MULTIPLY', ramp.outputs['Color'], detail))
    edge = data.get('edge')
    if edge:
        flat = N.add('ShaderNodeSeparateXYZ'); N.put(flat.inputs[0], smooth.outputs[0])
        facing = N.math('MULTIPLY', flat.outputs[2], -1.)
        at = N.math('ADD', N.math('SUBTRACT', 1., facing), N.math('ADD', N.math('MULTIPLY', N.math('SUBTRACT', broken, .5), .44), N.math('MULTIPLY', N.math('SUBTRACT', warm, .15), .26)))
        lean = N.add('ShaderNodeCombineXYZ'); N.put(lean.inputs[0], flat.outputs[0]); N.put(lean.inputs[1], flat.outputs[1])
        lit = N.smooth(N.vector('DOT_PRODUCT', N.vector('NORMALIZE', lean.outputs[0]), (-.93, .36, 0.)), .20, .75)
        near = N.math('MULTIPLY', N.math('MULTIPLY', N.smooth(ndl, .25, .95), warm), 0. if hair else .12 if skin else .45)
        result = N.mix(near, result, linear(edge['inner']))
        tone = N.mix(N.smooth(at, .46, .74), linear(edge['inner']), linear(edge['outer']))
        result = N.mix(N.math('MULTIPLY', N.math('MULTIPLY', N.smooth(at, .40, .62), lit), .55 if skin else .95), result, tone)
    glow = N.add('ShaderNodeEmission'); N.put(glow.inputs[0], result)
    tree.links.new(glow.outputs[0], out.inputs['Surface'])


def is_on(objects):
    return any(WAS in o for o in objects)


def switch(objects, on):
    """Show the look on these parts, or give them their own materials back. Answer: how many materials."""
    scene = bpy.context.scene
    done = set()
    if not on:
        for o in objects:
            if WAS not in o:
                continue
            for i, (name, held) in enumerate(json.loads(o[WAS])):
                own = bpy.data.materials.get(name) if name else None
                if i<len(o.material_slots) and (own or not name):
                    copy = o.material_slots[i].material
                    o.material_slots[i].material = own
                    done.add(name)
                    if own and not held:
                        own.use_fake_user = False
                    if copy and copy.name.endswith(END) and not copy.users:
                        bpy.data.materials.remove(copy)
            del o[WAS]
        if VIEW in scene and not any(WAS in o for o in bpy.data.objects):
            scene.view_settings.view_transform = scene[VIEW]
            del scene[VIEW]
        return len(done)
    switch([o for o in objects if WAS in o], False)
    copies, held = {}, {}
    scale = scene.unit_settings.scale_length or 1.
    for o in objects:
        if o.library or not any(stored(s.material) for s in o.material_slots):
            continue
        names = []
        for s in o.material_slots:
            mat = s.material
            if mat and mat not in held:
                held[mat] = mat.use_fake_user
            names.append([mat.name if mat else '', bool(mat and held[mat])])
            data = stored(mat)
            if not data:
                continue
            if mat not in copies:
                word = (mat.name+' '+o.name).lower()
                copy = mat.copy()
                copy.name = mat.name[:63-len(END)]+END
                mat.use_fake_user = True          # nothing else holds it while the copy is shown
                paint(copy, data, any(k in word for k in ('skin', 'face', 'hand', 'body', 'head')) and 'handle' not in word, 'hair' in word, scale)
                copies[mat] = copy
            s.material = copies[mat]
        o[WAS] = json.dumps(names)
    if copies and scene.view_settings.view_transform!='Standard':
        scene[VIEW] = scene.view_settings.view_transform
        scene.view_settings.view_transform = 'Standard'     # other curves would shift the measured colours
    return len(copies)
