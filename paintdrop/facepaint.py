"""Non-destructive face painting with native Blender texture brushes."""
import bpy
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import EnumProperty

from . import core26

TAG = "pd_face_kit"
UV = "Face Paint"
PALETTE = "Paintdrop | Portrait"
# Number in the node names: title. 0 to 2 are the three layers of heads set up before 0.2.6.
LAYERS = {0: "Complexion", 3: "Blush", 4: "Freckles", 5: "Eye shadow", 1: "Lips", 2: "Liner", 6: "Brows", 7: "Persona markings"}
OLDER = "Skin and blush (older)"
# From the skin up. 8 is Complexion on a head that still has painted "Skin and blush" on 0.
STACK = (0, 8, 3, 4, 5, 1, 2, 6, 7)
# Linear RGB, always before lighting. Each row runs from shade to light.
SWATCHES = (
    (.345, .119, .104), (.755, .385, .291), (.990, .645, .462),
    (.499, .071, .083), (.915, .157, .129), (1., .421, .285),
    (.112, .011, .026), (.556, .092, .059), (.914, .193, .128),
    (.012, .004, .014), (.052, .016, .038), (.206, .061, .071),
    (.057, .030, .087), (.216, .098, .105), (1., .752, .579),
)
# Name, tip, layer, radius in screen pixels, opacity, palette index, advice.
TOOLS = {
    "skin": ("Skin", "Paint Soft", 0, 24, .29, 1, "Blend skin transitions"),
    "blush": ("Blush", "Paint Soft", 3, 65, .075, 4, "Build cheek color with light passes"),
    "freckle": ("Freckles", "Paint Hard", 4, 2, .43, 13, "Dab a few irregular marks"),
    "shadow": ("Eye shadow", "Paint Soft", 5, 18, .14, 10, "Build up soft color on the lid"),
    "ink": ("Liner", "Paint Hard", 2, 5, .93, 9, "Draw a tapered wing or lid stroke. Pen pressure sets width and strength"),
    "soft": ("Soft liner", "Paint Soft", 2, 7, .29, 10, "Soften the lower lash line"),
    "brow": ("Brow", "Paint Hard", 6, 5, .62, 12, "Paint short tapered strokes in the direction of the brow"),
    "lip": ("Lip color", "Paint Soft", 1, 15, .40, 8, "Build up the lower lip and cupid's bow"),
    "line": ("Lip edge", "Paint Hard", 1, 4, .46, 6, "Trace the lip seam and smile corners"),
    "mark": ("Marking", "Paint Hard", 7, 6, .85, 0, "Scars, tattoos and other marks of this persona only"),
    "light": ("Glint", "Paint Hard", None, 3, .69, 14, "Add tiny highlights on the current layer"),
    "cover": ("Cover", "Paint Soft", None, 10, .91, 1, "Cover original paint on this layer. Press S to sample nearby skin"),
    "blur": ("Soften", "Blur", None, 14, .5, None, "Soften the edges of paint on this layer"),
    "erase": ("Erase", "Erase Hard", None, 11, 1., None, "Remove your paint on this layer and reveal the original"),
    "fade": ("Fade", "Erase Soft", None, 32, .21, None, "Gradually lift pigment off the current layer"),
}
# Pen pressure on size, on strength, stabiliser radius in pixels.
TAPER = {"ink": (True, True, 14), "line": (True, True, 10), "soft": (False, True, 10), "brow": (True, True, 6), "freckle": (True, False, 0),
         "skin": (False, True, 0), "blush": (False, True, 0), "shadow": (False, True, 0), "lip": (False, True, 0)}
_temporary = {}


def _slot(obj):
    if obj and obj.type == 'MESH':
        for slot in obj.material_slots:
            if slot.material and slot.material.get(TAG):
                return slot.material


def _target(ctx):
    obj = ctx.active_object
    if _slot(obj):
        return obj
    return ctx.view_layer.objects.get(ctx.scene.get("pd_face_target", ""))


def _nodes(mat, i):
    nodes = mat.node_tree.nodes
    return nodes.get("PD Paint " + str(i)), nodes.get("PD Amount " + str(i))


def numbers(mat):
    """Layers this material has, from the skin up."""
    return [i for i in STACK if None not in _nodes(mat, i)]


def stack(mat):
    return [i for i in numbers(mat) if _nodes(mat, i)[0].image]


def older(mat):
    return bool(mat.get("pd_face_older", mat.get("pd_face_layers") is None and _nodes(mat, 0)[0] is not None))


def resolve(mat, i):
    return 8 if i == 0 and older(mat) else i


def title(mat, i):
    return OLDER if i == 0 and older(mat) else LAYERS[0 if i == 8 else i]


def find(mat, name):
    """Number of a layer by its title."""
    have = {title(mat, i).lower(): i for i in stack(mat)}
    key = str(name).lower()
    if key not in have:
        raise ValueError("There is no paint on a layer named %s. Painted layers: %s" % (name, ', '.join(title(mat, i) for i in stack(mat)) or 'none'))
    return have[key]


def migrate(mat):
    """Heads from before 0.2.6 keep their three layers, pictures, order and opacity. Only the names change."""
    if mat.get("pd_face_layers") is not None:
        return
    first = _nodes(mat, 0)[0]
    painted = False
    if first and first.image:
        image = first.image
        a = np.empty(image.size[0] * image.size[1] * 4, np.float32)
        image.pixels.foreach_get(a)
        painted = bool(a[3::4].any())
    mat["pd_face_older"] = painted
    mat["pd_face_layers"] = 2
    for i in numbers(mat):
        _nodes(mat, i)[0].label = title(mat, i)


def feeds(mat):
    """Sockets outside the paint layers that receive paint, apart from the base colour. Must stay empty: light and shimmer are not paint."""
    dest = _pigment(mat)
    return [l.to_node.name + ' / ' + l.to_socket.name for l in mat.node_tree.links
            if l.from_node.name.startswith("PD ") and not l.to_node.name.startswith("PD ") and l.to_node.type != 'REROUTE' and l.to_socket != dest]


def layer(mat, i):
    """The nodes and picture of one layer. They are made when the layer is first used, so an unused one costs nothing."""
    paint, amount = _nodes(mat, i)
    if paint and amount:
        if not paint.image:
            raise ValueError("Missing face layer. Check the material nodes")
        return paint, amount
    tree = mat.node_tree
    nodes, link = tree.nodes, tree.links.new
    mapping = nodes.get("PD Face UV")
    if not mapping:
        raise ValueError("Missing paint UV node. Check the material nodes")
    label = title(mat, i)
    have = numbers(mat)
    below = [k for k in have if STACK.index(k) < STACK.index(i)]
    above = [k for k in have if STACK.index(k) > STACK.index(i)]
    left = 220 + max(0, len(have)) * 650

    def node(kind, name, x, y, text):
        n = nodes.new('ShaderNode' + kind)
        n.name, n.label, n.parent, n.location = name, text, mapping.parent, (x, y)
        return n

    size = _nodes(mat, have[0])[0].image.size[0] if have and _nodes(mat, have[0])[0].image else 2048
    img = bpy.data.images.new(f"Face Paint | {label} | {mat.name}"[:62], width=size, height=size, alpha=True, float_buffer=False)
    img.generated_color = (0., 0., 0., 0.)
    img.alpha_mode = 'STRAIGHT'
    img.colorspace_settings.name = 'sRGB'
    img.file_format = 'PNG'
    img[TAG] = True
    # Force lazy generated buffers to exist before packing transparent PNGs.
    img.pixels[:4] = (0., 0., 0., 0.)
    img.pack()
    paint = node("TexImage", "PD Paint " + str(i), left, 0, label)
    paint.image = img
    paint.extension = 'CLIP'
    paint.width = 230
    amount = node("Mix", "PD Amount " + str(i), left + 252, 0, label + " opacity")
    amount.data_type = 'FLOAT'
    amount.inputs[0].default_value = 1.
    amount.inputs[2].default_value = 0.
    amount.clamp_factor = True
    mix = node("MixRGB", "PD Layer " + str(i), left + 430, 120, label)
    if below:
        under = nodes["PD Layer " + str(below[-1])].outputs[0]
        targets = [l.to_socket for l in under.links]
    else:
        targets = [nodes["PD Layer " + str(above[0])].inputs[1] if above else _pigment(mat)]
        under = targets[0].links[0].from_socket if targets[0].links else None
    if under is None:
        mix.inputs[1].default_value = targets[0].default_value
    else:
        link(under, mix.inputs[1])
    link(mapping.outputs['UV'], paint.inputs['Vector'])
    link(paint.outputs['Alpha'], amount.inputs[3])
    link(amount.outputs[0], mix.inputs[0])
    link(paint.outputs['Color'], mix.inputs[2])
    for socket in targets:
        link(mix.outputs[0], socket)
    return paint, amount


def _palette():
    palette = bpy.data.palettes.get(PALETTE)
    if palette is None:
        palette = bpy.data.palettes.new(PALETTE)
        palette.use_fake_user = True
        for rgb in SWATCHES:
            palette.colors.new().color = rgb
    return palette


def _pigment(mat):
    tree = mat.node_tree
    if not tree:
        raise ValueError("Choose a node material first")
    # Painterly shader group. Leave glints and outlines downstream.
    for node in tree.nodes:
        if node.type == 'GROUP' and 'Pigment' in node.inputs and 'Paint' in node.outputs:
            return node.inputs['Pigment']
    output = tree.get_output_node('ALL')
    if output and output.inputs['Surface'].is_linked:
        shader = output.inputs['Surface'].links[0].from_node
        if shader.type == 'BSDF_PRINCIPLED':
            return shader.inputs['Base Color']
    raise ValueError("Choose a Principled BSDF or a group with a Pigment input and Paint output")


def build(context, obj, uv_name):
    if obj is None or obj.type != 'MESH' or obj.mode != 'OBJECT':
        raise ValueError("Select the face mesh in Object Mode")
    mat = obj.active_material
    if not mat or mat.library or obj.library or obj.data.library:
        raise ValueError("Choose a local material on the face")
    if obj.data.uv_layers.get(uv_name) is None:
        raise ValueError("The head needs a UV map before painting")
    if _slot(obj):
        raise ValueError("This head already has a face kit")
    if obj.data.users > 1 or mat.users - int(mat.use_fake_user) > 1:
        raise ValueError("Use a single-user mesh and material so personas stay separate")
    dest = _pigment(mat)
    tree = mat.node_tree
    if any(_nodes(mat, i)[0] or _nodes(mat, i)[1] for i in STACK):
        raise ValueError("This material already contains paint nodes")
    _palette()
    frame = tree.nodes.new('NodeFrame')
    frame.label = 'Paintdrop    /    Face Paint'
    frame.location = (dest.node.location.x - 1880, dest.node.location.y - 1300)
    frame.use_custom_color = True
    frame.color = (.22, .125, .155)

    mapping = tree.nodes.new('ShaderNodeUVMap')
    mapping.name, mapping.label, mapping.parent = "PD Face UV", "Paint UV", frame
    mapping.uv_map = uv_name
    mat[TAG] = uv_name
    mat["pd_face_layers"] = 2
    context.scene['pd_face_target'] = obj.name
    return mat


@persistent
def pack_paint(*args):
    # Pack only dirty paint layers. Other images may have external workflows.
    for image in bpy.data.images:
        if image.get(TAG) and image.is_dirty and not image.library:
            image.pack()


def _brush(t, kind):
    result = bpy.ops.brush.asset_activate(
        asset_library_type='ESSENTIALS',
        relative_asset_identifier='brushes/essentials_brushes-mesh_texture.blend/Brush/' + kind)
    if 'FINISHED' not in result or not t.brush:
        raise ValueError("Could not activate Blender brush " + kind)
    return t.brush


def _setting(t, key):
    return t.unified_paint_settings if getattr(t.brush, "use_unified_" + key) else t.brush


def active_layer(t, mat):
    return next((i for i in stack(mat) if _nodes(mat, i)[0].image == t.canvas), None)


def _mirror():
    from . import paint26
    return paint26


def note_mirror(by_blender):
    if _temporary:
        _temporary['native'] = by_blender


def _view(ctx):
    area = ctx.area
    if not area or area.type != 'VIEW_3D':
        raise ValueError("Use the 3D Viewport")
    region = next(r for r in area.regions if r.type == 'WINDOW')
    return ctx.temp_override(area=area, region=region)


def begin(ctx, obj, mat):
    if ctx.mode not in {'OBJECT','PAINT_TEXTURE'} or (ctx.mode == 'PAINT_TEXTURE' and ctx.active_object != obj):
        raise ValueError("Finish the current edit and switch to Object Mode first")
    if not obj.visible_get() or obj.hide_select:
        raise ValueError("Show the head and enable selection first")
    if not obj.data.uv_layers.get(mat[TAG]):
        raise ValueError("The face paint UV map is missing")
    t = ctx.tool_settings.image_paint
    if ctx.mode == 'OBJECT':
        for ob in ctx.selected_objects:
            ob.select_set(False)
        obj.select_set(True)
        ctx.view_layer.objects.active = obj
    if _temporary.get('id') != obj.session_uid:
        _temporary.clear()
        previous = obj.get("pd_face_restore", {})
        _temporary.update(id=obj.session_uid, uv=previous.get('uv', obj.data.uv_layers.active.name),
            slot=previous.get('slot', obj.active_material_index), shading=ctx.space_data.shading.type,
            mirror={k:previous.get(k,getattr(obj.data,k)) for k in ('use_mirror_x','use_mirror_y','use_mirror_z')},
            brushes={}, props={k:getattr(t,k) for k in ('mode','canvas','palette','use_occlude',
                'use_backface_culling','use_symmetry_x','use_symmetry_y','use_symmetry_z','use_stencil_layer','use_cavity')})
        t.use_symmetry_x = t.use_symmetry_y = t.use_symmetry_z = False
        obj.data.use_mirror_x = obj.data.use_mirror_y = obj.data.use_mirror_z = False
        _temporary['native'] = False
        obj["pd_face_restore"] = dict(uv=_temporary['uv'], slot=_temporary['slot'], **_temporary['mirror'])
    if ctx.mode == 'PAINT_TEXTURE' and obj.data.use_mirror_x != _temporary['native']:
        # Switched with Blender's own button in the header: that is the artist's choice too.
        core26.settings(obj, {'mirror': bool(obj.data.use_mirror_x)})
    obj.active_material_index = next(i for i, slot in enumerate(obj.material_slots) if slot.material == mat)
    obj.data.uv_layers.active = obj.data.uv_layers[mat[TAG]]
    t.mode = 'IMAGE'
    t.palette = _palette()
    t.use_occlude = t.use_backface_culling = True
    t.use_stencil_layer = t.use_cavity = False
    if ctx.mode == 'OBJECT':
        if 'FINISHED' not in bpy.ops.object.mode_set(mode='TEXTURE_PAINT'):
            raise ValueError("Blender could not start Texture Paint")
    ctx.space_data.shading.type = 'MATERIAL'


def use(ctx, kind):
    obj = _target(ctx)
    mat = _slot(obj)
    if not mat:
        raise ValueError("Set up a face material first")
    _, tip, number, size, strength, color, _ = TOOLS[kind]
    if feeds(mat):
        raise ValueError("Paint must only reach the base color, but it also reaches " + feeds(mat)[0])
    _mirror().flush()
    with _view(ctx):
        migrate(mat)
        t = ctx.tool_settings.image_paint
        if number is None:
            number = active_layer(t, mat)
        paint, amount = layer(mat, resolve(mat, 0) if number is None else resolve(mat, number) if TOOLS[kind][2] is not None else number)
        begin(ctx, obj, mat)
        t.canvas = paint.image
        mat.node_tree.nodes.active = paint
        if amount.inputs[0].default_value == 0.:
            amount.inputs[0].default_value = 1.
        q = _brush(t, tip)
        if q.name not in _temporary['brushes']:
            _temporary['brushes'][q.name] = {k:getattr(q,k) for k in ('strength','size','use_pressure_size',
                'use_pressure_strength','spacing','use_smooth_stroke','smooth_stroke_radius','use_alpha','blend')}
            _temporary['brushes'][q.name]['color'] = tuple(q.color)
        if 'unified' not in _temporary:
            ups = t.unified_paint_settings
            _temporary['unified'] = dict(size=ups.size, strength=ups.strength, color=tuple(ups.color))
        thin, light, steady = TAPER.get(kind, (False, False, 0))
        q.use_pressure_size, q.use_pressure_strength = thin, light
        q.use_alpha = True
        q.blend = 'ERASE_ALPHA' if tip.startswith("Erase") else 'MIX'
        q.use_smooth_stroke = steady > 0
        q.smooth_stroke_radius = max(steady, 10)
        q.spacing = 6 if tip == 'Paint Hard' else 10
        _setting(t, 'size').size = size
        _setting(t, 'strength').strength = strength
        if color is not None:
            _setting(t, 'color').color = SWATCHES[color]
        note_mirror(_mirror().watch(obj, mat))
        ctx.window_manager.pd_face_brush = kind
        ctx.area.tag_redraw()


def _assign(owner, state):
    for key, value in state.items():
        setattr(owner, key, value)


def done(ctx):
    _mirror().flush()
    pack_paint()
    obj = _target(ctx)
    with _view(ctx):
        if ctx.mode == 'PAINT_TEXTURE' and obj == ctx.active_object:
            bpy.ops.object.mode_set(mode='OBJECT')
        if obj and _temporary.get('id') == obj.session_uid:
            t = ctx.tool_settings.image_paint
            for name, state in _temporary['brushes'].items():
                brush = bpy.data.brushes.get(name)
                if brush:
                    _assign(brush, state)
            _assign(t.unified_paint_settings, _temporary.get('unified', {}))
            _assign(t, _temporary['props'])

            ctx.space_data.shading.type = _temporary['shading']
        _restore_mesh(obj)
        _temporary.clear()
        ctx.window_manager.pd_face_brush = ''


def _restore_mesh(obj):
    if not obj or "pd_face_restore" not in obj:
        return
    if _temporary and obj.data.use_mirror_x != _temporary.get('native', False):
        core26.settings(obj, {'mirror': bool(obj.data.use_mirror_x)})
    state = obj["pd_face_restore"]
    for key in ('use_mirror_x','use_mirror_y','use_mirror_z'):
        setattr(obj.data, key, bool(state[key]))
    uv = obj.data.uv_layers.get(state['uv'])
    if uv:
        obj.data.uv_layers.active = uv
    obj.active_material_index = state['slot']
    del obj["pd_face_restore"]

ACTIONS = [(k, v[0], v[-1]) for k,v in TOOLS.items()] + [
    ('setup', "Set up face paint", "Prepare eight transparent paint layers on this material. Each picture is made when you first use its layer"),
    ('done', "Finish painting", "Pack paint into the project and leave Texture Paint. Use Ctrl S to save the file")]


class PAINTDROP_OT_face_paint(bpy.types.Operator):
    bl_idname = "paintdrop.face_paint"
    bl_label = "Face Paint"
    action: EnumProperty(items=ACTIONS)

    @classmethod
    def description(cls, context, props):
        return next((desc for k, title, desc in ACTIONS if k == props.action), cls.bl_label)

    def execute(self, context):
        try:
            if self.action == 'setup':
                ob = context.active_object
                if not ob or ob.type != 'MESH' or not ob.data.uv_layers.active:
                    raise ValueError("Choose a face mesh with a UV map")
                build(context, ob, ob.data.uv_layers.active.name)
            elif self.action == 'done':
                done(context)
                self.report({'INFO'}, "Paint packed. Ctrl S saves the project")
            else:
                use(context, self.action)
        except (ValueError, TypeError, RuntimeError, ReferenceError, KeyError) as err:
            self.report({'ERROR'}, str(err)[:180])
            return {'CANCELLED'}
        return {'FINISHED'}


class PAINTDROP_PT_face_paint(bpy.types.Panel):
    bl_label = "Face Paint"
    bl_category = "Paintdrop"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_order = -5

    def draw(self, ctx):
        layout = self.layout
        obj = _target(ctx)
        mat = _slot(obj)
        t = ctx.tool_settings.image_paint
        active = ctx.mode == 'PAINT_TEXTURE' and obj == ctx.active_object
        current = ctx.window_manager.pd_face_brush if active else ''
        def button(row, k, title, on=False):
            row.operator("paintdrop.face_paint", text=title, depress=on).action = k
        if not mat:
            row = layout.row()
            row.enabled = ctx.mode == 'OBJECT' and ctx.active_object is not None and ctx.active_object.type == 'MESH'
            button(row, 'setup', 'Set up on selected material')
            return
        if not mat.node_tree.nodes.get("PD Face UV") or len(stack(mat)) < len(numbers(mat)):
            layout.label(text="Check face paint nodes", icon='ERROR')
            return
        if ctx.mode != 'OBJECT' and not active:
            layout.label(text="Switch to Object Mode to paint")
            return
        layout.label(text=obj.name, icon='MESH_DATA')
        _mirror().draw_mirror(layout, obj)
        if not active:
            layout.label(text="Pick a brush to start")
        for pair in [('skin','blush'),('freckle','shadow'),('ink','soft'),('brow','mark'),('lip','line'),('light','cover'),('blur',),('erase','fade')]:
            row = layout.row(align=True)
            for k in pair:
                button(row, k, TOOLS[k][0], k == current)
        number = active_layer(t, mat) if active and t.mode == 'IMAGE' else None
        if not active and obj.get("pd_face_restore"):
            button(layout, 'done', 'Restore sculpt settings')
        if active and number is None:
            layout.label(text="Pick a brush to resume", icon='ERROR')
        if active and t.brush and number is not None:
            box = layout.box()
            box.label(text="Painting on " + title(mat, number))
            if t.brush.blend not in {'ERASE_ALPHA', 'ADD_ALPHA'}:
                box.prop(_setting(t,'color'), "color", text="")
                if t.palette:
                    box.template_palette(t, "palette")
            box.prop(_setting(t,'size'), "size", text="Radius", slider=True)
            box.prop(_setting(t,'strength'), "strength", text="Strength", slider=True)
            row = box.row(align=True)
            row.prop(t.brush, "use_pressure_size", text="Pen width", toggle=True)
            row.prop(t.brush, "use_pressure_strength", text="Pen strength", toggle=True)
            box.prop(t.brush, "use_smooth_stroke", text="Stabilize", toggle=True)
            _mirror().draw_copy(box, ctx.window_manager)
        if active:
            layout.label(text="Layer opacity")
            for i in reversed(stack(mat)):
                layout.prop(_nodes(mat, i)[1].inputs[0], "default_value", text=title(mat, i), slider=True)
            button(layout, 'done', 'Finish painting')
            layout.label(text="F size   /   Shift F strength   /   S sample")
        if ctx.mode == 'OBJECT' and ctx.active_object and ctx.active_object.type == 'MESH' and ctx.active_object != obj and not _slot(ctx.active_object) and "head" in ctx.active_object.name.lower():
            button(layout,'setup','Set up on selected head')


@persistent
def _forget(*args):
    _temporary.clear()


def register():
    bpy.types.WindowManager.pd_face_brush = bpy.props.StringProperty(options={'SKIP_SAVE'})
    bpy.utils.register_class(PAINTDROP_OT_face_paint)
    bpy.utils.register_class(PAINTDROP_PT_face_paint)
    bpy.app.handlers.save_pre.append(pack_paint)
    bpy.app.handlers.load_pre.append(_forget)
    _mirror().register()


def unregister():
    _mirror().unregister()
    for handlers, func in ((bpy.app.handlers.save_pre, pack_paint),(bpy.app.handlers.load_pre, _forget)):
        if func in handlers:
            handlers.remove(func)
    _temporary.clear()
    bpy.utils.unregister_class(PAINTDROP_PT_face_paint)
    bpy.utils.unregister_class(PAINTDROP_OT_face_paint)
    del bpy.types.WindowManager.pd_face_brush
