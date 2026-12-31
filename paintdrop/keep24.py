"""Whatever a tool hides, poses or shades comes back, also after an error."""
import contextlib
import fnmatch

import bpy


@contextlib.contextmanager
def kept(only_on_error=False):
    """Visibility, selection and poses as they were. With only_on_error a call that worked keeps its own changes."""
    layer = bpy.context.view_layer
    seen = {o.name: (o.hide_get(), o.select_get()) for o in layer.objects}
    active = layer.objects.active.name if layer.objects.active else None
    poses = {o.name: {b.name: b.matrix_basis.copy() for b in o.pose.bones} for o in layer.objects if o.type=='ARMATURE' and o.pose}
    failed = True
    try:
        yield
        failed = False
    finally:
        if failed or not only_on_error:
            layer = bpy.context.view_layer
            for name, bones in poses.items():
                rig = layer.objects.get(name)
                for bone, matrix in bones.items() if rig else ():
                    b = rig.pose.bones.get(bone)
                    if b and b.matrix_basis!=matrix:
                        b.matrix_basis = matrix
            for name, (hidden, selected) in seen.items():
                o = layer.objects.get(name)
                if not o:
                    continue
                if o.hide_get()!=hidden:
                    o.hide_set(hidden)
                if o.select_get()!=selected and not hidden:
                    o.select_set(selected)
            if active and layer.objects.get(active) and layer.objects.active!=layer.objects[active] and bpy.context.mode=='OBJECT':
                layer.objects.active = layer.objects[active]
            layer.update()


def named(patterns, kinds=('MESH',)):
    """Objects of the view layer by exact name, by * pattern or by collection name."""
    layer = bpy.context.view_layer
    out = []
    for text in [patterns] if isinstance(patterns, str) else list(patterns or []):
        found = [layer.objects[text]] if text in layer.objects else []
        if not found and text in bpy.data.collections:
            found = [o for o in bpy.data.collections[text].all_objects if o.name in layer.objects]
        if not found and any(c in text for c in '*?['):
            # Names such as "Oath • Base" or "Coat [old]": only * and ? are special.
            found = [o for o in layer.objects if fnmatch.fnmatchcase(o.name, text.replace('[', '[[]'))]
        if not found:
            raise ValueError('Nothing is named %r. Use an object, a collection or a pattern such as "Coat*"'%text)
        out += found
    return [o for o in dict.fromkeys(out) if o.type in kinds]


def chosen(design):
    """The meshes a design is about: parts, else the character's brief, else the selection, else everything visible."""
    parts = design.get('parts')
    if parts:
        return [o for o in named(parts) if o.visible_get()]
    if design.get('character'):
        from . import brief22
        brief = brief22.read(design['character'])
        if not brief:
            raise ValueError('No brief for %s. Name the parts instead'%design['character'])
        names = []
        for field in ('parts', 'head', 'hair', 'eyes', 'teeth'):
            value = brief.get(field) or []
            names += [value] if isinstance(value, str) else value
        found = [o for o in named([n for n in names if n in bpy.data.objects]) if o.visible_get()]
        if found:
            return found
    layer = bpy.context.view_layer
    from . import kit
    picked = [o for o in layer.objects if o.type=='MESH' and o.select_get() and o.visible_get()]
    if len(picked)>1:
        return picked
    return [o for o in layer.objects if o.type=='MESH' and o.visible_get() and not kit.is_reference(o)]


def rig_of(objects):
    for o in objects:
        for m in o.modifiers:
            if m.type=='ARMATURE' and m.object:
                return m.object
        if o.parent and o.parent.type=='ARMATURE':
            return o.parent


def pose(rig, wanted):
    """A named test pose (run, crouch, arms, twist, turn, jump, strike, overhead, deep) or {bone: [axis, degrees]} in the rig's space."""
    from mathutils import Matrix, Vector
    from . import rig_review
    if not rig or rig.library:
        raise ValueError('These parts have no local rig to pose')
    if isinstance(wanted, str):
        facing = '+Y' if (rig.matrix_world.to_3x3()@Vector((0, 1, 0))).y<0 else '-Y'
        try:
            _, commands, missing = next(iter(rig_review.pose_set(rig, dict(poses=[wanted], forward=facing))))
        except KeyError:
            raise ValueError('Unknown pose %r. Use run, crouch, arms, twist, turn, jump, strike, overhead or deep'%wanted)
        for bone, matrix in commands:
            bone.matrix_basis = matrix
        bpy.context.view_layer.update()
        return missing
    import math
    missing = []
    for name, (axis, degrees) in dict(wanted).items():
        bone = rig.pose.bones.get(name)
        if not bone:
            missing.append(name)
            continue
        m = bone.matrix.copy()
        at = Matrix.Translation(m.translation)
        turn = Matrix.Rotation(math.radians(degrees), 4, axis if isinstance(axis, str) else Vector(axis))
        bone.matrix = at@turn@at.inverted()@m
        bpy.context.view_layer.update()
    return missing
