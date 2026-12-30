"""Live, rest-space garment fit. Blender owns evaluation, undo and persistence."""
import bpy
from bpy.props import FloatProperty, StringProperty

FIT = "Paintdrop | Follow body"
SHELL = "Paintdrop | Fabric thickness"
OWNER = "_paintdrop_rest_body"
LINK = "_paintdrop_clothing_link"


def guide_for(obj, body):
    return (obj != body and obj.type == 'MESH' and obj.get(OWNER) == body
            and obj.hide_viewport and obj.data == body.data
            and all(m.type in {'TRIANGULATE','SURFACE_DEFORM'} for m in obj.modifiers) and obj.hide_render)


def single_source(obj):
    """Allow only our private rest guide alongside the original mesh."""
    if obj.get(OWNER):
        return False
    if obj.data.users == 1:
        return True
    return (obj.data.users == 2 and not obj.data.use_fake_user
            and any(guide_for(other, obj) for other in bpy.data.objects))


def modifier(part):
    uid = part.get(LINK)
    if uid is not None:
        return next((m for m in part.modifiers
                     if m.type == 'SURFACE_DEFORM' and m.persistent_uid == uid), None)


def _mesh(name):
    ob = bpy.context.view_layer.objects.get(name)
    if not ob or ob.type != 'MESH' or ob.mode != 'OBJECT' or not ob.data.polygons:
        raise ValueError(f"Choose a mesh with faces in Object mode ({name})")
    if ob.get(OWNER):
        raise ValueError("Select the visible body, not the hidden rest guide")
    if ob.library or ob.data.library or not ob.is_editable:
        raise ValueError(f"Use local meshes ({name})")
    return ob


def _rig(ob):
    arms = [m for m in ob.modifiers if m.type == 'ARMATURE']
    if len(arms) > 1 or (arms and not arms[0].object):
        raise ValueError(f"Check the armature on {ob.name}")
    return arms[0].object if arms else None


def _release(guide):
    # Modifier targets can be weak references. Check actual sibling links.
    if (guide and guide.get(OWNER) and guide_for(guide, guide[OWNER])
            and guide.users == len(guide.users_collection)
            and not any(m.type == 'SURFACE_DEFORM' and m.target == guide
                        for o in bpy.data.objects for m in o.modifiers)):
        bpy.data.objects.remove(guide)


def _scale(part):
    scale = part.matrix_world.to_scale()
    if min(scale) <= 1e-7 or max(scale) / min(scale) > 1.001:
        raise ValueError(f"Apply the scale of {part.name} before adding thickness")
    return bpy.context.scene.unit_settings.scale_length * scale.x


def bind(body, parts, thickness_mm=0., strength=1., group='', layered=False):
    if not 0 <= thickness_mm <= 30 or not 0 < strength <= 1:
        raise ValueError("Use 0–30 mm thickness and a follow strength above zero through 1")
    if not parts or len(parts) > 32 or len(set(parts)) != len(parts) or body in parts:
        raise ValueError("Select 1–32 distinct garments, then select the body last")
    upstream = modifier(body) if layered else None
    def valid(m):
        if upstream and m.type == 'NODES':
            from . import drape18
            return drape18.managed(body,m)
        if m.type in {'ARMATURE','COLLISION'} or m==upstream or (m.type=='CORRECTIVE_SMOOTH' and m.name=='PD | Joint response'):
            return True
        return bool(upstream and (m.type,m.name) in {
            ('SOLIDIFY',SHELL),('BEVEL','Paintdrop | Rolled hem'),
            ('SHRINKWRAP','Paintdrop | Outside guard')})
    if not single_source(body) or any(not valid(m) for m in body.modifiers):
        raise ValueError("Use a single-user body with only shape keys and an optional armature")
    rig = _rig(body)
    for p in parts:
        if _rig(p) != rig:
            raise ValueError(f"Match {p.name} and {body.name} to the same armature")
        if p.get(OWNER) or modifier(p) or any(m.type == 'SURFACE_DEFORM' for m in p.modifiers):
            raise ValueError(f"{p.name} already has a surface binding")
        if any(m.type in {'CLOTH','MULTIRES','SOFT_BODY','MESH_DEFORM'} for m in p.modifiers):
            raise ValueError(f"Use an unsimulated garment for fitting ({p.name})")
        if group and not p.vertex_groups.get(group):
            raise ValueError(f"No vertex group {group} on {p.name}")
        if thickness_mm:
            if any(m.type == 'SOLIDIFY' for m in p.modifiers):
                raise ValueError(f"{p.name} already has thickness. Use 0 mm to keep it")
            _scale(p)
    # Using the posed body directly on rigged clothing would apply the pose twice.
    # A private object links the artist's actual mesh and shape keys, but has no
    # armature and stays hidden from the viewport and renders.
    target = body
    split = any(len(poly.vertices) > 3 for poly in body.data.polygons)
    if rig or split or upstream:
        target = next((o for o in bpy.data.objects if guide_for(o, body)), None)
        if target is None:
            if upstream:
                # Copy just the upstream rest deformation. Bone motion belongs
                # on the visible output once, after the whole fit chain.
                target = body.copy()
                target.animation_data_clear()
                target.parent = None
                target.constraints.clear()
                for item in list(target.modifiers):
                    if item.type != 'SURFACE_DEFORM':
                        target.modifiers.remove(item)
                target.pop(LINK, None)
                target.name = "Paintdrop rest | " + body.name
            else:
                target = bpy.data.objects.new("Paintdrop rest | " + body.name, body.data)
            target[OWNER] = body
            target.matrix_world = body.matrix_world
            bpy.context.scene.collection.objects.link(target)
            target.hide_viewport = True
            target.hide_render = True
            target.hide_select = True
            if split:
                # A fixed quad diagonal keeps indices stable as the sculpt changes.
                tri = target.modifiers.new('Stable triangles', 'TRIANGULATE')
                tri.quad_method = 'FIXED'
                tri.ngon_method = 'CLIP'
    created = []
    try:
        for p in parts:
            mod = p.modifiers.new(FIT, 'SURFACE_DEFORM')
            created.append((p,mod))
            mod.target = target
            mod.strength = strength
            mod.vertex_group = group
            p.modifiers.move(len(p.modifiers)-1, 0)
            bpy.context.view_layer.update()
            with bpy.context.temp_override(object=p, active_object=p):
                bpy.ops.object.surfacedeform_bind(modifier=mod.name)
            if not mod.is_bound:
                raise ValueError(f"Cannot bind {p.name}. Check the body faces and non-manifold edges")
            p[LINK] = mod.persistent_uid
            if thickness_mm:
                shell = p.modifiers.new(SHELL, 'SOLIDIFY')
                created.append((p,shell))
                shell.thickness = thickness_mm / (1000 * _scale(p))
                shell.offset = 1.
                shell.use_even_offset = True
                shell.use_rim = True
        bpy.context.view_layer.update()
    except Exception:
        for p,m in reversed(created):
            if m.type == 'SURFACE_DEFORM':
                p.pop(LINK, None)
            p.modifiers.remove(m)
        _release(target)
        raise
    return dict(state='linked', body=body.name, parts=[p.name for p in parts])


def finish(p, keep):
    mod = modifier(p)
    if mod is None:
        raise ValueError("Choose a garment linked by Paintdrop")
    target = mod.target
    if p.modifiers.get('Paintdrop | Outside guard'):
        raise ValueError('Remove the optional outside guard before finishing the fit')
    if any(guide_for(other, p) for other in bpy.data.objects):
        raise ValueError('Unlink outer layers first, then ' + p.name)
    rigid = p.modifiers.get('Paintdrop | Rigid detail')
    if rigid:
        from . import layers
        return layers.finish_rigid(p, mod, rigid, keep)
    if p.get('_pd_drape_link'):
        from . import drape18
        drape18.finish(p,mod,keep)
    elif keep:
        if (p.modifiers[0] != mod or not mod.is_bound or not mod.show_viewport
                or p.data.shape_keys or p.data.users != 1 or not target):
            raise ValueError("Keep Fit needs an enabled first binding and a single-user garment without shape keys")
        with bpy.context.temp_override(object=p, active_object=p):
            if 'FINISHED' not in bpy.ops.object.modifier_apply(modifier=mod.name):
                raise ValueError("Could not apply the fit")
    else:
        p.modifiers.remove(mod)
    del p[LINK]
    _release(target)
    bpy.context.view_layer.update()
    return dict(state='kept' if keep else 'released', object=p.name)


def run(obj, data):
    design = data.get('design', {})
    op = design.get('mode', 'link')
    if op == 'status':
        m = modifier(obj)
        target = m.target if m else None
        body = target.get(OWNER, target) if target else None
        return dict(state='linked' if m and m.is_bound and body else 'unlinked',
                    body=body.name if body else None, object=obj.name)
    if bpy.context.mode != 'OBJECT':
        raise ValueError("Finish the stroke and switch to Object mode to change clothing links")
    _mesh(obj.name)
    if op in {'plan','layers','contacts','drape','trim','guard'}:
        from . import layers
        return layers.run(obj, data)
    if op == 'link':
        return bind(obj, [_mesh(name) for name in data.get('parts', [])],
                    float(design.get('thickness_mm', 0)), float(data.get('strength', 1)),
                    design.get('group', ''))
    if op in {'keep','release'}:
        return finish(obj, op == 'keep')
    raise ValueError("Choose link, status, keep or release")


class PAINTDROP_OT_clothing(bpy.types.Operator):
    bl_idname = "paintdrop.clothing"
    bl_label = "Follow Body"
    bl_description = "Link selected garments to the active body, or finish the active garment"
    bl_options = {'UNDO'}
    operation: StringProperty(default='link', options={'HIDDEN'})
    thickness: FloatProperty(name="Outward thickness (mm)", default=0., min=0., max=30.,
                             description="0 keeps existing thickness. Use only for single panels with outward normals")
    strength: FloatProperty(name="Follow strength", default=1., min=.01, max=1.)
    group: StringProperty(name="Optional vertex group", default="")

    gap: FloatProperty(name="Clearance (mm)", default=.4, min=0., max=5.)
    bevel: FloatProperty(name="Hem bevel (mm)", default=.45, min=0., max=7.5)

    def draw(self,context):
        controls={
            'link':('strength','group','thickness'),
            'layers':('strength','thickness'),
            'trim':('thickness','bevel','group'),
            'drape':('group',),
            'guard':('gap','group'),
        }
        for field in controls.get(self.operation,()):
            self.layout.prop(self,field)
        if self.operation=='layers':
            self.layout.label(text="Keep existing shells at 0 mm")
            self.layout.label(text="Hardware follows as rigid pieces")
        if self.operation=='drape':
            self.layout.label(text="Use a nonempty pin group")

    def invoke(self, context, event):
        if self.operation in {'link','layers','trim','drape','guard'}:
            if self.operation=='trim':
                self.thickness=1.4
            return context.window_manager.invoke_props_dialog(self)
        return self.execute(context)

    def execute(self, context):
        body = context.active_object
        try:
            if not body or body.type != 'MESH' or not body.select_get():
                raise ValueError("Select a mesh")
            parts = [o.name for o in context.selected_objects if o != body and o.type=='MESH']
            if self.operation in {'pose_check','rig_copy'}:
                from . import live
                if not parts:
                    raise ValueError('Select the outfit and then the rigged body')
                protected=[n for n in parts if 'hair' in n.lower()]
                result=live.dispatch(dict(action=self.operation,object=body.name,parts=parts,
                                          design=dict(protect=[body.name]+protected)))
            else:
                result = run(body, dict(parts=parts, strength=self.strength,
                    design=dict(mode=self.operation,thickness_mm=self.thickness,
                                hem_mm=self.bevel,gap_mm=self.gap,group=self.group)))
        except Exception as error:
            self.report({'ERROR'}, str(error)[:240])
            return {'CANCELLED'}
        if 'contacts' in result:
            hits=sum(r['crossings'] for r in result['contacts'])
            self.report({'WARNING' if hits else 'INFO'},f"{len(parts)} pairs checked, {hits} intersecting triangle pairs")
        elif result['state']=='planned':
            for row in result['layers']:
                self.report({'INFO'},row['part']+" follows "+row['support']+" ("+row['role']+")")
        else:
            self.report({'INFO'}, "Clothing " + result['state'])
        return {'FINISHED'}


class PAINTDROP_OT_save_review(bpy.types.Operator):
    bl_idname = "paintdrop.save_review"
    bl_label = "Save review files"
    bl_description = "Save the report and optional rigged Blender copy in a new folder"
    job: StringProperty(options={'HIDDEN'})
    directory: StringProperty(subtype='DIR_PATH')

    def invoke(self,context,event):
        self.directory=bpy.path.abspath('//')
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self,context):
        import shutil
        from pathlib import Path
        from . import live
        try:
            result=live.status(self.job)
            if result['state']!='ready' or 'report' not in result:
                raise ValueError('Run the review again')
            folder=Path(bpy.path.abspath(self.directory))/('Paintdrop-'+self.job)
            folder.mkdir(exist_ok=False)
            for name in ('report','copy'):
                if result.get(name):
                    shutil.copy2(result[name],folder)
        except Exception as error:
            self.report({'ERROR'},str(error)[:240])
            return {'CANCELLED'}
        self.report({'INFO'},str(folder))
        return {'FINISHED'}


class PAINTDROP_PT_clothing(bpy.types.Panel):
    bl_label = "Clothing Fit"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Paintdrop"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        active = context.active_object
        if context.mode != 'OBJECT':
            layout.label(text="Switch to Object mode to manage fit")
            return
        if active and active.type == 'MESH' and modifier(active):
            state = run(active, {'design': {'mode':'status'}})
            layout.label(text="Following " + (state['body'] or "missing target"))
            layout.operator("paintdrop.clothing",text="Keep Fit and Unlink").operation = 'keep'
            layout.operator("paintdrop.clothing",text="Restore Original Fit").operation = 'release'
            layout.label(text="Thickness stays editable")
        else:
            layout.label(text="Select garments, then the body last")
            layout.operator("paintdrop.clothing",text="Follow Body")
            layout.operator("paintdrop.clothing",text="Preview Layer Order").operation = 'plan'
            layout.operator("paintdrop.clothing",text="Layer Outfit").operation = 'layers'
            layout.label(text="Sculpt with fixed topology")
        if not active or active.type!='MESH':
            return
        if any(m.type=='MASK' for m in active.modifiers):
            layout.operator('paintdrop.skin_link')
        def tool(mode,label):
            layout.operator("paintdrop.clothing",text=label).operation=mode
        layout.separator()
        tool("contacts","Check Against Selected")
        if not active.modifiers.get("Paintdrop | Rigid detail"):
            if modifier(active) and not active.modifiers.get("Paintdrop | Outside guard"):
                tool("guard","Add Outside Guard")
            tool("trim","Add Fabric Hem")
            tool("drape","Pin and Drape")
        if not modifier(active) and any(m.type=='ARMATURE' for m in active.modifiers):
            layout.separator()
            layout.label(text="Select outfit, then body last")
            tool("pose_check","Check Rig Poses")
            tool("rig_copy","Build Rigged Copy")


CLASSES = (PAINTDROP_OT_clothing, PAINTDROP_OT_save_review, PAINTDROP_PT_clothing)
