# Paintdrop connects a local MCP client to Blender's main thread.
# The sidebar displays the connected client and the current project.
import bpy
from bpy.props import BoolProperty, EnumProperty, StringProperty

from . import bridge, library, profile, reference, tools
from .session import session
from . import sculpt, live


class PaintdropPreferences(bpy.types.AddonPreferences):
	bl_idname = __package__

	connect_on_start: BoolProperty(name="Connect when Blender starts", default=True,
		description="Open the local Paintdrop bridge when Blender starts")
	profile: StringProperty(name="Project profile", subtype="FILE_PATH",
		description="A JSON file with your project's conventions, grid, palette and asset folder (see profiles/example.json). Empty: generic defaults")
	asset_folder: StringProperty(name="Asset folder", subtype="DIR_PATH",
		description="Where the asset libraries live. Empty: the profile's, else Paintdrop's own folder")

	def draw(self, context):
		layout = self.layout
		layout.prop(self, "connect_on_start")
		layout.prop(self, "profile")
		try:
			layout.label(text="Project: %s" % profile.current()["name"])
		except Exception as error:
			layout.label(text="The profile couldn't be read: %s" % error, icon="ERROR")
		layout.prop(self, "asset_folder")
		layout.label(text="Assets: %s" % library.folder())


class PAINTDROP_OT_connect(bpy.types.Operator):
	bl_idname = "paintdrop.connect"
	bl_label = "Connect to Codex"
	bl_description = "Allow a local MCP client to edit this scene. Press again to disconnect"

	def execute(self, context):
		if bridge.running():
			bridge.stop()
		else:
			bridge.start()
		return {"FINISHED"}


class PAINTDROP_OT_test_scene(bpy.types.Operator):
	bl_idname = "paintdrop.test_scene"
	bl_label = "Test scene"
	bl_description = "Reference tiles and the footprint (with the corner cut, road height, a lane and a scale model where your profile has them)"
	bl_options = {"REGISTER", "UNDO"}

	def execute(self, context):
		session.log.append(("paintdrop", reference.build()))
		return {"FINISHED"}


class PAINTDROP_OT_clear_log(bpy.types.Operator):
	bl_idname = "paintdrop.clear_log"
	bl_label = "Clear log"
	bl_description = "Clear Paintdrop's log (the scene stays)"

	def execute(self, context):
		session.log.clear()
		return {"FINISHED"}


# ---- saving new components ----

def propose(objects, name, catalog, family, notes, origin):
	wm = bpy.context.window_manager
	wm.paintdrop_save_objects = ",".join(objects)
	wm.paintdrop_save_name = name
	wm.paintdrop_save_catalog = catalog
	wm.paintdrop_save_family = family or library.default_family()
	wm.paintdrop_save_notes = notes
	wm.paintdrop_save_origin = origin


class PAINTDROP_OT_save_asset(bpy.types.Operator):
	bl_idname = "paintdrop.save_asset"
	bl_label = "Save component"
	bl_description = "Save it into the asset library under this name"

	def execute(self, context):
		wm = context.window_manager
		objects = [bpy.data.objects.get(n) for n in wm.paintdrop_save_objects.split(",") if n]
		try:
			where = library.save(objects, wm.paintdrop_save_name.strip(), wm.paintdrop_save_catalog.strip(), wm.paintdrop_save_family.strip(),
				wm.paintdrop_save_notes.strip(), wm.paintdrop_save_origin)
		except Exception as error:
			self.report({"ERROR"}, str(error)[:300])
			return {"CANCELLED"}
		session.log.append(("paintdrop", "Saved " + where))
		wm.paintdrop_save_objects = ""
		return {"FINISHED"}


class PAINTDROP_OT_skip_asset(bpy.types.Operator):
	bl_idname = "paintdrop.skip_asset"
	bl_label = "Skip"
	bl_description = "Don't save it"

	def execute(self, context):
		context.window_manager.paintdrop_save_objects = ""
		return {"FINISHED"}


# ---- the panel ----

class PAINTDROP_PT_panel(bpy.types.Panel):
	bl_space_type = "VIEW_3D"
	bl_region_type = "UI"
	bl_category = "Paintdrop"
	bl_label = "Paintdrop"

	def draw(self, context):
		layout = self.layout
		wm = context.window_manager
		connected = bridge.running()
		layout.operator("paintdrop.connect", text=f"Connected to {bridge.client}" if connected else f"Connect to {bridge.client}",
			icon="LINKED" if connected else "UNLINKED", depress=connected)
		if connected:
			layout.label(text=f"Ask {bridge.client} to use Paintdrop", icon="INFO")
		row = layout.row(align=True)
		row.operator("paintdrop.test_scene", icon="GRID")
		row.operator("paintdrop.clear_log", text="", icon="TRASH")
		try:
			layout.label(text="Project: %s" % profile.current()["name"], icon="PRESET")
		except Exception:
			layout.label(text="The project profile couldn't be read", icon="ERROR")
		if wm.paintdrop_save_objects:
			box = layout.box()
			box.label(text="Save this new component?", icon="ASSET_MANAGER")
			box.prop(wm, "paintdrop_save_name", text="Name")
			box.prop(wm, "paintdrop_save_catalog", text="Catalog")
			box.prop(wm, "paintdrop_save_family", text="Family")
			box.prop(wm, "paintdrop_save_notes", text="Notes")
			box.prop(wm, "paintdrop_save_origin", text="Origin")
			row = box.row()
			row.operator("paintdrop.save_asset", icon="CHECKMARK")
			row.operator("paintdrop.skip_asset", icon="X")
		if session.log:
			log = layout.box()
			for who, text in session.log[-12:]:
				first = True
				for chunk in _wrap(text, 44):
					log.label(text=chunk, icon=("CONSOLE" if who == "mcp" else "LIGHT") if first else "BLANK1")
					first = False


def _wrap(text: str, width: int) -> list:
	lines = []
	for paragraph in text.splitlines() or [""]:
		while len(paragraph) > width:
			cut = paragraph.rfind(" ", 0, width)
			cut = cut if cut > 0 else width
			lines.append(paragraph[:cut])
			paragraph = paragraph[cut:].lstrip()
		lines.append(paragraph)
	return lines[:12]


def _pump():
	return session.pump()


def _connect_on_start():
	addon = bpy.context.preferences.addons.get(__package__)
	if addon is not None and addon.preferences.connect_on_start and not bpy.app.background:
		bridge.start()


CLASSES = (PaintdropPreferences, PAINTDROP_OT_connect, PAINTDROP_OT_test_scene, PAINTDROP_OT_clear_log, PAINTDROP_OT_save_asset, PAINTDROP_OT_skip_asset, PAINTDROP_PT_panel)
SAVE_PROPS = ("paintdrop_save_objects", "paintdrop_save_name", "paintdrop_save_catalog", "paintdrop_save_family", "paintdrop_save_notes", "paintdrop_save_origin")


def register():
	for cls in CLASSES:
		bpy.utils.register_class(cls)
	wm = bpy.types.WindowManager
	wm.paintdrop_save_objects = StringProperty()
	wm.paintdrop_save_name = StringProperty(name="Name")
	wm.paintdrop_save_catalog = StringProperty(name="Catalog")
	wm.paintdrop_save_family = StringProperty(name="Family")
	wm.paintdrop_save_notes = StringProperty(name="Notes")
	wm.paintdrop_save_origin = EnumProperty(name="Origin", items=[("bottom_center", "Bottom middle", ""), ("world_origin", "World origin", ""), ("cursor", "3D cursor", "")])
	sculpt.register()
	bpy.app.handlers.load_pre.append(live.close)
	tools.propose_hook = propose
	bpy.app.timers.register(_pump, persistent=True)
	bpy.app.timers.register(_connect_on_start, first_interval=1.0)


def unregister():
	if live.close in bpy.app.handlers.load_pre:
		bpy.app.handlers.load_pre.remove(live.close)
	live.close()
	if bpy.app.timers.is_registered(_connect_on_start):
		bpy.app.timers.unregister(_connect_on_start)
	sculpt.unregister()
	bridge.stop()
	if bpy.app.timers.is_registered(_pump):
		bpy.app.timers.unregister(_pump)
	tools.propose_hook = None
	for prop in SAVE_PROPS:
		if hasattr(bpy.types.WindowManager, prop):
			delattr(bpy.types.WindowManager, prop)
	for cls in reversed(CLASSES):
		try:
			bpy.utils.unregister_class(cls)
		except RuntimeError: # (not registered: an update replaced an older version mid-session)
			pass
