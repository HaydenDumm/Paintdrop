# Paintdrop connects a local MCP client to Blender's main thread.
# The sidebar displays the connected client and the current project.
import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty

from . import after, bridge, library, profile, reference, swatches, tools
from .session import session
from . import sculpt, live, clothing, quick, markup, runner23


class PaintdropPreferences(bpy.types.AddonPreferences):
	bl_idname = __package__

	connect_on_start: BoolProperty(name="Connect when Blender starts", default=True,
		description="Open the local Paintdrop bridge when Blender starts")
	profile: StringProperty(name="Project profile", subtype="FILE_PATH",
		description="A JSON file with your project's conventions, grid, palette and asset folder (see profiles/example.json). Empty: generic defaults")
	asset_folder: StringProperty(name="Asset folder", subtype="DIR_PATH",
		description="Where the asset libraries live. Empty: the profile's, else Paintdrop's own folder")
	chime: BoolProperty(name="Chime", default=True,
		description="Play a soft chime when Paintdrop has changed the model")
	chime_volume: FloatProperty(name="Volume", subtype="FACTOR", min=0.0, max=1.0, default=0.35, update=lambda self, context: after.sample(),
		description="How loud the chime is")
	auto_save: BoolProperty(name="Auto-save", default=True,
		description="Save the open .blend after Paintdrop's changes. The version from before is kept once per session in Paintdrop's backups folder")

	def draw(self, context):
		layout = self.layout
		layout.prop(self, "connect_on_start")
		_after_row(layout, self)
		layout.prop(self, "profile")
		try:
			layout.label(text="Project: %s" % profile.current()["name"])
		except Exception as error:
			layout.label(text="The profile couldn't be read: %s" % error, icon="ERROR")
		layout.prop(self, "asset_folder")
		layout.label(text="Assets: %s" % library.folder())


def _after_row(layout, prefs):
	row = layout.row(align=True)
	row.prop(prefs, "chime", toggle=True, icon="SOUND")
	volume = row.row(align=True)
	volume.enabled = prefs.chime
	volume.prop(prefs, "chime_volume", text="", slider=True)
	row.prop(prefs, "auto_save", toggle=True, icon="FILE_TICK")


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
		after.changed()
		return {"FINISHED"}


class PAINTDROP_OT_palette(bpy.types.Operator):
	bl_idname = "paintdrop.palette"
	bl_label = "Colour palette"
	bl_description = "Show a numbered colour palette beside the selected reference picture, or beside every picture that has none"
	bl_options = {"REGISTER", "UNDO"}

	def execute(self, context):
		chosen = [o for o in context.selected_objects if o in swatches.pictures()]
		done = {b.get("paintdrop_reference") for b in swatches.boards()}
		names = [o.name for o in chosen] or [o.name for o in swatches.pictures() if o.name not in done]
		if not names:
			self.report({"INFO"}, "Every reference picture has a palette" if done else "Add a reference picture first (drag an image into the viewport)")
			return {"CANCELLED"}
		for name in names:
			try:
				session.log.append(("paintdrop", swatches.build({"reference": name}).split(":")[0]))
			except Exception as error:
				self.report({"WARNING"}, str(error)[:200])
		after.changed()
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


class PAINTDROP_OT_job(bpy.types.Operator):
	bl_idname = "paintdrop.job"
	bl_label = "Manage Paintdrop task"
	bl_options = {'UNDO'}
	job: StringProperty()
	action: StringProperty()

	def execute(self, context):
		try:
			data = {'action':self.action,'job':self.job}
			if self.job.startswith('ls-') and self.action=='apply':
				data['confirmed'] = True
			result = live.dispatch(data)
		except Exception as error:
			self.report({'WARNING'}, str(error))
			return {'CANCELLED'}
		self.report({'INFO'}, result.get('reason',result.get('state','Saved regional preference')))
		return {'FINISHED'}


def _live_panel(layout):
	for key, job in reversed(list(live.live23._jobs.items())):
		state = job['state']
		if state in ('checked','reverted'):
			continue
		box = layout.box()
		box.label(text='Live Studio  /  '+state.title(), icon='TIME' if state=='running' else 'MODIFIER')
		for item in job['targets']:
			suffix = '   '+str(len(item['ids']))+' vertices' if 'ids' in item else ''
			box.label(text=item['name'][:31]+suffix)
		for line in _wrap(job.get('reason',''),42):
			if line:
				box.label(text=line)
		row = box.row(align=True)
		if state in ('waiting','ready'):
			op = row.operator('paintdrop.job',text='Apply')
			op.action,op.job = 'apply',key
		if state=='applied':
			op = row.operator('paintdrop.job',text='Roll back')
			op.action,op.job = 'rollback',key
		else:
			op = row.operator('paintdrop.job',text='Cancel' if state=='running' else 'Dismiss')
			op.action,op.job = 'cancel',key


def _activity(layout):
	_live_panel(layout)
	if live.follow.key:
		op = layout.operator('paintdrop.job',text='Stop following sculpt',icon='PAUSE')
		op.action,op.job = 'unfollow',live.follow.key
	for key, job in list(live._jobs.items())[::-1]:
		state = live.status(key)
		status = state['state']
		if status == 'reverted':
			continue
		box = layout.box()
		title = job['options']['action'].title()+' / '+job['name']
		box.label(text=title[:42],icon='TIME' if status=='running' else 'MODIFIER')
		box.label(text=status.title() + ('  -  '+str(state['worker_ms'])+' ms' if 'worker_ms' in state else ''))
		if status=='ready' and job['options']['action'] in ('pose_check','rig_copy'):
			if 'triangles' in state:
				box.label(text=f"{state['triangles']:,} triangles")
			hits=sum(state.get('contacts',{}).values())
			box.label(text=f"{hits} crossings across poses",icon='ERROR' if hits else 'CHECKMARK')
			if not state.get('pairs'):
				box.label(text="No garment checks selected",icon='INFO')
			if state.get('guards'):
				box.label(text="Pose guards removed in copy",icon='INFO')
			if state.get('skipped'):
				box.label(text="Incomplete poses, see report",icon='INFO')
			box.operator('paintdrop.save_review',text='Save Review Files').job=key
		if state.get('control_triangles'):
			box.label(text=f"{state['control_triangles']:,} base tris")
		if 'triangle_pairs' in state:
			a,b = state['triangle_pairs']
			box.label(text=f"Crossings {a} to {b}",icon='ERROR' if b else 'CHECKMARK')
		for direction, values in state.get('iou',{}).items():
			box.label(text=f"{direction} overlap {values[0]:.1%} to {values[1]:.1%}")
		if state.get('paused'):
			box.label(text=state['paused'][:42],icon='INFO')
		if status=='failed':
			for line in _wrap(state['error'].splitlines()[-1] if state['error'] else 'Worker failed',38):
				box.label(text=line)
		row = box.row(align=True)
		def button(action,text):
			op = row.operator('paintdrop.job',text=text)
			op.action,op.job = action,key
		if status=='ready' and job['options']['action'] not in ('face_grid','face_measure','audit','game_copy','rig_copy','pose_check'):
			button('apply','Apply')
		if status=='applied':
			if not job.get('rated') and 'scope' in job['options']:
				button('feedback','Learn this')
			button('rollback','Roll back')
		else:
			button('cancel','Cancel' if status=='running' else 'Discard')
		if status=='applied':
			break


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
		row.operator("paintdrop.palette", icon="COLOR")
		row.operator("paintdrop.clear_log", text="", icon="TRASH")
		try:
			layout.label(text="Project: %s" % profile.current()["name"], icon="PRESET")
		except Exception:
			layout.label(text="The project profile couldn't be read", icon="ERROR")
		prefs = after.settings()
		if prefs is not None:
			_after_row(layout, prefs)
		_activity(layout)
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


_last_task = None

def _pump():
	global _last_task
	live.runner.tick()
	runner23.tick()
	# Leave the FIFO untouched while Blender owns an interactive undo step.
	# Expired calls will still be discarded by session.pump when it resumes.
	if session.stroke_pending():
		return .05
	for job in list(live.live23._jobs.values()):
		if job['state']=='running' and job['proc'].poll() is not None:
			bridge._run('paintdrop',dict(action='status',job=job['key']))
	live.follow.tick()
	live.studio_watch.tick()
	after.tick()
	signature = tuple((key,job['proc'].code,job.get('applied'),job.get('reverted'))
	                  for key,job in live._jobs.items())
	signature += tuple((k,j['state']) for k,j in live.live23._jobs.items())
	signature += tuple((k,j['state']) for k,j in panel28.sculpt28.JOBS.items())
	if live.studio_watch.info()['watching']:
		signature+=(('studio_watch',live.studio_watch.info()['full'],live.studio_watch.info()['pending']),)
	if signature != _last_task:
		_last_task = signature
		for window in bpy.context.window_manager.windows:
			for area in window.screen.areas:
				if area.type=='VIEW_3D':
					area.tag_redraw()
	return session.pump()


def _connect_on_start():
	addon = bpy.context.preferences.addons.get(__package__)
	if addon is not None and addon.preferences.connect_on_start and not bpy.app.background:
		bridge.start()


CLASSES = (PaintdropPreferences, PAINTDROP_OT_connect, PAINTDROP_OT_test_scene, PAINTDROP_OT_palette, PAINTDROP_OT_clear_log, PAINTDROP_OT_save_asset, PAINTDROP_OT_skip_asset, PAINTDROP_OT_job, PAINTDROP_PT_panel) + clothing.CLASSES
SAVE_PROPS = ("paintdrop_save_objects", "paintdrop_save_name", "paintdrop_save_catalog", "paintdrop_save_family", "paintdrop_save_notes", "paintdrop_save_origin")


from . import inspector20, panel20, panel28
CLASSES += panel20.CLASSES + inspector20.CLASSES + markup.CLASSES + quick.CLASSES
CLASSES += panel28.CLASSES


from . import facepaint, wardrobe21, versions21, links21, panel21, studio22, panel22, panel24, panel25, core26, panel26, marks26, hair26, layers27, panel27

PORTRAIT = (core26, panel26, marks26, hair26, layers27, panel27)


def register():
	links21.register()
	versions21.register()
	panel21.register()
	panel22.register()
	panel24.register()
	facepaint.register()
	panel25.register()
	for part in PORTRAIT:
		part.register()
	bpy.utils.register_class(wardrobe21.PAINTDROP_OT_wardrobe_change)
	for cls in CLASSES:
		bpy.utils.register_class(cls)
	markup.register()
	wm = bpy.types.WindowManager
	wm.paintdrop_save_objects = StringProperty()
	wm.paintdrop_save_name = StringProperty(name="Name")
	wm.paintdrop_save_catalog = StringProperty(name="Catalog")
	wm.paintdrop_save_family = StringProperty(name="Family")
	wm.paintdrop_save_notes = StringProperty(name="Notes")
	wm.paintdrop_save_origin = EnumProperty(name="Origin", items=[("bottom_center", "Bottom middle", ""), ("world_origin", "World origin", ""), ("cursor", "3D cursor", "")])
	sculpt.register()
	sculpt.ui.WATCH = after.watch
	after.register()
	bpy.app.handlers.load_pre.append(live.close)
	bpy.app.handlers.depsgraph_update_post.append(live.follow.changed)
	tools.propose_hook = propose
	bpy.app.timers.register(_pump, persistent=True)
	bpy.app.timers.register(_connect_on_start, first_interval=1.0)


def unregister():
	studio22.jobs22.close()
	wardrobe21.jobs21.close()
	for part in reversed(PORTRAIT):
		part.unregister()
	panel25.unregister()
	facepaint.unregister()
	panel24.unregister()
	panel22.unregister()
	bpy.utils.unregister_class(wardrobe21.PAINTDROP_OT_wardrobe_change)
	panel21.unregister()
	versions21.unregister()
	links21.unregister()
	inspector20.stop()
	markup.unregister()
	if live.follow.changed in bpy.app.handlers.depsgraph_update_post:
		bpy.app.handlers.depsgraph_update_post.remove(live.follow.changed)
	if live.close in bpy.app.handlers.load_pre:
		bpy.app.handlers.load_pre.remove(live.close)
	live.close()
	after.unregister()
	sculpt.ui.WATCH = None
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
