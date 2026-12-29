# What follows a change in the scene: a soft chime, and the open .blend saved in
# place. changed() is the one signal, raised once a change has really landed: by
# live.py for its jobs, by watch() for everything whose effect is only known
# afterwards (the bridge's tools, scripts, a finished reconstruction). tick()
# runs from Paintdrop's timer on Blender's main thread and does the rest once a
# run of changes has settled.
import contextlib
import hashlib
import os
import random
import re
import shutil
import time
from pathlib import Path

import bpy

from .session import session

CHIME_FILE = Path(__file__).with_name("chime.wav")
CHIME_WAIT = 0.4   # seconds of quiet before the chime
SAVE_WAIT = 2.0    # ... and before saving
SAVE_LATEST = 30.0 # but no longer than this after the first unsaved change
PATIENCE = 60.0    # held up this long by a render or a tool: say so
in_background = False # (tests: save without a window too)

# A script's changes to an image's pixels raise no update in Blender
_PIXELS = re.compile(r"\.pixels\s*(\.foreach_set|(\[[^\]]*\])?\s*=(?!=))")
_RELOAD = re.compile(r"\.reload\(\s*\)")

_chime_due = 0.0
_save_due = 0.0
_save_since = 0.0
_save_file = ""
_held = False       # said that saving waits
_said_unnamed = False
_backed_up = set()  # files whose version from before is kept (this session)
_seen = None        # while watching: session_uids of what Blender updated
_loads = 0
revision = 0  # Only a successful scene change earns a bridge undo entry.
_sound = None
_playing = None


def settings():
	addon = bpy.context.preferences.addons.get(__package__)
	return addon.preferences if addon is not None else None


def _say(text: str) -> None:
	if not session.log or session.log[-1] != ("paintdrop", text):
		session.log.append(("paintdrop", text))


# ---- the signal ----

def changed() -> None:
	"""A change has landed in the scene."""
	global revision
	revision += 1
	global _chime_due, _save_due, _save_since, _save_file, _said_unnamed
	prefs = settings()
	if prefs is None:
		return
	now = time.monotonic()
	if prefs.chime:
		_chime_due = now + CHIME_WAIT
	if not prefs.auto_save or (bpy.app.background and not in_background):
		return
	if not bpy.data.filepath:
		if not _said_unnamed:
			_said_unnamed = True
			_say("This scene has no file yet, so it isn't saved automatically. Save it once with Ctrl+S.")
		return
	if not _save_due or _save_file != bpy.data.filepath:
		_save_since = now
	_save_file = bpy.data.filepath
	_save_due = min(now + SAVE_WAIT, _save_since + SAVE_LATEST)


class _Watch:
	failed = False # set by the caller when a call failed without raising


@contextlib.contextmanager
def watch(code: str = ""):
	"""Raises changed() if what runs inside changes the scene (code: the script it runs, if any)."""
	global _seen
	state = _Watch()
	bpy.context.view_layer.update() # (what was pending before isn't this call's)
	loads, before, images = _loads, _outline(), _images()
	_seen = set()
	try:
		yield state
		if _loads == loads:
			bpy.context.view_layer.update()
		seen = _seen
	finally:
		_seen = None
	if state.failed or _loads != loads: # (another file now: nothing here to save)
		return
	if seen & _alive() or _outline() != before or _painted(images, code) or _RELOAD.search(code):
		changed()


@bpy.app.handlers.persistent
def updated(scene, graph):
	if _seen is None:
		return
	for update in graph.updates:
		item = update.id.original
		# Scenes and collections update for a mere selection, and every object's
		# shading when anything is added or hidden: _outline() sees those changes
		if isinstance(item, (bpy.types.Scene, bpy.types.Collection)):
			continue
		if update.is_updated_geometry or update.is_updated_transform or (update.is_updated_shading and not isinstance(item, bpy.types.Object)):
			_seen.add(item.session_uid)


def _alive() -> set:
	"""What the file still holds (a script's own temporary pieces are gone)."""
	return {item.session_uid for prop in bpy.data.bl_rna.properties if prop.type == "COLLECTION" for item in getattr(bpy.data, prop.identifier)}


def _outline() -> tuple:
	"""Names, visibility and grouping, which don't show in Blender's updates."""
	return ([(o.session_uid, o.name, o.hide_viewport, o.hide_render, o.visible_get()) for o in bpy.data.objects],
		[(m.session_uid, m.name) for m in bpy.data.materials],
		[(c.name, [o.session_uid for o in c.objects], [k.name for k in c.children]) for c in [*bpy.data.collections, *(s.collection for s in bpy.data.scenes)]])


def _images() -> dict:
	found = {}
	for image in bpy.data.images:
		packed = image.packed_file
		stamp = 0
		if packed is None and image.source == "FILE":
			try:
				stamp = os.stat(bpy.path.abspath(image.filepath, library=image.library)).st_mtime_ns
			except (OSError, ValueError):
				pass
		found[image.session_uid] = (image.is_dirty, (packed.as_pointer(), packed.size) if packed else None, stamp)
	return found


def _painted(before: dict, code: str) -> bool:
	now = _images()
	if any(now[key] != before[key] for key in now.keys() & before.keys()):
		return True
	# An image already unsaved before looks the same when painted again
	return bool(_PIXELS.search(code)) and any(now[key][0] for key in now.keys() & before.keys())


# ---- once it has settled ----

def tick() -> None:
	"""From Paintdrop's timer. Never raises: the timer also carries the bridge."""
	global _chime_due, _save_due
	now = time.monotonic()
	if _chime_due and now >= _chime_due:
		_chime_due = 0.0
		if not bpy.app.background:
			play()
	if _save_due and now >= _save_due:
		try:
			_settle(now)
		except Exception as error:
			_save_due = 0.0
			_say("Auto-save failed: %s" % str(error).strip()[:200])


def sample() -> None:
	"""The chime alone, to hear the volume being set."""
	global _chime_due
	_chime_due = time.monotonic() + CHIME_WAIT


def play(volume: float = None) -> bool:
	"""Plays the chime without waiting for it; False when this computer can't."""
	global _sound, _playing
	try:
		import aud
		if _sound is None:
			_sound = aud.Sound.file(str(CHIME_FILE)).cache()
		level = settings().chime_volume if volume is None else volume
		# (a hair higher or lower each time, so it doesn't tire)
		_playing = aud.Device().play(_sound.pitch(random.uniform(0.98, 1.02)).volume(level))
		return True
	except Exception:
		return False


def _occupied() -> str:
	"""What saving has to wait for: a render, a bake or a tool in the user's hand."""
	for job, name in (("RENDER", "a render"), ("OBJECT_BAKE", "a bake")):
		if bpy.app.is_job_running(job):
			return name
	return next((operator.name or operator.bl_idname for window in bpy.context.window_manager.windows for operator in window.modal_operators), "")


def _settle(now: float) -> None:
	global _save_due, _held
	prefs = settings()
	if prefs is None or not prefs.auto_save or bpy.data.filepath != _save_file:
		_save_due = 0.0
		return
	busy = _occupied()
	if busy:
		_save_due = now + 1.0
		if not _held and now - _save_since > PATIENCE:
			_held = True
			_say("Auto-save is waiting for %s to finish." % busy)
		return
	_save_due, _held = 0.0, False
	path = Path(_save_file)
	if not path.is_file():
		raise OSError("%s is no longer on disk. Save it yourself to keep it." % path.name)
	if _save_file not in _backed_up:
		kept = _back_up(path)
		_backed_up.add(_save_file)
		_say("Saving %s after changes. The version from before is %s" % (path.name, kept))
	windows = bpy.context.window_manager.windows
	with bpy.context.temp_override(window=windows[0]) if windows else contextlib.nullcontext():
		if "FINISHED" not in bpy.ops.wm.save_mainfile(check_existing=False):
			raise RuntimeError("Blender didn't save %s" % path.name)


def _back_up(path: Path) -> Path:
	"""The file as it is on disk, copied to one place per file path."""
	from . import bridge
	folder = bridge.INFO_FILE.parent / "backups"
	folder.mkdir(parents=True, exist_ok=True)
	mark = hashlib.blake2b(os.path.normcase(str(path)).encode("utf-8"), digest_size=4).hexdigest()
	kept = folder / ("%s-%s.blend" % (path.stem, mark))
	temp = kept.with_suffix(".tmp") # (never half a copy over a whole one)
	shutil.copy2(path, temp)
	temp.replace(kept)
	return kept


# ---- the file changes under us ----

@bpy.app.handlers.persistent
def loading(*args):
	"""Another file, or this one again: what was waiting is no longer there to save."""
	global _loads, _save_due, _chime_due, _held, _said_unnamed
	_loads += 1
	_save_due = _chime_due = 0.0
	_held = _said_unnamed = False


@bpy.app.handlers.persistent
def saved(path="", *args):
	"""Saved by the user, a script or us: nothing left to do."""
	global _save_due
	if path == _save_file:
		_save_due = 0.0


HANDLERS = (("load_pre", loading), ("save_post", saved), ("depsgraph_update_post", updated))


def register():
	for name, handler in HANDLERS:
		getattr(bpy.app.handlers, name).append(handler)


def unregister():
	global _sound, _playing
	loading()
	for name, handler in HANDLERS:
		if handler in getattr(bpy.app.handlers, name):
			getattr(bpy.app.handlers, name).remove(handler)
	if _playing is not None:
		try:
			_playing.stop()
		except Exception: # (already played to its end)
			pass
	_sound = _playing = None
	_backed_up.clear()
