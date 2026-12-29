# Blender's side of a Claude Code session: the work queue that runs Claude
# Code's tool calls (from the bridge's threads) on Blender's main thread, where
# bpy may be used, and the log the Paintdrop panel shows. A timer pumps the queue.
import queue
import time

import bpy


class Session:
	def __init__(self):
		self.log = []     # (who, text) lines for the panel
		self._jobs = queue.Queue()
		self._shown = 0   # log lines the panel has drawn

		self._resume_at = 0.

	def stroke_pending(self):
		"""Wait for the interactive operator and its native undo finalization."""
		now = time.monotonic()
		if any(op.bl_idname.startswith(("PAINT_OT_", "SCULPT_OT_", "TRANSFORM_OT_", "WM_OT_radial_control", "PAINTDROP_OT_draw_note"))
				for win in bpy.context.window_manager.windows
				for op in getattr(win, "modal_operators", ())):
			self._resume_at = now + .25
			return True
		return now < self._resume_at

	def on_main_thread(self, name: str, work, timeout: float = None):
		"""Runs work() on Blender's main thread and waits: (result, failed)."""
		done = queue.Queue(maxsize=1)
		self._jobs.put((name, work, done, time.monotonic()+timeout if timeout else None))
		try:
			return done.get(timeout=timeout)
		except queue.Empty:
			return ("%s timed out (is Blender busy?)" % name, True)

	def pump(self) -> float:
		"""Runs the waiting calls (a timer, every 50 ms)."""
		ran = False
		for _ in range(1):
			try:
				name, work, done, deadline = self._jobs.get_nowait()
				if deadline and time.monotonic() >= deadline:
					continue
			except queue.Empty:
				break
			try:
				done.put((work(), False))
			except Exception as error:
				done.put(("%s failed: %s" % (name, error), True))
			ran = True
		if ran or len(self.log) != self._shown:
			self._shown = len(self.log)
			for window in bpy.context.window_manager.windows:
				for area in window.screen.areas:
					area.tag_redraw()
		return 0.05


session = Session()
