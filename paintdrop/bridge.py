# The local MCP bridge runs client calls inside Blender.
# Connect starts a small server on this computer only (127.0.0.1, a free port,
# a random token) and writes where it is to ~/.paintdrop/bridge.json. The MCP
# server the client runs (bridge/paintdrop_mcp.py in the Paintdrop repository) reads
# that file and forwards each tool call here, one JSON line each way. Every call
# runs on Blender's main thread through the session's queue, with explicit undo for changes in Object/Edit Mesh mode,
# and shows in the Paintdrop panel.
import json
import os
import secrets
import socketserver
import threading
import time
from pathlib import Path

import bpy

from . import after, library, profile, tools
from .session import session

INFO_FILE = Path(os.environ.get("PAINTDROP_HOME") or Path.home() / ".paintdrop") / "bridge.json" # (PAINTDROP_HOME: for tests)

RULES = """You are modelling in the user's open Blender scene through Paintdrop; they watch every change in the viewport, so act at once with the tools and reply in one short sentence.
Modelling conventions (unless the project's say otherwise): 1 Blender unit is 1 unit of the project's grid; a model's origin is the middle of its footprint on the ground; Z is up and the front is -Y. Work at sculpt quality. Prefer smooth curves and reversible preview subdivision. Reduce triangles only on export. For an existing mesh use paintdrop inspect, polish or texture then status and apply.
- For local modeling use paintdrop live with design.steps. Use confirmed=true for requested adjustments or inspect a preview before apply. Use shared=true in design only for intentional changes to linked instances.
- New character builds are drafts. Use sculpt_review for matched views, sculpt_preview with findings and steps, inspect proof before apply with verdict.
- Prefer library assets and the building tools; stand pieces on what they belong on (on_top_of).
- Build anything with more than one piece in a single batch call, steps in order from the bottom up.
- When you build a new reusable component the library lacks, call propose_asset with a name in the library's style, a catalog and attachment notes; the user names and saves it in Blender.
- Use run_python only when no tool can do it; keep scripts short and print what they made.
- Use viewport_image only when the user asks to look or a result is uncertain."""

READS = ("scene_info", "list_assets", "viewport_image", "propose_asset") # (tools that never change the scene)

_server = None
_token = ""
client = "Codex"  # Default until an MCP host identifies itself.


def running() -> bool:
	return _server is not None


def port() -> int:
	return _server.server_address[1] if _server is not None else 0


def rules() -> str:
	"""Paintdrop's rules with the project's (name, grid, palette, conventions)."""
	settings = profile.current()
	palette = ", ".join("%s (%s)" % (key, entry[0]) for key, entry in sorted(settings["materials"].items()))
	text = RULES + "\n\nThe project: %s. A grid tile is %g units; footprints are whole tiles.\nPalette (material keys): %s\n" % (settings["name"], settings["tile"], palette)
	conventions = profile.conventions()
	return text + ("\nThe project's conventions:\n" + conventions + "\n" if conventions else "")


def _context() -> str:
	found = library.assets()
	catalogue = "\n".join("- %s [%s/%s]: %s" % (a["name"], a["family"], a["catalog"], a["notes"]) for a in found) or "(none yet)"
	return "%s\nAsset library (%s):\n%s\n\n%s" % (rules(), library.folder(), catalogue, tools.scene_summary())


def _info() -> dict:
	defs = [{"name": t["name"], "description": t["description"], "inputSchema": t["input_schema"]} for t in tools.definitions()]
	defs.append({"name": "paintdrop_context", "description": "Paintdrop's modelling rules, the project's conventions and palette, the asset library and the scene as it stands. Read it first, once per conversation.",
		"inputSchema": {"type": "object", "properties": {"compact": {"type":"boolean"}}, "required": []}})
	return {"tools": defs}


def _push_undo(name):
	# A manual push while a paint stroke owns Blender's undo stack can
	# break native undo finalization. Never push in paint or sculpt modes.
	if bpy.context.mode in ("OBJECT", "EDIT_MESH") and not session.stroke_pending():
		bpy.ops.ed.undo_push(message="Paintdrop: " + name)


def _run(name: str, data: dict):
	before = after.revision
	if name == "paintdrop_context":
		if data.get("compact"):
			obj = bpy.context.active_object
			marks = getattr(bpy.context.scene, "pd_marks", ())
			return "Paintdrop 0.2.9 | %s | %s | %s | %s" % (profile.current()["name"], bpy.context.mode, obj.name if obj else "no selection", profile.conventions()[:400]) + (" | marks=%d" % len(marks) if marks else "")
		return _context()
	if name in READS or name == "paintdrop": # (live.py raises its own signal when a job lands)
		result = tools.run(name, data)
	else:
		with after.watch(data.get("code", "") if name == "run_python" else "") as call:
			result = tools.run(name, data)
			call.failed = name == "run_python" and isinstance(result, str) and result.startswith("Error:")
	if name == "paintdrop" and str(data.get("job")).startswith("wd-"):
		return result
	if name=="paintdrop" and data.get('action')=='status' and str(data.get('job','')).startswith('ls-'):
		if before==after.revision:
			return result
	elif name == "paintdrop" and data.get("action") not in ("apply","preview","repair","rollback","live","sculpt_patch","sculpt_note"):
		return result
	del session.log[:-60]
	session.log.append(("mcp", "%s: %s" % (name, result.get("note", "picture") if isinstance(result, dict) else str(result).splitlines()[0][:120])))
	if name == "paintdrop" and json.loads(result).get("state") not in ("applied","reverted") and data.get("action")!="preview":
		return result
	if before == after.revision or name in READS:
		return result
	try:
		_push_undo(name)
	except Exception:
		pass
	return result


def _dispatch(request):
	global client
	# Display only known host names, never arbitrary client-provided text.
	if request.get("client") in ("Codex", "Claude Code"):
		client = request["client"]
	if request.get("method") == "info":
		return _info()
	if request.get("method") == "window":
		return bpy.data.filepath or "<unsaved>"
	return _run(request.get("tool", ""), request.get("input") or {})


class _Handler(socketserver.StreamRequestHandler):
	def handle(self):
		for line in self.rfile:
			try:
				request = json.loads(line)
			except ValueError:
				break
			if request.get("token") != _token:
				reply = {"ok": False, "result": "Wrong bridge token: reconnect Paintdrop in Blender."}
			else:
				info = request.get("method") == "info"
				name = "info" if info else request.get("tool", "")
				result, failed = session.on_main_thread(name, lambda req=request: _dispatch(req), timeout=30 if info else 300)
				# Hold just this socket, never the Blender thread, for the compact batch response.
				data = request.get('input') or {}
				if name=='paintdrop' and (data.get('action')=='live' or str(data.get('job','')).startswith('ls-')):
					limit = time.monotonic()+min(15,max(0,float(data.get('wait_ms',3500))/1000))
					while not failed and time.monotonic()<limit:
						task = json.loads(result)
						if task.get('state')!='running':
							break
						check = dict(action='status',job=task['job'],detail=bool(data.get('detail')))
						value,err = session.on_main_thread(name,lambda: _run(name,check),timeout=max(.01,limit-time.monotonic()))
						if err:
							break
						result = value
				reply = {"ok": not failed, "result": result}
			self.wfile.write((json.dumps(reply) + "\n").encode("utf-8"))
			self.wfile.flush()


class _Server(socketserver.ThreadingMixIn, socketserver.TCPServer):
	daemon_threads = True
	allow_reuse_address = True


def start() -> int:
	global _server, _token
	if _server is not None:
		return port()
	_token = secrets.token_hex(16)
	_server = _Server(("127.0.0.1", 0), _Handler)
	threading.Thread(target=_server.serve_forever, daemon=True).start()
	INFO_FILE.parent.mkdir(parents=True, exist_ok=True)
	payload = json.dumps({"port": port(), "token": _token})
	(INFO_FILE.parent / ("window-%d.json" % port())).write_text(payload,encoding="utf-8")
	INFO_FILE.write_text(payload, encoding="utf-8")
	session.log.append(("paintdrop", "Paintdrop is ready on port %d." % port()))
	return port()


def stop() -> None:
	global _server
	if _server is None:
		return
	address = INFO_FILE.parent / ("window-%d.json" % port())
	address.unlink(missing_ok=True)
	_server.shutdown()
	_server.server_close()
	_server = None
	try:
		if json.loads(INFO_FILE.read_text(encoding="utf-8")).get("token")==_token:
			next_file = next(INFO_FILE.parent.glob("window-*.json"),None)
			if next_file:
				INFO_FILE.write_bytes(next_file.read_bytes())
			else:
				INFO_FILE.unlink()
	except (OSError, ValueError):
		pass
	session.log.append(("paintdrop", "Disconnected from %s." % client))
