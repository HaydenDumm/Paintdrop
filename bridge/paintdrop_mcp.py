"""Local Paintdrop MCP server for Codex and Claude Code (standard library only).

Register the server once with the command for your client.

  codex mcp add paintdrop -- python C:\\path\\to\\Paintdrop\\bridge\\paintdrop_mcp.py
  claude mcp add --transport stdio --scope user paintdrop -- python C:\\path\\to\\Paintdrop\\bridge\\paintdrop_mcp.py

It speaks MCP's JSON-RPC over stdin/stdout. The bridge's address and token are
in ~/.paintdrop/bridge.json, written by Paintdrop when it connects.
"""
import json
import os
import socket
import time
import sys
from pathlib import Path

HOME = Path(os.environ.get("PAINTDROP_HOME") or Path.home() / ".paintdrop") # (PAINTDROP_HOME: for tests)
INFO_FILE = HOME / "bridge.json"
CACHE_FILE = HOME / "tools_cache.json"
VERSION = "0.2.9"
_client = None

INSTRUCTIONS = """Paintdrop lets you model in the user's open Blender scene, live: they watch every change in the viewport.
Use paintdrop_context compact=true once. Batch local modeling with paintdrop action=live and design.steps. Use confirmed=true for directly requested edits. Preview uncertain changes and apply with job and confirmed=true. Leave artist edits intact.
Build with the tools (prefer library assets and the building tools; run_python only when nothing fits), act at once, and put anything with more than one piece in one batch call.
Look with paintdrop action=picture (design.parts, angles or center+size): it needs no camera and leaves the user's view alone. viewport_image shows only what the user sees. Use pictures when the user asks to look or a result is uncertain.
Characters: treat a generated mesh as a draft. On Paintdrop 0.2.8+ inspect sculpt_review views, use sculpt_preview for bounded corrections, inspect proof before applying with design.verdict, then check again. Use sculpt_rules for fields. Without vision leave it awaiting review. Use action=check after a change, compare against the reference sheet, recipe once and then rebuild instead of long scripts, bring_back for a single part.
When you make a new reusable component, call propose_asset so the user can name and save it.
If a call says Blender isn't connected, ask the user to open Blender's Paintdrop tab and click the Connect button."""

NOT_CONNECTED = "Blender isn't connected. In Blender, open the Paintdrop tab (N panel) and click the Connect button, then try again."

STATUS_TOOL = {"name": "paintdrop_context", "description": "Paintdrop's rules, the project's conventions, the asset library and the scene (Blender must be connected).",
	"inputSchema": {"type": "object", "properties": {}, "required": []}}


_selected = None


def _ask(request: dict, timeout: float = 320.0, address=None) -> dict:
	"""One request to Paintdrop in Blender, or None when it isn't connected."""
	try:
		info = address or _selected or json.loads(INFO_FILE.read_text(encoding="utf-8"))
	except (OSError, ValueError):
		return None
	request = dict(request, token=info.get("token", ""), client=_client)
	try:
		with socket.create_connection(("127.0.0.1", int(info["port"])), timeout=timeout) as connection:
			connection.sendall((json.dumps(request) + "\n").encode("utf-8"))
			reply = b""
			while not reply.endswith(b"\n"):
				chunk = connection.recv(1 << 20)
				if not chunk:
					break
				reply += chunk
		return json.loads(reply.decode("utf-8"))
	except (OSError, ValueError, KeyError):
		return None


def _catalogue() -> list:
	reply = _ask({"method": "info"}, timeout=40.0)
	if reply and reply.get("ok"):
		tools = reply["result"]["tools"]
		try:
			HOME.mkdir(parents=True, exist_ok=True)
			CACHE_FILE.write_text(json.dumps(tools), encoding="utf-8")
		except OSError:
			pass
		return tools
	try:
		return json.loads(CACHE_FILE.read_text(encoding="utf-8")) # (the last list Blender gave)
	except (OSError, ValueError):
		return [STATUS_TOOL]


def _tools() -> list:
	tools = _catalogue()
	if '--quick' in sys.argv[1:] and any(t['name']=='paintdrop' and 'quick' in t['inputSchema']['properties']['action'].get('enum',[]) for t in tools):
		# Keep the same wire protocol. A small envelope carries uncommon fields.
		return [dict(name='paintdrop_context',description='Brief scene context once.',inputSchema={'type':'object','properties':{'compact':{'type':'boolean'}}}),
		        dict(name='paintdrop',description='0.2.9 sculpt_review object -> sculpt_preview job + design.findings and steps -> inspect proof -> apply job, confirmed and design.verdict. sculpt_rules for schema. portrait design.steps [{op}] in one call: marks, match, ear, jaw, lids, eyes_check, mirror, mirror_copy, layers, sync(source,target), clearance, hair_crown(empty head), hair_layers(locks,forks,fit,tuck), hair_place, hair_set, hair_drape, hair_freeze, hair_bake, hair_list, hair_check, hair_depth, hair_shape, hair_group, hair_temple, hair_settle, hair_save, hair_versions, hair_compare, hair_restore, hair_bald, hair_cover, hair_paint(pictures or palette,shine,iridescence), hair_game(file,budget), layers_check, layers_share, lash_brow, scene_tidy(detail for IDs, remove + backup separately); head, protect="front", amount beside steps; then apply + job + confirmed. live design.steps [{op,object?,region?}]: inspect, polish, move(offset), scale(factor), material, translate, validate. confirmed=true commits. edit region=goal previews, apply edit + since + confirmed. quality, quick, palette, marks, studio. Portrait with design.head: face_check, hair_fit, hair_root, mouth, face_match, improve, contact, game_export, brief, lesson, then apply with job + confirmed only. Workshop in design: picture, compare(sheet), check, bring_back(parts), recipe, rebuild, armor, slim. Wardrobe: skin_link, poke, apply_parts, export_persona, review_sheet, garment_kit, accessory_kit, share_item, colour_match, model_versions. Extras in params.',
		             inputSchema={'type':'object','required':['action'],'properties':{
		                 k:{'type':v} for k,v in dict(action='string',object='string',region='string',design='object',
		                 since='string',confirmed='boolean',params='object',job='string',wait_ms='integer').items()}})]
	if '--sculpt' in sys.argv[1:]:
		tools = [t for t in tools if t["name"] in ("paintdrop", "paintdrop_context", "viewport_image", "scene_info")]
	return tools


def _call(name: str, arguments: dict) -> dict:
	global _selected
	data = dict(arguments or {})
	if '--quick' in sys.argv[1:]:
		if name=='paintdrop':
			extra=data.pop('params',{})
			if not isinstance(extra,dict) or set(extra)&{'confirmed','action','object','since'}:
				return {'content':[{'type':'text','text':'Keep action, object, confirmed and since at top level'}],'isError':True}
			data={**extra,**data}
			if data.get('action')=='status' and not data.get('detail'):
				data.setdefault('brief',True)
		elif name=='paintdrop_context':
			data.setdefault('compact',True)
	if name=="paintdrop" and data.get("action") in ("windows","select_window"):
		windows = []
		for path in HOME.glob("window-*.json"):
			try:
				address=json.loads(path.read_text(encoding="utf-8"))
			except (OSError,ValueError):
				continue
			reply=_ask({"method":"window"},timeout=2,address=address)
			if reply and reply.get("ok"):
				windows.append((address,reply["result"]))
		if data["action"]=="select_window":
			match=next((a for a,f in windows if a["port"]==data.get("window")),None)
			if not match:
				return {"content":[{"type":"text","text":"Window unavailable"}],"isError":True}
			_selected=match
		rows=[dict(window=a["port"],file=f,selected=a==_selected) for a,f in windows]
		return {"content":[{"type":"text","text":json.dumps(rows)}],"isError":False}
	batch = data.get('action')=='live' or str(data.get('job','')).startswith('ls-')
	wait = min(15000, max(0,int(data.pop("wait_ms",0)))) if name=="paintdrop" and not batch else 0
	reply = _ask({"method": "call", "tool": name, "input": data})
	# Only the client waits. The main thread handles other users between polls.
	if wait and data.get("action") in ("status","polish","texture","apply","face_grid","face_measure","face_fit","face_eyes","replace","audit","pose_check","rig_copy","studio","game_copy","silhouette","hair","refit","garment",
	                                       "face_check","contact","hair_fit","hair_root","mouth","face_match","game_export","improve"):
		until = time.monotonic()+wait/1000.
		delay = .1
		while reply and reply.get("ok") and until>time.monotonic():
			if isinstance(reply["result"],dict):break
			task = json.loads(reply["result"])
			if task.get("state") not in ("running","rebasing"):
				break
			time.sleep(max(0.,min(delay,until-time.monotonic())))
			delay = min(.6,delay*1.6)
			check = _ask({"method":"call","tool":name,"input":{"action":"status","job":task["job"],"brief":'--quick' in sys.argv[1:] and not data.get('detail'),"detail":bool(data.get("detail"))}},
			             timeout=max(.2,until-time.monotonic()))
			if not check:
				break
			reply = check
	if reply is None:
		return {"content": [{"type": "text", "text": NOT_CONNECTED}], "isError": True}
	result = reply.get("result")
	if isinstance(result, dict) and result.get("type") == "image":
		content = [{"type": "image", "data": result["data"], "mimeType": result.get("media_type", "image/png")},
			{"type": "text", "text": result.get("note", "")}]
	else:
		if '--quick' in sys.argv[1:] and isinstance(result,str) and result[:1] in ('{','['):
			try:
				result=json.dumps(json.loads(result),separators=(',',':'),ensure_ascii=False)
			except ValueError:
				pass
		content = [{"type": "text", "text": str(result)}]
	return {"content": content, "isError": not reply.get("ok", False)}


def _send(message: dict) -> None:
	sys.stdout.buffer.write((json.dumps(message) + "\n").encode("utf-8"))
	sys.stdout.buffer.flush()


def main() -> None:
	global _client
	for line in sys.stdin.buffer:
		try:
			message = json.loads(line)
		except ValueError:
			continue
		method, ident = message.get("method"), message.get("id")
		if ident is None: # (a notification: nothing to answer)
			continue
		params = message.get("params") or {}
		try:
			if method == "initialize":
				host = str((params.get("clientInfo") or {}).get("name", "")).lower()
				_client = "Claude Code" if "claude" in host else "Codex" if "codex" in host else None
				result = {"protocolVersion": params.get("protocolVersion", "2025-06-18"), "capabilities": {"tools": {}},
					"serverInfo": {"name": "paintdrop", "version": VERSION},
					"instructions": ("Use paintdrop_context once. Batch local edits via live design.steps. Small edits use edit region=goal then edit confirmed=true since=token. Other goals use quick. "
					                 "Preview design.task, then repeat with confirmed=true and returned since. Refresh stale previews. "
					                 "Faces and hair: face_check measures, improve repairs the worst fault, then apply job confirmed=true without repeating the design. "
					                 "Visually review new builds before accepting. action=picture shows any side, check finds faults, rebuild runs a saved recipe. Use status for workers and save copies before eviction.") if '--quick' in sys.argv[1:] else INSTRUCTIONS}
			elif method == "tools/list":
				result = {"tools": _tools()}
			elif method == "tools/call":
				result = _call(params.get("name", ""), params.get("arguments") or {})
			elif method == "ping":
				result = {}
			else:
				_send({"jsonrpc": "2.0", "id": ident, "error": {"code": -32601, "message": "Method not found: %s" % method}})
				continue
			_send({"jsonrpc": "2.0", "id": ident, "result": result})
		except Exception as error: # (one bad request must not stop the server)
			_send({"jsonrpc": "2.0", "id": ident, "error": {"code": -32603, "message": str(error)}})


if __name__ == "__main__":
	main()
