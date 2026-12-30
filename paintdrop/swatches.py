# "reference_palette": a numbered colour board beside a reference picture, so the
# artist can say "make the trousers colour 3". Each row is one colour with every
# item that uses it ("Hair, trousers"), sampled where the client points, or, without
# parts, one of the picture's main colours: its shadow, main and light tone. The board is an image empty like the
# reference itself: it shows in every shading mode, never renders as geometry and
# is never exported. Its colours are kept on the empty as data ("paintdrop_colours"),
# so "colour 3" can be read back later.
import json
import math

import bpy
import numpy as np
from mathutils import Matrix

PREFIX = "Palette | "
ROW, WIDE, PAD, FULL = 150, 600, 24, 10 # the board in pixels; rows that make it as tall as the picture
HEAD = 104
BACK, INK, SOFT = (.115, .115, .125), (.93, .93, .94), (.64, .64, .67)


def to_hex(colour) -> str:
	return "#%02X%02X%02X" % tuple(int(round(max(0.0, min(1.0, float(c))) * 255)) for c in colour[:3])


def lab(rgb: np.ndarray) -> np.ndarray:
	"""sRGB (0..1) to CIE Lab, where distances are close to what an eye sees."""
	rgb = np.asarray(rgb, float)
	lin = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
	xyz = lin @ np.array([[.4124, .2126, .0193], [.3576, .7152, .1192], [.1805, .0722, .9505]]) / np.array([.9505, 1.0, 1.089])
	f = np.where(xyz > .008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
	return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def describe(colour) -> str:
	"""Plain words for a colour: "dark muted blue"."""
	light, a, b = lab(np.array(colour[:3]))
	chroma, hue = math.hypot(a, b), math.degrees(math.atan2(b, a)) % 360
	if chroma < 7:
		return "black" if light < 14 else "dark grey" if light < 38 else "grey" if light < 68 else "light grey" if light < 90 else "white"
	names = ((18, "pink red"), (42, "red"), (62, "orange"), (84, "gold"), (108, "yellow"), (165, "green"), (215, "teal"), (258, "sky blue"),
		(310, "blue"), (326, "purple"), (348, "magenta"), (361, "pink red"))
	name = next(n for limit, n in names if hue < limit)
	warm = hue < 84 or hue > 340
	if warm and light < 52 and chroma < (45 if 50 <= hue < 84 else 32 if hue < 84 else 14):
		name = "brown" # (leather and wood, whose hue alone would read as red or orange)
	elif warm and light >= 62 and chroma < 38:
		name = "cream" if light > 84 and hue > 50 else "off-white" if chroma < 14 else "tan"
	tone = "very dark " if light < 14 else "dark " if light < 32 else "light " if light > 74 and name not in ("cream", "tan", "off-white") else ""
	return tone + ("muted " if chroma < 24 and name not in ("cream", "tan", "brown", "off-white") else "bright " if chroma > 62 else "") + name


def pixels(image) -> np.ndarray:
	"""Rows from the top, sRGB, with alpha."""
	wide, high = image.size
	if not wide or not high:
		raise ValueError("The reference picture has no pixels (is its file missing?)")
	data = np.empty(wide * high * 4, np.float32)
	image.pixels.foreach_get(data)
	return data.reshape(high, wide, 4)[::-1]


def subject(data: np.ndarray) -> np.ndarray:
	"""Which pixels are the drawing, not its plain backdrop (or transparent)."""
	mask = data[..., 3] > .5
	edge = np.concatenate([data[:4].reshape(-1, 4), data[:, :4].reshape(-1, 4), data[:, -4:].reshape(-1, 4)])
	edge = edge[edge[:, 3] > .5]
	if len(edge):
		backdrop = np.median(edge[:, :3], 0)
		distance = np.linalg.norm(lab(edge[:, :3]) - lab(backdrop), axis=1)
		if np.mean(distance < 9) > .55: # (a plain backdrop, not a scene)
			mask &= np.linalg.norm(lab(data[..., :3]) - lab(backdrop), axis=2) > 9
	return mask


def items_of(part: dict) -> list:
	"""The things a colour is for: `items`, or one `name`."""
	found = part.get("items") or part.get("name") or []
	found = [found] if isinstance(found, str) else list(found)
	return [str(i).strip() for i in found if str(i).strip()]


def label(row: dict) -> str:
	return ", ".join(row.get("items") or []) or row["words"].capitalize()


def from_hex(text: str) -> np.ndarray:
	text = str(text).strip().lstrip("#")
	if len(text) != 6 or any(c not in "0123456789abcdefABCDEF" for c in text):
		raise ValueError("%r is not a colour like #5C443F" % text)
	return np.array([int(text[i:i + 2], 16) / 255 for i in (0, 2, 4)])


def agreed(colour, found=None) -> list:
	"""Shadow, main and light tone for a colour the artist decided, spread as in the picture if it was sampled."""
	main = from_hex(colour)
	if found is None:
		return [main * .66, main, main + (1 - main) * .22]
	ratio = lambda tone: np.clip((np.asarray(tone) + .02) / (np.asarray(found[1]) + .02), .45, 1.8)
	return [np.clip(main * np.mean(ratio(found[0])), 0, 1), main, np.clip(main * np.mean(ratio(found[2])), 0, 1)]


def tones(sample: np.ndarray) -> list:
	"""Shadow, main and light tone of one material's pixels."""
	order = sample[np.argsort(sample @ np.array([.2126, .7152, .0722]))]
	n = len(order)
	part = lambda a, b: np.median(order[int(n * a):max(int(n * a) + 1, int(n * b))], 0)
	return [part(.02, .22), part(.35, .65), part(.80, .98)]


def sampled(data: np.ndarray, parts: list) -> list:
	"""One row per colour: {items, at: [u, v] or a list of them, radius, hex}. u and v from the picture's top left, 0..1."""
	high, wide = data.shape[:2]
	yy, xx = np.mgrid[0:high, 0:wide]
	drawn = subject(data)
	rows = []
	for part in parts:
		names = items_of(part)
		if not names:
			raise ValueError("Every colour needs its items, e.g. [\"Hair\", \"Trousers\"]")
		if not part.get("at"):
			if not part.get("hex"):
				raise ValueError("%s: give `at` (where to sample) or `hex` (a colour already decided)" % names[0])
			rows.append({"items": names, "tones": agreed(part["hex"]), "at": []})
			continue
		spots = part["at"]
		spots = spots if isinstance(spots[0], (list, tuple)) else [spots]
		radius = max(1.5, float(part.get("radius", .012)) * high)
		mask = np.zeros((high, wide), bool)
		for u, v in spots:
			if not (0 <= u <= 1 and 0 <= v <= 1):
				raise ValueError("%s: at must be fractions of the picture, 0 to 1" % names[0])
			mask |= (xx - u * wide) ** 2 + (yy - v * high) ** 2 <= radius ** 2
		mask &= data[..., 3] > .5
		if (mask & drawn).sum() >= max(4, mask.sum() * .25): # (never the backdrop, unless the part really has its colour)
			mask &= drawn
		if mask.sum() < 4:
			raise ValueError("%s: nothing to sample there" % names[0])
		found = data[mask][:, :3]
		# ink lines, stitches and a neighbour's edge are not the material
		middle = np.median(lab(found), 0)
		away = np.linalg.norm((lab(found) - middle) * np.array([.45, 1, 1]), axis=1)
		found = found[away <= max(6.0, np.percentile(away, 80))]
		seen = tones(found)
		rows.append({"items": names, "tones": agreed(part["hex"], seen) if part.get("hex") else seen, "at": [list(s) for s in spots]})
	return rows


def clustered(data: np.ndarray, count: int) -> list:
	"""The picture's main colours, most used first, when no parts are named."""
	mask = subject(data)
	points = data[mask][:, :3]
	if len(points) < 50:
		points = data[data[..., 3] > .5][:, :3]
	if len(points) < 4:
		raise ValueError("The reference picture is empty")
	pick = points[np.random.default_rng(1).permutation(len(points))[:9000]]
	seen = lab(pick) * np.array([.6, 1, 1]) # (light and shadow of one cloth belong together)
	centres = [seen[0]]
	for _ in range(min(count * 2, len(seen)) - 1): # spread the starts, or small accents are lost
		gap = np.min([np.sum((seen - c) ** 2, 1) for c in centres], 0)
		centres.append(seen[int(np.argmax(gap * (gap < np.percentile(gap, 99.7))))])
	centres = np.array(centres)
	for _ in range(14):
		own = np.argmin(((seen[:, None] - centres[None]) ** 2).sum(2), 1)
		centres = np.array([seen[own == k].mean(0) if np.any(own == k) else centres[k] for k in range(len(centres))])
	own = np.argmin(((seen[:, None] - centres[None]) ** 2).sum(2), 1)
	groups = [pick[own == k] for k in range(len(centres)) if np.sum(own == k) >= max(3, len(pick) * .004)]
	scale = np.array([.6, 1, 1])
	while len(groups) > 1: # join the nearest two until few enough, and never list twins
		mid = np.array([np.median(lab(g) * scale, 0) for g in groups])
		gap = np.linalg.norm(mid[:, None] - mid[None], axis=2) + np.eye(len(mid)) * 1e6
		i, j = np.unravel_index(np.argmin(gap), gap.shape)
		if len(groups) <= count and gap[i, j] > 8:
			break
		groups[i] = np.concatenate([groups[i], groups[j]])
		del groups[j]
	groups.sort(key=len, reverse=True)
	return [{"items": [], "tones": tones(g), "share": len(g) / len(pick)} for g in groups]


# ---- drawing the board ----

_glyphs = {}


def _shape(text: str, size: float) -> tuple:
	"""A text's corners and triangles, from Blender's own font (works without a window)."""
	if text not in _glyphs:
		curve = bpy.data.curves.new("paintdrop_text", "FONT")
		obj = bpy.data.objects.new("paintdrop_text", curve)
		try:
			curve.body, curve.size, curve.resolution_u = text, 1.0, 3
			mesh = obj.to_mesh()
			mesh.calc_loop_triangles()
			_glyphs[text] = (np.array([v.co[:2] for v in mesh.vertices]).reshape(-1, 2), np.array([t.vertices[:] for t in mesh.loop_triangles], int).reshape(-1, 3))
			obj.to_mesh_clear()
		finally:
			bpy.data.objects.remove(obj)
			bpy.data.curves.remove(curve)
	corners, triangles = _glyphs[text]
	return corners * size, triangles


def _width(text: str, size: float) -> float:
	corners, _ = _shape(text, size)
	return float(corners[:, 0].max()) if len(corners) else 0.0


def _wrap(items: list, size: float, limit: float) -> list:
	"""Items in lines no wider than limit, never broken inside an item."""
	lines = [""]
	for index, item in enumerate(items):
		piece = item + ("," if index < len(items) - 1 else "")
		if lines[-1] and _width(lines[-1] + " " + piece, size) > limit:
			lines.append(piece)
		else:
			lines[-1] = (lines[-1] + " " + piece).strip()
	return lines


def _write(canvas: np.ndarray, text: str, left: float, base: float, size: float, colour, limit: float = 0) -> None:
	corners, triangles = _shape(text, size)
	corners = corners.copy()
	if not len(triangles):
		return
	if limit and corners[:, 0].max() > limit:
		corners[:, 0] *= limit / corners[:, 0].max()
	fine = 4 # (samples per pixel each way)
	x, y = (corners[:, 0] + left) * fine, (base - corners[:, 1]) * fine
	x0, y0 = int(x.min() // fine), int(y.min() // fine)
	wide, high = int(x.max() // fine) - x0 + 2, int(y.max() // fine) - y0 + 2
	cover = np.zeros((high * fine, wide * fine), bool)
	x, y = x - x0 * fine - .5, y - y0 * fine - .5
	for a, b, c in triangles:
		px, py = x[[a, b, c]], y[[a, b, c]]
		area = (px[1] - px[0]) * (py[2] - py[0]) - (px[2] - px[0]) * (py[1] - py[0])
		if abs(area) < 1e-9:
			continue
		u0, u1 = max(0, math.ceil(px.min())), min(cover.shape[1] - 1, math.floor(px.max()))
		v0, v1 = max(0, math.ceil(py.min())), min(cover.shape[0] - 1, math.floor(py.max()))
		if u1 < u0 or v1 < v0:
			continue
		gx, gy = np.meshgrid(np.arange(u0, u1 + 1), np.arange(v0, v1 + 1))
		s = ((gx - px[0]) * (py[2] - py[0]) - (px[2] - px[0]) * (gy - py[0])) / area
		t = ((px[1] - px[0]) * (gy - py[0]) - (gx - px[0]) * (py[1] - py[0])) / area
		cover[v0:v1 + 1, u0:u1 + 1] |= (s >= -1e-6) & (t >= -1e-6) & (s + t <= 1 + 1e-6)
	alpha = cover.reshape(high, fine, wide, fine).mean((1, 3))
	top, first = max(0, y0), max(0, x0)
	bottom, last = min(canvas.shape[0], y0 + high), min(canvas.shape[1], x0 + wide)
	if bottom <= top or last <= first:
		return
	alpha = alpha[top - y0:bottom - y0, first - x0:last - x0, None]
	canvas[top:bottom, first:last] = canvas[top:bottom, first:last] * (1 - alpha) + np.array(colour) * alpha


def _tile(canvas, x0, y0, x1, y1, colour, round_=(1, 1, 1, 1), radius=16):
	"""A filled box; round_ says which corners are rounded (top left, top right, bottom left, bottom right)."""
	yy, xx = np.mgrid[y0:y1, x0:x1] + .5
	alpha = np.ones(xx.shape)
	for on, cx, cy, sx, sy in zip(round_, (x0 + radius, x1 - radius) * 2, (y0 + radius,) * 2 + (y1 - radius,) * 2, (-1, 1, -1, 1), (-1, -1, 1, 1)):
		if on:
			corner = ((xx - cx) * sx > 0) & ((yy - cy) * sy > 0)
			alpha = np.where(corner, np.clip(radius - np.hypot(xx - cx, yy - cy) + .5, 0, 1), alpha)
	alpha = alpha[..., None]
	canvas[y0:y1, x0:x1] = canvas[y0:y1, x0:x1] * (1 - alpha) + np.array(colour)[:3] * alpha


def draw(title: str, rows: list) -> np.ndarray:
	head = HEAD
	canvas = np.ones((head + ROW * len(rows) + PAD, WIDE, 3)) * np.array(BACK)
	_write(canvas, title, PAD, 68, 46, INK, WIDE - 2 * PAD)
	for index, row in enumerate(rows):
		top = head + index * ROW
		_write(canvas, str(index + 1), PAD - 6 + (0 if index > 8 else 14), top + 84, 52, INK)
		left, bottom = 96, top + ROW - 20
		shadow, main, light = row["tones"]
		_tile(canvas, left, top, left + 44, bottom, shadow, (1, 0, 1, 0))
		_tile(canvas, left + 44, top, left + 144, bottom, main, (0, 0, 0, 0))
		_tile(canvas, left + 144, top, left + 188, bottom, light, (0, 1, 0, 1))
		at, room = left + 210, WIDE - left - 210 - PAD
		names = row["items"] or [row["words"].capitalize()]
		for size, most in ((38, 1), (32, 2), (27, 3), (22, 4), (18, 5)): # (the more items, the smaller)
			lines = _wrap(names, size, room)
			if len(lines) <= most:
				break
		step = size * 1.16
		note = row["hex"] if len(lines) > 1 else row["words"] if row["items"] else "%d%% of the picture" % round(row.get("share", 0) * 100)
		block = step * len(lines) + (34 if len(lines) > 1 else 72)
		base = top + (ROW - 20 - block) / 2 + size * .80
		for number, line in enumerate(lines):
			_write(canvas, line, at, base + number * step, size, INK, room)
		base += (len(lines) - 1) * step + 36
		_write(canvas, note + ("  " + row["words"] if len(lines) > 1 else ""), at, base, 27 if len(lines) == 1 else 24, SOFT, room)
		if len(lines) == 1:
			_write(canvas, row["hex"], at, base + 36, 29, SOFT)
	return canvas


# ---- the tool ----

def _empty(name: str):
	obj = bpy.data.objects.get(name)
	if obj is None:
		raise ValueError("No object named %r" % name)
	if obj.type != "EMPTY" or obj.empty_display_type != "IMAGE" or not isinstance(obj.data, bpy.types.Image):
		raise ValueError("%s is not a reference picture (an image empty)" % name)
	return obj


def pictures() -> list:
	return [o for o in bpy.context.scene.objects if o.type == "EMPTY" and o.empty_display_type == "IMAGE" and isinstance(o.data, bpy.types.Image) and "paintdrop_colours" not in o]


def boards() -> list:
	return [o for o in bpy.context.scene.objects if "paintdrop_colours" in o]


def _size(obj) -> tuple:
	"""An image empty's width and height in its own space."""
	wide, high = obj.data.size
	return obj.empty_display_size * wide / max(wide, high), obj.empty_display_size * high / max(wide, high)


def stored(board) -> list:
	"""A board's rows as they were saved (boards from before items had one name each)."""
	rows = json.loads(board["paintdrop_colours"])
	for row in rows:
		row.setdefault("items", items_of(row))
		row["tones"] = [from_hex(row[k]) for k in ("shadow", "hex", "light")]
	return rows


def changed(rows: list, changes: list) -> list:
	"""The rows after the artist's words: an item moved to another colour, a colour decided, a colour added or dropped."""
	drop = set()
	count = len(rows)
	for change in changes:
		number = int(change.get("number", len(rows) + 1))
		if not 1 <= number <= len(rows) + 1:
			raise ValueError("There is no colour %d (the board has %d)" % (number, len(rows)))
		if number == len(rows) + 1:
			if not change.get("hex"):
				raise ValueError("A new colour needs `hex`")
			rows.append({"items": [], "tones": agreed(change["hex"]), "at": []})
		row = rows[number - 1]
		if change.get("hex"):
			row["tones"] = agreed(change["hex"], row["tones"])
		if change.get("remove"):
			drop.add(number - 1)
		if "items" in change:
			row["items"] = items_of(change)
		for item in items_of({"items": change.get("add", [])}):
			for other in rows: # (an item has one colour)
				other["items"] = [i for i in other["items"] if i.lower() != item.lower()]
			row["items"].append(item)
	# a colour whose last item moved away goes, colours nobody named stay
	return [r for i, r in enumerate(rows) if i not in drop and (r["items"] or r.get("share") or i >= count)]


def listing() -> str:
	lines = ["%s (beside %s): %s" % (b.name, b.get("paintdrop_reference", "?"), ", ".join("%d %s %s" % (i + 1, label(r), r["hex"])
		for i, r in enumerate(stored(b)))) for b in boards()]
	return "\n".join(lines) or "No colour boards yet. Reference pictures: " + (", ".join(o.name for o in pictures()) or "none in this scene")


def _place(picture, name: str, made, rows: list, side: str, title: str) -> None:
	"""The board beside one picture: a new empty, or the one it already has."""
	board = bpy.data.objects.get(name)
	fresh = board is None
	before = None if fresh else board.data
	board = board or bpy.data.objects.new(name, None)
	board.empty_display_type = "IMAGE"
	board.data = made
	if before is not None and before is not made and before.users == 0:
		bpy.data.images.remove(before)
	wide, high = made.size
	picture_wide, picture_high = _size(picture)
	tall = picture_high * high / max(high, HEAD + ROW * FULL + PAD)
	board.empty_display_size = tall * max(wide, high) / high
	board.empty_image_offset = (0.0, 0.0)
	for setting in ("empty_image_depth", "empty_image_side", "show_empty_image_perspective", "show_empty_image_orthographic", "show_empty_image_only_axis_aligned"):
		setattr(board, setting, getattr(picture, setting))
	if fresh or side: # (a board the artist has moved stays where they put it)
		gap, left = picture_wide * .04, picture.empty_image_offset[0] * picture_wide
		left = left - gap - tall * wide / high if side == "left" else left + picture_wide + gap
		top = (picture.empty_image_offset[1] + 1) * picture_high
		board.matrix_world = picture.matrix_world @ Matrix.Translation((left, top - tall, 0.0))
	board.hide_render, board.hide_select = True, picture.hide_select
	board["paintdrop_reference"] = picture.name
	board["paintdrop_colours"] = json.dumps([{"items": r["items"], "hex": r["hex"], "shadow": to_hex(r["tones"][0]), "light": to_hex(r["tones"][2]),
		"words": r["words"], "share": r.get("share", 0), "at": r.get("at", [])} for r in rows])
	board["paintdrop_title"] = title
	if fresh:
		for home in picture.users_collection or [bpy.context.scene.collection]:
			home.objects.link(board)


def build(data: dict) -> str:
	if not data.get("reference"):
		return listing()
	picture = _empty(data["reference"])
	if "paintdrop_colours" in picture:
		raise ValueError("That is a colour board already; name the reference picture")
	current = bpy.data.objects.get(PREFIX + picture.name)
	if data.get("change"):
		if current is None or "paintdrop_colours" not in current:
			raise ValueError("%s has no colour board to change yet" % picture.name)
		rows = changed(stored(current), data["change"])
		if not rows:
			raise ValueError("That would leave no colours")
		data = dict(data, title=data.get("title") or current.get("paintdrop_title"))
		# its other views show the same picture, so they change with it
		data["also"] = data.get("also") or [{"reference": b["paintdrop_reference"]} for b in boards() if b is not current and b.data is current.data]
	elif data.get("_matched_rows"):
		rows = data["_matched_rows"]
	else:
		image = pixels(picture.data)
		rows = sampled(image, data["parts"]) if data.get("parts") else clustered(image, max(3, min(int(data.get("count", 10)), 14)))
	for row in rows:
		row["hex"], row["words"] = to_hex(row["tones"][1]), describe(row["tones"][1])
	title = data.get("title") or picture.name.replace("Ref | ", "").split(" | ")[0]
	canvas = draw(title, rows)
	targets = [(picture, data.get("side"))]
	for other in data.get("also", []): # the same colours beside another view (the back sheet)
		targets.append((_empty(other["reference"]), other.get("side")))
	for target, _ in targets:
		taken = bpy.data.objects.get(PREFIX + target.name)
		if "paintdrop_colours" in target or (taken is not None and "paintdrop_colours" not in taken):
			raise ValueError("%s can't have a colour board" % target.name)
	high, wide = canvas.shape[:2]
	made = bpy.data.images.new(PREFIX + title, wide, high)
	made.pixels.foreach_set(np.dstack([canvas, np.ones((high, wide))])[::-1].astype(np.float32).ravel())
	made.update()
	made.pack()
	for target, side in targets:
		_place(target, PREFIX + target.name, made, rows, side, title)
	made.name = PREFIX + title
	return "%s%s: %s" % (PREFIX, title, ", ".join("%d %s %s (%s)" % (i + 1, label(r), r["hex"], r["words"]) for i, r in enumerate(rows)))
