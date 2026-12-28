"""The wide picture of the main README, from real results: pictures, dots, shape, finished model from two angles; below the same head four times.

    blender -b --factory-startup --python demo/make_picture.py -- <character folder> <work folder> [picture.png]

The character must have been through the whole chain (dots canvas ... rig)."""
import os, struct, sys, zlib
i = sys.argv.index('--') + 1; a = sys.argv[i:]; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.argv = sys.argv[:i] + a[:2] + ['show'] # the engine reads folder, work folder and step from here
sys.path.insert(0, os.path.join(ROOT, 'skills', 'game-ready-character', 'scripts')); sys.dont_write_bytecode = True
import dots
from kit import *
OUT = os.path.abspath(a[2]) if len(a) > 2 else os.path.join(ROOT, 'docs', 'demo.png'); WHITE = (1, 1, 1)
K, TOP, LOW = .62, -16, 1016; TALL = int((LOW - TOP) * K); WIDE = {'front': 224, 'side': 98} # whole figure: pixels per unit, rows, half a picture's width in units
BOX, HEAD = 164, 397 # head: units across, pixels
def figure(view, parts=(), dim=0.): c = dots.cv[view]; m = (c.x0 + c.x1) / 2 if view == 'side' else 0; return half(dots.crop(c, m - WIDE[view], TOP, m + WIDE[view], LOW, 2 * K, None, dim, parts, view))
def head(parts=(), dim=0.): return half(dots.crop(dots.cv['front'], -BOX / 2, -8, BOX / 2, BOX - 8, 2 * HEAD / BOX, None, dim, parts, 'front'))
def half(im): h, wd = im.shape[0] // 2, im.shape[1] // 2; return im[:h * 2, :wd * 2].reshape(h, 2, wd, 2, 4).mean((1, 3))
def white(im): t = im[..., 3:]; return np.concatenate([im[..., :3] * t + 1 - t, np.ones_like(t)], 2)
def model(turn): return white(shot((0, 0, (1000 - (TOP + LOW) / 2) * dots.S, turn, 4, TALL / K * dots.S, 250, TALL))) # no perspective, the scale of the pictures
def face(turn): return white(shot((0, 0, (1000 - BOX / 2 + 8) * dots.S, turn, 0, BOX * dots.S, HEAD, HEAD)))
def light():
    """The finished model with its own paint and normal map, softly lit."""
    sc = bpy.context.scene; r = sc.render; r.engine, r.film_transparent, sc.view_settings.view_transform, sc.eevee.taa_render_samples = 'BLENDER_EEVEE', True, 'Standard', 32; wo = sc.world or bpy.data.worlds.new('w'); sc.world = wo; wo.use_nodes = True; b = wo.node_tree.nodes['Background']; b.inputs[0].default_value, b.inputs[1].default_value = (1, 1, 1, 1), .62
    for turn, power in ((-35, 1.9), (145, .8)): l = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN')); sc.collection.objects.link(l); l.data.energy, l.data.angle, l.rotation_euler = power, .3, (math.radians(50), 0, math.radians(turn))
    if sc.camera is None: cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); sc.collection.objects.link(cam); sc.camera = cam; cam.data.type = 'ORTHO'
def small(path, colours=256):
    """The PNG again with a palette of its own, softly dithered: a third of the size."""
    im = read(path)[::-1, :, :3] * 255; h, wd = im.shape[:2]; bayer = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16 - .47; im = np.where((im < 254).any(2)[..., None], np.clip(im + np.tile(bayer, (h // 4 + 1, wd // 4 + 1))[:h, :wd, None] * 6, 0, 251), 255).round().astype(np.uint8); cell, inv, n = np.unique(im.reshape(-1, 3) >> 2, axis=0, return_inverse=True, return_counts=True); q = cell * 4. + 2; q[(cell == 63).all(1)] = 255
    rank = np.argsort(-n); C = q[rank[np.unique(np.linspace(0, len(rank) ** .5, colours).astype(int) ** 2 % len(rank))]]; near = lambda: np.concatenate([((b[:, None] - C) ** 2).sum(2).argmin(1) for b in np.array_split(q, 40)]); m = np.sqrt(n)[:, None]
    for _ in range(12): k = near(); s, t = np.zeros_like(C), np.zeros((len(C), 1)); np.add.at(s, k, q * m); np.add.at(t, k, m); C = np.where(t > 0, s / np.maximum(t, 1e-9), C)
    C[((C - 255) ** 2).sum(1).argmin()] = 255; rows = np.c_[np.zeros((h, 1), np.uint8), near()[inv.ravel()].reshape(h, wd).astype(np.uint8)]
    chunk = lambda t, d: struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d))
    open(path, 'wb').write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', wd, h, 8, 3, 0, 0, 0)) + chunk(b'PLTE', C.round().astype(np.uint8).tobytes()) + chunk(b'IDAT', zlib.compress(rows.tobytes(), 9)) + chunk(b'IEND', b''))

dots.write = lambda *k: None # outlines and dots without their numbers
top, low = [figure(v) for v in WIDE] + [figure(v, dots.parts, .3) for v in WIDE], [head(), head(dots.parts, .3)]
bpy.ops.wm.open_mainfile(filepath=os.path.join(CHAR, 'base.blend')); studio('clay', WHITE); top.append(model(25)); low.append(face(25))
bpy.ops.wm.open_mainfile(filepath=os.path.join(CHAR, 'out', os.path.basename(CHAR) + '.blend'))
for o in bpy.data.objects:
    if o.type == 'MESH' and o.data.shape_keys:
        for k in o.data.shape_keys.key_blocks[1:]: k.value = 0 # the resting face
light(); top += [model(25), model(155)]; low.append(face(25)); sheet([top, low], OUT, 4); small(OUT); log(f'{os.path.getsize(OUT) / 1e3:.0f} KB')
