import bpy, sys, numpy as np
import os
a = sys.argv[sys.argv.index('--') + 1:]
while len(a) > 3 and not a[1].isdigit(): a = a[1:] # run.sh puts the character and work folders first
out, cols, s = a[0], int(a[1]), int(a[2]); L = []
for f in a[3:]:
    crop = None
    if '@' in f: f, r = f.split('@'); crop = [int(k) for k in r.split(',')]
    i = bpy.data.images.load(os.path.abspath(f)); w, h = i.size; p = np.empty(w * h * 4, np.float32); i.pixels.foreach_get(p); p = p.reshape(h, w, 4)[::-1]
    if crop: x, y, cw, ch = crop; p = p[y:y + ch, x:x + cw]
    L.append(p[::s, ::s])
H = max(p.shape[0] for p in L); W = max(p.shape[1] for p in L); rows = -(-len(L) // cols); o = np.ones((rows * (H + 6), cols * (W + 6), 4), np.float32)
for k, p in enumerate(L): r, c = divmod(k, cols); o[r * (H + 6):r * (H + 6) + p.shape[0], c * (W + 6):c * (W + 6) + p.shape[1]] = p
i = bpy.data.images.new('o', o.shape[1], o.shape[0]); i.pixels.foreach_set(o[::-1].ravel()); i.filepath_raw = os.path.abspath(out); i.file_format = 'PNG'; i.save()
