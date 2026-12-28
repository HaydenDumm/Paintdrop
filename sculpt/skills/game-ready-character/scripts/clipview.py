"""Near-surface orthographic inspection windows for the contact report."""
import numpy as np
from mathutils.bvhtree import BVHTree

from lettering import write


INK = (.92, .94, .97)
GOLD = (.99, .66, .22)
BLUE = (.18, .78, .91)


def detail(row, geometry, width=288, height=202):
    """Show only the pair and the neighbourhood, with a depth test between them."""
    aim = np.asarray(row['point_m'])
    eye = np.asarray(row['normal'])
    eye /= max(np.linalg.norm(eye), .001)
    across = np.cross([0., 0., 1.], eye)
    if np.linalg.norm(across) < .1:
        across = np.cross([0., 1., 0.], eye)
    across /= max(np.linalg.norm(across), .001)
    up = np.cross(eye, across)
    scale = max(.065, row['depth_mm']*.005)
    depth = max(.026, row['depth_mm']*.0014)
    u = (np.arange(width)-width/2)*scale/width
    v = (height/2-np.arange(height))*scale/width
    origins = aim+eye*depth+across*u[None, :, None]+up*v[:, None, None]
    origins = origins.reshape(-1, 3).tolist()
    axis = (-eye).tolist()
    image = np.full((height*width, 3), (.102, .125, .16), np.float32)
    distance = np.full(len(image), np.inf)
    for name, color in zip(row['pair'], [GOLD, BLUE]):
        X, T = geometry[name]
        tree = BVHTree.FromPolygons(X.tolist(), T.tolist(), all_triangles=True)
        hits = [tree.ray_cast(p, axis, depth+scale*.68) for p in origins]
        ids = [i for i, h in enumerate(hits) if h[0] is not None and h[-1] < distance[i]]
        if not ids:
            continue
        d = np.array([hits[i][-1] for i in ids])
        n = np.array([hits[i][1][:] for i in ids])
        shade = (.5+.46*(n @ (.75*eye+.44*up-.22*across))).clip(.27, 1.)
        shade *= np.clip(1.-(d-depth)/scale, .62, 1.1)
        image[ids] = shade[:, None]*color
        distance[ids] = d
    image = image.reshape(height, width, 3)
    # Broken ring leaves the contact itself unobscured.
    a, b = np.ogrid[-height//2:height-height//2, -width//2:width-width//2]
    ring = np.abs(np.hypot(a, b)-11)<1.2
    image[ring & (np.abs(b)>2) & (np.abs(a)>2)] = INK
    return image


def preview(highlights, states, path):
    from kit import save
    count = len(highlights)
    columns = min(3, max(1, count))
    rows = max(1, (count+columns-1)//columns)
    h, w = 270, 300
    canvas = np.full((rows*h+42, columns*w, 3), (.045, .057, .08), np.float32)
    write(canvas, 'CONTACTS' if count else 'NO CLIPS DETECTED', 8, 10, INK)
    for i, row in enumerate(highlights):
        x, y = i%columns*w, i//columns*h+36
        write(canvas, f"{i+1} {row['pose']}  {row['depth_mm']:.1f} MM", x+6, y, INK)
        canvas[y+22:y+224, x+6:x+294] = detail(row, states[row['pose']])
        for j, label in enumerate(row['pair']):
            write(canvas, label[:23], x+7, y+229+18*j, [GOLD, BLUE][j])
    save(canvas[::-1], str(path))
