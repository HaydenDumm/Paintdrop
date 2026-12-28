"""Isolated Blender worker. Only numeric snapshots cross the process boundary."""
import sys
import json
from pathlib import Path

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

root = Path(sys.argv[sys.argv.index('--') + 1])
sys.path.insert(0, str(Path(__file__).parent / 'sculpt' / 'engine'))
import kit
import brush


def smooth_mesh(data, options):
    v, f = data['v'].astype(float), data['f']
    edges = kit.edges(f)
    avg = kit.around(edges, len(v))
    center = options.get('center')
    weight = np.ones(len(v))
    if center is not None:
        distance = np.linalg.norm(v - center, axis=1)
        weight = brush.smooth(1 - distance / options['radius'])
    # Keep open borders and isolated vertices stationary.
    pairs = np.sort(np.vstack((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]])), axis=1)
    unique, counts = np.unique(pairs, axis=0, return_counts=True)
    weight[unique[counts != 2].ravel()] = 0
    weight[np.bincount(edges.ravel(), minlength=len(v)) == 0] = 0
    if 'mask' in data:
        weight *= 1 - data['mask']
    x = v.copy()
    for _ in range(3):
        # Two opposing passes retain broad curvature.
        for k in (.48, -.39):
            x += (avg(x) - x) * (weight * k)[:, None]
    delta = (x-v) * options['strength']
    def normals(p):
        a,b,c = p[f].transpose(1,0,2)
        return np.cross(b-a,c-a)
    def collisions(p):
        b = BVHTree.FromPolygons(p.tolist(), f.tolist(), all_triangles=True)
        return {(i,j) for i,j in b.overlap(b) if i<j and not set(f[i]).intersection(f[j])}
    n0 = normals(v)
    original = collisions(v)
    for _ in range(6):
        n1 = normals(v + delta)
        if (np.sum(n0*n1,axis=1) >= .15*np.sum(n0*n0,axis=1)).all() and not collisions(v+delta)-original:
            break
        delta *= .5
    else:
        raise ValueError("Unstable faces. Narrow the region.")
    np.save(root/'delta.npy', delta.astype(np.float32))
    return dict(vertices=int((np.linalg.norm(delta,axis=1)>1e-8).sum()),
                peak=round(float(np.linalg.norm(delta,axis=1).max()),6))


def blur(x, radius):
    for axis in (0,1):
        pad = [(0,0)] * x.ndim
        pad[axis] = (radius+1,radius)
        integral = np.cumsum(np.pad(x,pad,mode='edge'),axis=axis,dtype=np.float64)
        k = 2*radius+1
        x = ((integral[k:] - integral[:-k]) if axis==0 else
             (integral[:,k:] - integral[:,:-k])).astype('f') / k
    return x


def coverage(tris, width, height):
    """Rasterize UV triangles with parity spans. OR spans, including stacked islands."""
    mask = np.zeros((height,width),bool)
    for tri in tris * (width,height) - .5:
        a,b,c = tri[np.argsort(tri[:,1])]
        start = max(0,int(np.ceil(a[1])))
        end = min(height,int(np.ceil(c[1])))
        if start>=end:
            continue
        for y in range(start,end):
            p,q = (a,b) if y<b[1] else (b,c)
            left = a[0]+(y-a[1])*(c[0]-a[0])/(c[1]-a[1])
            right = p[0]+(y-p[1])*(q[0]-p[0])/(q[1]-p[1])
            lo,hi = sorted((int(np.ceil(left)),int(np.ceil(right))))
            if hi>0:
                mask[y,max(0,lo):min(width,hi)] = True
    return mask


def reference(options):
    img = bpy.data.images.load(options['reference'])
    w,h = img.size
    if not w or not h or w*h>40000000:
        raise ValueError("Unreadable or oversized reference")
    buf = np.empty(w*h*4,'f')
    img.pixels.foreach_get(buf)
    x,y,u,v = options['crop']
    patch = buf.reshape(h,w,4)[::-1][int(y*h):int(v*h),int(x*w):int(u*w)]
    sample = patch[patch[:,:,3]>.8,:3]
    if len(sample)<32:
        raise ValueError("Select an opaque swatch of the same material")
    return np.median(sample,axis=0)


def texture(data, options):
    image = np.load(root/'color.npy')
    h,w = image.shape[:2]
    mask = coverage(data['uv'],w,h) & (image[:,:,3]>.5)
    if not mask.any():
        raise ValueError("No opaque UV coverage")
    # Bleed corrections a few pixels into the gutter. Preserve unrelated islands.
    area = mask.copy()
    for _ in range(4):
        area[1:] |= area[:-1]
        area[:-1] |= area[1:]
        area[:,1:] |= area[:,:-1]
        area[:,:-1] |= area[:,1:]
    if len(data['other']):
        shared = coverage(data['other'],w,h)
        mask &= ~shared
        area &= ~shared
    if not mask.any():
        raise ValueError("UVs overlap another material")
    rgb = image[:,:,:3]
    before = np.median(rgb[mask],axis=0)
    target = reference(options) if options.get('reference') else before
    strength = options['strength']
    # Reuse reconstruction's bounded linear-light pigment calibration.
    gain = (brush.linear(target)/np.maximum(brush.linear(before),.003)).clip(.55,1.6)
    luma = rgb @ brush.LUMA
    high = np.clip(luma-blur(luma,2),-.06,.06)
    # Prevent image padding, highlights and deep seams from becoming outlines.
    edge = np.clip(1-abs(luma-blur(luma,1))/.12,0,1)
    detail = high*edge*strength*.46
    for row in range(0,h,128):
        sl = slice(row,row+128)
        src = rgb[sl]
        new = brush.srgb(brush.linear(src)*(1+strength*(gain-1)))
        change = (new-src)+detail[sl,:,None]
        src[:] = np.clip(src+change*area[sl,:,None],0,1)
    after = np.median(rgb[mask],axis=0)
    np.save(root/'paint.npy',image)
    if (root/'normal.npy').exists():
        n = np.load(root/'normal.npy')
        if n.shape==image.shape and min(h,w)>1 and options['relief']>0:
            # Weave is restricted to the material's UVs. Keep existing folds.
            yy,xx = np.ogrid[:h,:w]
            twill = np.sin(1.34*xx+.83*yy)*np.cos(.49*xx-1.19*yy) if options.get('weave') else 0
            dy,dx = np.gradient(blur(high*edge,1))
            level = options['relief']
            for i,grad in enumerate((dx,dy)):
                n[:,:,i] += (grad*.8 + twill*(.012 if i==0 else -.008))*level*area
            n[:,:,:2] = np.clip(n[:,:,:2],0,1)
            xy = (n[:,:,:2]*2-1)**2
            n[:,:,2][area] = .5+.5*np.sqrt(np.clip(1-xy.sum(2)[area],0,1))
            np.save(root/'relief.npy',n)
    error = lambda c: round(float(abs(c-target).mean()*255),2)
    return dict(texels=int(mask.sum()), swatch_rgb=np.rint(target*255).astype(int).tolist(),
                median_error_255=[error(before),error(after)], normal=(root/'relief.npy').exists())


if __name__=='__main__':
    options = json.loads((root/'options.json').read_text())
    with np.load(root/'input.npz') as data:
        result = (smooth_mesh if options['action']=='polish' else texture)(data,options)
    (root/'result.json').write_text(json.dumps(result))
