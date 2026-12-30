"""Isolated Blender worker. Only numeric snapshots cross the process boundary."""
import sys
import os
import json
from pathlib import Path

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

root = Path(sys.argv[sys.argv.index('--') + 1])
sys.path.insert(0, str(Path(__file__).parent / 'sculpt' / 'engine'))
import kit
import brush
sys.path.insert(0,str(Path(__file__).parent))
import anatomy
import surface
import time
import gc
import traceback


def smooth_mesh(data, options, return_delta=False):
    v, f = data['v'].astype(float), data['f']
    full_v,full_f = v,f
    ids = None
    center = options.get('center')
    weight = np.ones(len(v))
    if center is not None:
        distance = np.linalg.norm(v - center, axis=1)
        if options.get('symmetry'):
            mirror = list(center)
            mirror[0] = 2*options.get('symmetry_plane',0.)-mirror[0]
            distance = np.minimum(distance,np.linalg.norm(v-mirror,axis=1))
        weight = brush.smooth(1 - distance / options['radius'])
        active = weight>0
        if not active.any():
            raise ValueError('No vertices inside brush')
        # Two fixed rings provide the normals and spacing for a local pass.
        for _ in range(2):
            local = f[active[f].any(1)]
            active[local.ravel()] = True
        ids,remap = np.unique(local.ravel(),return_inverse=True)
        v, f, weight = v[ids],remap.reshape(-1,3),weight[ids]
    # One sorted edge table for both smoothing and border detection.
    # Row-wise np.unique performs an additional structured sort per stroke.
    a=f.astype(np.int64,copy=False)
    b=a[:,[1,2,0]]
    keys=(np.minimum(a,b)*len(v)+np.maximum(a,b)).ravel()
    keys.sort()
    first=np.flatnonzero(np.r_[True,keys[1:]!=keys[:-1]]) if len(keys) else np.empty(0,int)
    counts=np.diff(first,append=len(keys))
    edges=np.column_stack(divmod(keys[first],max(1,len(v))))
    avg=kit.around(edges,len(v))
    weight[edges[counts!=2].ravel()] = 0
    weight[np.bincount(edges.ravel(), minlength=len(v)) == 0] = 0
    if 'mask' in data:
        weight *= 1 - (data['mask'] if ids is None else data['mask'][ids])
    x = v.copy()
    for _ in range(3):
        # Two opposing passes retain broad curvature.
        for k in (.48, -.39):
            x += (avg(x) - x) * (weight * k)[:, None]
    x,stats = anatomy.refine(v,f,x,weight,options)
    stats['processed'] = len(v)
    delta = (x-v) * options['strength']
    if ids is not None:
        patch = delta
        delta = np.zeros_like(full_v)
        delta[ids] = patch
        v,f = full_v,full_f
    if not np.isfinite(delta).all():
        raise ValueError('Invalid displacement')
    # Include disconnected faces near the swept brush for contact tests.
    if ids is not None:
        moving = np.any(delta!=0,axis=1)
        if moving.any():
            swept = np.vstack([v[moving],v[moving]+delta[moving]])
            lo,hi = swept.min(0),swept.max(0)
            candidates = ((v[f].max(1)>=lo)&(v[f].min(1)<=hi)).all(1)
            f = f[candidates | moving[f].any(1)]
    def normals(p):
        a,b,c = p[f].transpose(1,0,2)
        return np.cross(b-a,c-a)
    # A rejected pass moves coordinates only. Reuse the compact face
    # indexing and adjacency throughout all line-search attempts.
    coords,indices = np.unique(f.ravel(),return_inverse=True)
    triangles = indices.reshape(-1,3).tolist()
    def collisions(p):
        b = BVHTree.FromPolygons(p[coords].tolist(),triangles,all_triangles=True)
        return {(i,j) for i,j in b.overlap(b) if i<j and set(triangles[i]).isdisjoint(triangles[j])}
    n0 = normals(v)
    original = collisions(v)
    requested = delta.copy()
    for attempt in range(12):
        candidate = (v.astype('f')+delta.astype('f')).astype(float)
        n1 = normals(candidate)
        bad = np.flatnonzero(np.sum(n0*n1,axis=1) < .15*np.sum(n0*n0,axis=1))
        crossings = collisions(candidate)-original
        if not len(bad) and not crossings:
            break
        if attempt<5:
            delta *= .5
        elif attempt==5:
            # A coincident seam can cross at any nonzero displacement.
            # Restart locally and pin risky triangles rather than flattening
            # the entire brush. Validate again after every adjustment.
            delta = requested
        else:
            touched = np.r_[bad,np.asarray(list(crossings),dtype=int).ravel()]
            delta[f[touched].ravel()] = 0.
            stats['pinned_faces'] = stats.get('pinned_faces',0)+len(touched)
    else:
        raise ValueError("Unstable faces. Narrow the region.")
    if return_delta:
        return delta.astype('f')
    np.save(root/'delta.npy', delta.astype(np.float32))
    if options.get('proof'):
        proof_mesh(v,full_f,delta,options)
    return dict(**stats,vertices=int((np.linalg.norm(delta,axis=1)>1e-8).sum()),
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


def proof_mesh(v, f, delta, options):
    # A small clay comparison rendered in the worker, independent of the live viewport.
    size = 192
    focus = np.asarray(options.get('center',(v.min(0)+v.max(0))*.5))
    span = max(float(options.get('radius',np.ptp(v,axis=0).max()*.5))*2.2,1e-7)
    angle = np.radians({'front':0,'back':180,'left':-90,'right':90,'three':45}[options['proof']])
    c,s = np.cos(angle),np.sin(angle)
    rot = np.array([[c,-s,0],[s,c,0],[0,0,1]])
    v,delta,focus = v@rot,delta@rot,focus@rot
    span /= max(.1,min(20,float(options.get('zoom',1))))
    sign = 1
    start = min(v[:,1].min(),(v+delta)[:,1].min())-span
    out = np.full((size,size*2,3),(.09,.11,.14),'f')
    for page,p in enumerate((v,v+delta)):
        tree = BVHTree.FromPolygons(p.tolist(),f.tolist(),all_triangles=True)
        for y in range(size):
            z = focus[2]+span*((y+.5)/size-.5)
            for x in range(size):
                u = focus[0]+sign*span*((x+.5)/size-.5)
                _,n,face,_ = tree.ray_cast((u,start,z),(0,sign,0))
                if face is not None:
                    value = .29+.64*max(0.,n.dot((-.45*sign,-.54*sign,.70)))
                    out[y,x+page*size] = (value*.9,value*.95,value)
    kit.save(out,str(root/'proof.png'))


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
    image = np.load(root/('base-color.npy' if (root/'base-color.npy').exists() else 'color.npy'))
    h,w = image.shape[:2]
    fabric,preset,depth = surface.resolve(options,root)
    mask = surface.raster(data['uv'],w,h) & (image[:,:,3]>.5)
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
        shared = surface.raster(data['other'],w,h)
        mask &= ~shared
        area &= ~shared
    if not mask.any():
        raise ValueError("UVs overlap another material")
    rgb = image[:,:,:3]
    before = np.median(rgb[mask],axis=0)
    target = reference(options) if options.get('reference') else before
    strength = options['strength']
    tint=options.get('design',{}).get('keep_light',False)
    if tint and (not options.get('reference') or options['design'].get('passes')):
        raise ValueError('keep_light needs a swatch without median correction passes')
    # Reuse reconstruction's bounded linear-light pigment calibration.
    gain = (brush.linear(target)/np.maximum(brush.linear(before),.003)).clip(.55,1.6)
    luma = rgb @ brush.LUMA
    high = np.clip(luma-blur(luma,2),-.06,.06)
    # Prevent image padding, highlights and deep seams from becoming outlines.
    edge = np.clip(1-abs(luma-blur(luma,1))/.12,0,1)
    detail = high*edge*strength*.46*min(1.5,preset["stroke"]*preset["strength"])
    for row in range(0,h,128):
        sl = slice(row,row+128)
        src = rgb[sl]
        if tint:
            # Transfer chroma while retaining hand-painted light and shadow.
            linear=brush.linear(src)
            key=brush.linear(target)
            light=(linear@brush.LUMA)[:,:,None]
            toned=key*light/max(float(key@brush.LUMA),.0001)
            peak=toned.max(2,keepdims=True)
            toned=light+(toned-light)*np.minimum(1.,(1-light)/np.maximum(peak-light,.0001))
            new=brush.srgb(linear*(1-strength)+strength*toned)
        else:
            new = brush.srgb(brush.linear(src)*(1+strength*(gain-1)))
        change = (new-src)+detail[sl,:,None]
        src[:] = np.clip(src+change*area[sl,:,None],0,1)
    del luma,high,edge,detail,change,new
    info = {}
    if options.get('views'):
        from projection import project
        if options.get('reference'):
            options = dict(options,fabric=fabric,swatch_rgb=np.rint(target*255).astype(int).tolist())
        info.update(project(data,options,image,mask,area))
    spec=options.get('design',{})
    if spec:
        info.update(surface.paint_layers(root,data,options,image,mask,preset,fabric,blur))
    after = np.median(rgb[mask],axis=0)
    if spec.get('passes') and options.get('reference'):
        scores=[float(abs(after-target).mean())]
        for _ in range(min(8,int(spec['passes']))):
            shift=np.clip(target-after,-.05,.05)*strength
            candidate=np.clip(rgb[mask]+shift,0,1)
            median=np.median(candidate,axis=0)
            score=float(abs(median-target).mean())
            if score>=scores[-1]-.0002:
                break
            rgb[area]=np.clip(rgb[area]+shift,0,1)
            after=median
            scores.append(score)
        info['palette_error_255']=[round(s*255,3) for s in scores]
    if options.get('proof'):
        original = np.load(root/'color.npy',mmap_mode='r')
        stride = max(1,(max(h,w)+319)//320)
        kit.save(np.concatenate((original[::stride,::stride,:3],rgb[::stride,::stride]),1),
                 str(root/'proof.png'))
    np.save(root/'paint.npy',image)
    info.update(surface.bake(root,data,options,image,mask,area,blur,fabric,preset,depth))
    info['texels'] = int(mask.sum())
    if options.get('reference'):
        error = lambda c: round(float(abs(c-target).mean()*255),2)
        info.update(swatch_rgb=np.rint(target*255).astype(int).tolist(),
                    median_error_255=[error(before),error(after)])
    if os.environ.get('PAINTDROP_STREAM')=='1':
        surface.pack_maps(root)
    return info


def process():
    options = json.loads((root/'options.json').read_text())
    if options['action']=='live':
        import patches23
        return patches23.process(root,options,smooth_mesh)
    if options['action'] in ('rig_copy','pose_check','studio'):
        if os.environ.get('PAINTDROP_STREAM') != '0':
            raise ValueError('Use an isolated process for rig tests')
        import rig_review
        return rig_review.process(root,options)
    options.setdefault('labels',[options.get('region','')])
    with np.load(root/'input.npz',allow_pickle=False) as data:
        if options['action'] in ('garment','hair'):
            import wear
            return wear.build(data,options,root,reference)
        if options['action']=='game_copy':
            import static_copy
            return static_copy.reduce(root,options)
        if options['action']=='refit':
            import refit
            return refit.fit(data,options,root,proof_mesh)
        if options['action']=='silhouette':
            import silhouette
            return silhouette.fit(data,options,root)
        if options['action']=='audit':
            import faults
            return faults.scan(data,options)
        if options['action']=='replace':
            import parts
            return parts.stage(options,root)
        if options['action'].startswith('face_'):
            import face
            return face.process(data,options,root)
        return (smooth_mesh if options['action']=='polish' else texture)(data,options)


def serve():
    global root
    # Existing 0.1 sessions still use one-shot snapshots until Blender restarts.
    stream = os.environ.get('PAINTDROP_STREAM')=='1'
    for line in (sys.stdin.buffer if stream else [str(root).encode('utf8')]):
        root = Path(line.decode('utf8').strip())
        start = time.monotonic()
        keep = {im.as_pointer() for im in bpy.data.images}
        try:
            result = process()
            result['worker_ms'] = round((time.monotonic()-start)*1000)
            payload = json.dumps(result,allow_nan=False)
            name = 'result.json'
        except Exception:
            payload,name = traceback.format_exc()[-1600:],'error.txt'
        finally:
            for im in list(bpy.data.images):
                if im.as_pointer() not in keep:
                    bpy.data.images.remove(im)
            gc.collect()
        tmp = root/'output.tmp'
        tmp.write_text(payload,encoding='utf8')
        tmp.replace(root/name)
        if not stream and name=='error.txt':
            raise ValueError(payload)


if __name__=='__main__':
    serve()
