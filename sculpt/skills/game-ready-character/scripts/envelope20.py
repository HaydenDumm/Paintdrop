"""Fit a smooth displacement field from aligned silhouettes in canvas coordinates.

The rear is already mirrored by the loader. Treat front/rear as evidence for
one transverse deformation. A separate depth deformation uses the profile.
Keep the camera, height and topology fixed throughout every trial.
"""
import numpy as np
import sheetcheck


def sample_mask(canvas, offset, width):
    y = np.rint((np.arange(1001)-canvas.y0)*canvas.Q).astype(int)
    x = np.rint((np.arange(width)+offset+.5-canvas.x0)*canvas.Q).astype(int)
    h,w = canvas.mask.shape
    ok = ((x>=0)&(x<w))[None,:] & ((y>=0)&(y<h))[:,None]
    return canvas.mask[np.ix_(y.clip(0,h-1),x.clip(0,w-1))] & ok


def overlap(a,b):
    return np.count_nonzero(a&b)/max(1,np.count_nonzero(a|b))


def field(render, targets, points, offset, axis, step=8):
    """Match transitions by polarity. Never match a wrist to an inner arm."""
    h,w = render.shape
    size = (h//step+3,w//step+3)
    grid = np.zeros((*size,2))
    def transitions(a):
        return np.diff(np.pad(a.astype('i1'),((0,0),(1,1))),axis=1)
    starts = transitions(render)
    for target in targets:
        edges = transitions(target)
        for sign in (-1,1):
            y,x = np.where(starts==sign)
            v,u = np.where(edges==sign)
            if not len(u): continue
            k = np.searchsorted(v*(w+64)+u,y*(w+64)+x)
            a = np.maximum(0,k-1)
            b = np.minimum(len(v)-1,k)
            da = np.where(y==v[a],u[a]-x,999)
            db = np.where(y==v[b],u[b]-x,999)
            d = np.where(abs(da)<abs(db),da,db)
            # Taper large discrepancies such as a cape visible from one side.
            weight = np.maximum(0,1-(d/26.)**2)
            for dy in (0,1):
                for dx in (0,1):
                    iy,ix = y//step+dy+1,x//step+dx+1
                    t = weight*(1-abs(y%step/step-dy))*(1-abs(x%step/step-dx))
                    np.add.at(grid,(iy,ix,0),np.clip(d,-15,15)*t)
                    np.add.at(grid,(iy,ix,1),t)
    for _ in range(4):
        a = np.pad(grid,((1,1),(1,1),(0,0)),mode='edge')
        grid = (a[1:-1,1:-1]*4+a[1:-1,:-2]+a[1:-1,2:]+a[:-2,1:-1]+a[2:,1:-1])/8
    delta = grid[:,:,0]/(grid[:,:,1]+.32)
    # Ensure the map remains monotone in every row even across small gaps.
    for _ in range(6):
        bump = np.maximum(0,delta[:,:-1]-delta[:,1:]-.34*step)*.5
        delta[:,:-1] -= bump
        delta[:,1:] += bump
    y = (points[:,2]/step+1).clip(0,size[0]-1.001)
    x = ((points[:,axis]-offset)/step+1).clip(0,size[1]-1.001)
    iy,ix = y.astype(int),x.astype(int)
    fy,fx = y-iy,x-ix
    return ((1-fy)*((1-fx)*delta[iy,ix]+fx*delta[iy,ix+1])+
            fy*((1-fx)*delta[iy+1,ix]+fx*delta[iy+1,ix+1]))


def fit(points, faces, cameras, variation, passes=2):
    report = {}
    for axis,names in enumerate((('front','back'),('side',))):
        views = {k:cameras[k] for k in names if k in cameras}
        if not views: continue
        offset = int(np.floor(min([points[:,axis].min()]+[c.x0 for c in views.values()]))) - 18
        width = int(np.ceil(max([points[:,axis].max()]+[c.x1 for c in views.values()]))) - offset + 18
        if width>3600: continue
        masks = {}
        for name,c in views.items():
            mask = sample_mask(c,offset,width)
            if not sheetcheck.trust(mask,None)['trusted'] or variation.get(name,0)>.12:
                report[name] = dict(skipped='Unstable or incomplete mask')
                continue
            masks[name] = mask
        if not masks: continue
        def raster(p):
            return sheetcheck.render(p,faces,names[0],offset,width)[1]>=0
        image = raster(points)
        def scores(img):
            return np.asarray([overlap(img,m) for m in masks.values()])
        initial = best = scores(image)
        if initial.min()<.57:
            for name in masks: report[name] = dict(skipped='Check projected alignment')
            continue
        start = points[:,axis].copy()
        for _ in range(passes):
            move = field(image,masks.values(),points,offset,axis)
            if np.max(abs(move))<.25: break
            trial = points.copy()
            trial[:,axis] = start+np.clip(points[:,axis]-start+.82*move,-16,16)
            # Reject a trial if even a single triangle changes orientation.
            def cross(q):
                return np.cross(q[faces[:,1]]-q[faces[:,0]],q[faces[:,2]]-q[faces[:,0]])
            old = cross(points)
            new = cross(trial)
            if (np.einsum('ij,ij->i',old,new)<.12*np.einsum('ij,ij->i',old,old)).any():
                break
            candidate = raster(trial)
            after = scores(candidate)
            if np.min(after-best)<-1.e-6 or np.mean(after-best)<.00015: break
            points[:] = trial
            best,image = after,candidate
        for i,name in enumerate(masks):
            report[name] = dict(before=round(float(initial[i]),5),after=round(float(best[i]),5),
                                peak_units=round(float(abs(points[:,axis]-start).max()),3))
    return report
