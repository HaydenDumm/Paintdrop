"""Conservative low-contrast matte recovery for opaque grey studio sheets."""
import numpy as np


def repair(image,bg,mask,flood,shrink,grow):
    """Only intervene on monochrome, flat-background turnarounds.
    Use border-connected flat regions and local edge contrast to recover
    the figure where a shaded surface crosses the backdrop's brightness.
    """
    h,w=mask.shape
    if np.ptp(bg)>.06 or not mask.any() or min(h,w)<32:
        return mask
    sample=image[::6,::6,:3]
    if np.percentile(np.ptp(sample,axis=2),96)>.060:
        return mask
    gray=image[...,:3].mean(2)
    delta=gray-np.mean(bg)
    border=np.zeros_like(mask)
    border[[0,-1]]=True
    border[:,[0,-1]]=True
    r=np.flatnonzero(mask.any(1))
    top,end=r[0],r[-1]+1
    H=end-top
    if H<100:
        return mask
    # Measure slowly varying background noise and short-scale texture.
    diff=np.maximum(abs(gray-np.roll(gray,1,axis=0)),abs(gray-np.roll(gray,1,axis=1)))
    limit=np.clip(2.4*np.percentile(np.abs(delta[border]),92),.012,.027)
    stroke=np.abs(delta)>limit
    stroke|=diff>.012
    # Where the floor flares beyond columns supported by legs, require
    # positive evidence, not a dark, nearly horizontal penumbra.
    below=top+round(.89*H)
    support=mask[top+round(.77*H):below].mean(0)>.28
    span=mask[below:end].sum(1).max()
    middle=np.median(mask[top+round(.75*H):top+round(.88*H)].sum(1))
    shadow=span>2.7*max(1,middle)
    if shadow:
        stroke[below:] = ((delta[below:]>limit*1.5) | (diff[below:]>.044) |
                          ((delta[below:]<-.19) & support[None,:]))
    # Close only hairline breaks and fill enclosed dim patches smaller than
    # an armhole. Do not extend the original silhouette on normal backgrounds.
    radius=max(1,min(4,round(.004*H)))
    stroke=shrink(grow(stroke,radius),radius)
    core=shrink(stroke,max(3,radius))
    stroke=flood(stroke,core)
    holes=~stroke & ~flood(~stroke,border)
    if holes.any():
        stroke |= holes & ~flood(holes,shrink(holes,max(7,round(.022*H))))
    if shadow:
        # Require continuity with the figure to reject detached floor marks.
        stroke=flood(stroke,stroke & (np.arange(h)[:,None]<below))
    else:
        inside=~mask & ~flood(~mask,border)
        small=inside & ~flood(inside,shrink(inside,max(6,round(H*.014))))
        stroke=mask | small | (stroke & grow(mask,radius*2))
    if not .72<stroke.sum()/mask.sum()<1.55:
        return mask
    return stroke


def sample_canvas(src,m,u,v):
    """Orthogonal crop, one coordinate vector per axis. Bounded scratch space.
    Interpolate RGB in two passes. Test the matte using the original four weights
    in double precision so exact half-pixel ties keep the same silhouette.
    """
    h,w=m.shape
    x,y=np.clip(u,0,w-1.001),np.clip(v,0,h-1.001)
    i,j=x.astype(np.int32),y.astype(np.int32)
    f,g=x-i,y-j
    ff=f.astype(np.float32)[None,:,None]
    gg=g.astype(np.float32)[:,None,None]
    img=np.empty((len(v),len(u),3),np.float32)
    mask=np.empty(img.shape[:2],bool)
    # Row-major interpolation first avoids a full 2D array of indices.
    for a in range(0,len(v),96):
        sl=slice(a,a+96)
        k=j[sl]
        row=src[k]*(1-gg[sl])+src[k+1]*gg[sl]
        img[sl]=np.take(row,i,axis=1)*(1-ff)+np.take(row,i+1,axis=1)*ff
        lo,hi=m[k],m[k+1]
        t=g[sl,None]
        mask[sl]=(np.take(lo,i,axis=1)*(1-f)*(1-t)+np.take(lo,i+1,axis=1)*f*(1-t)
                 +np.take(hi,i,axis=1)*(1-f)*t+np.take(hi,i+1,axis=1)*f*t)>.5
    for a in (img,mask):
        a[(v<0)|(v>h-1)] = 1 if a is img else False
        a[:,(u<0)|(u>w-1)] = 1 if a is img else False
    return img,mask



def depth_disk(Z):
    """Exact radius-squared < 30 maximum filter for the occlusion test.

    Offsets 0..2 span columns -5..5. Each larger row offset uses a
    narrower horizontal window. Reuse nested windows instead of rolling
    the full image once per tap. Match the canvas' periodic padding.
    """
    row = Z.copy()
    result = Z.copy()
    for r in range(1,6):
        np.maximum(row,np.roll(Z,r,axis=1),out=row)
        np.maximum(row,np.roll(Z,-r,axis=1),out=row)
        if r<2:
            continue
        if r==5:
            np.maximum(result,row,out=result)
        for d in ((1,2) if r==5 else (7-r,)):
            np.maximum(result,np.roll(row,d,axis=0),out=result)
            np.maximum(result,np.roll(row,-d,axis=0),out=result)
    return result
