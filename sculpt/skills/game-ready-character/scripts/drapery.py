"""Separate a hanging sash from the leg silhouette on three-view body sheets.

A detached distal strip behind the body in profile must share distinctive
pigment with a continuous, laterally moving band in the rear view. Never
edit the reference images or override authored parts.
"""
import copy
import numpy as np


def _spans(row, minimum=4):
    return [(a,b) for a,b in np.flatnonzero(np.diff(np.r_[False,row,False])).reshape(-1,2)
            if b-a>=minimum]


def _grid(canvas):
    rows=np.rint((np.arange(740)-canvas.y0)*canvas.Q).astype(int)
    cols=np.rint((np.arange(-240,241)-canvas.x0)*canvas.Q).astype(int)
    h,w=canvas.mask.shape
    valid=((rows>=0)&(rows<h))[:,None]&((cols>=0)&(cols<w))[None,:]
    ix=np.ix_(rows.clip(0,h-1),cols.clip(0,w-1))
    rgb=canvas.img[ix][:,:,:3]
    return valid&canvas.mask[ix],rgb/np.maximum(rgb.sum(-1,keepdims=True),.06)


def _track(mask,pigment,reference,y,center=None):
    target=mask&(np.linalg.norm(pigment-reference,axis=2)<.062)
    # Close narrow trim, highlights and short gaps inside the cloth.
    t=np.pad(target,((0,0),(4,4)))
    filled=np.logical_or.reduce([t[:,i:i+481] for i in range(9)])
    result={}
    for direction in (-1,1):
        last=center
        dropped=0
        for row in range(y,156 if direction<0 else 728,direction):
            options=[]
            for l,r in _spans(filled[row],15):
                a,b=l+4-240,r-4-240
                c=(a+b)*.5
                if b-a>130 or (last is not None and abs(last-c)>21+2*dropped):continue
                if target[row,l:r].mean()<.36:continue
                options.append((b-a-abs(last-c) if last is not None else b-a,a,b))
            if not options:
                dropped+=1
                if dropped>10:break
                continue
            _,a,b=max(options)
            last=(a+b)*.5
            dropped=0
            result[row]=(a,b)
    return result


def _cut(canvas,track,side=False):
    c=copy.copy(canvas)
    c.mask=canvas.mask.copy()
    cols=np.arange(c.mask.shape[1])/c.Q+c.x0
    for j in range(c.mask.shape[0]):
        row=round(j/c.Q+c.y0)
        if row not in track:continue
        a,b=track[row]
        # The central band remains a valid trunk measurement even where the
        # scarf crosses the spine. Preserve the neck and side of the arm.
        if side:
            if row<min(track)+32:continue
            cut=(cols>=max(a-4,25))&(cols<=b+4)
        elif a>25 or b<-25:
            cut=(cols>=a-2)&(cols<=b+2)
        else:
            continue
        c.mask[j,cut]=False
    return c


def isolate(cv):
    if not {'front','back','side'}<=cv.keys():return cv,None
    side,srgb=_grid(cv['side'])
    candidates=[]
    for y in range(365,680):
        spans=_spans(side[y],11)
        if len(spans)!=2:continue
        (l,r),(a,b)=spans
        if r-l>=45 and a-r>=7 and 7<b-a<95 and a>254:
            candidates.append((y,a,b))
    if len(candidates)<28:return cv,None
    y,a,b=candidates[len(candidates)//2]
    if sum(abs(k-y)<32 for k,_,_ in candidates)<23:return cv,None
    pigment=np.median(srgb[y-4:y+5,a+3:b-3].reshape(-1,3),axis=0)
    if np.ptp(pigment)<.18:return cv,None
    profile=_track(side,srgb,pigment,y,(a+b)*.5-240)
    back,brgb=_grid(cv['back'])
    rear=_track(back,brgb,pigment,y)
    common=np.array(sorted(rear.keys()&profile.keys()),int)
    if len(common)<185 or common[0]>300 or common[-1]<450:return cv,None
    middle=np.array([np.mean(rear[i]) for i in common])
    if abs(middle[-20:].mean())<55 or np.ptp(middle)<40:return cv,None
    front,frgb=_grid(cv['front'])
    sign=np.sign(middle[-20:].mean())
    # Require that the same colour appears on the same side in front.
    rows=common[common>=y-55]
    seen=[]
    for i in rows:
        lo,hi=rear[i]
        hit=np.linalg.norm(frgb[i,lo+240:hi+240]-pigment,axis=1)<.07
        if hit.sum()>6:seen.append(i)
    if len(seen)<24:return cv,None
    leading=_track(front,frgb,pigment,seen[len(seen)//2],sign*abs(middle[-20:].mean()))
    if len(leading)<32:return cv,None
    # Complete the cross-section where the body hides the front of the strip.
    # Keep the surface behind the body while it overlaps the back.
    rows=[]
    for i in np.linspace(common[0],common[-1],max(10,len(common)//15)).astype(int):
        band=common[abs(common-i)<=9]
        if not len(band):continue
        l,r=np.median([rear[k] for k in band],axis=0)
        d,h=np.median([profile[k] for k in band],axis=0)
        if h<18:continue
        rows.append([i,l,r,max(d,h-min(42,.68*(r-l))),h])
    if len(rows)<10:return cv,None
    rings=np.array(rows,float)
    for column in range(1,5):
        v=np.pad(rings[:,column],2,mode='edge')
        rings[:,column]=np.convolve(v,[.09,.21,.40,.21,.09],'valid')
    parts=dict(name='drape',kind='rings',group='drape',fit=False,snap=False,
               rings=rings.round(2).tolist(),cap=[12,18],blend=3,square=2.35)
    clean=dict(cv,front=_cut(cv['front'],leading),side=_cut(cv['side'],profile,True))
    return clean,parts
