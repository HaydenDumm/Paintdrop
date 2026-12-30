"""Separate a branching, bilaterally supported crown from a humanoid skull.

The measured silhouette stays intact for paint. A private mask is used for
tracing the body. The result is editable mirrored tubes, never a forced fit.
"""
import copy
import heapq
import numpy as np


def sample(canvas,sign):
    h,w = canvas.mask.shape
    rows = np.rint((np.arange(215)-canvas.y0)*canvas.Q).astype(int)
    cols = np.rint((sign*np.arange(321)-canvas.x0)*canvas.Q).astype(int)
    valid = ((rows>=0)&(rows<h))[:,None] & ((cols>=0)&(cols<w))[None,:]
    return valid & canvas.mask[np.ix_(rows.clip(0,h-1),cols.clip(0,w-1))]


def routes(mask,root,tips):
    # Prefer the interior axis through curved forks. Never bridge empty spans.
    dist = np.zeros(mask.shape,float)
    band = mask.copy()
    for _ in range(16):
        dist += band
        q = np.pad(band,1)
        band = q[1:-1,1:-1]&q[1:-1,:-2]&q[1:-1,2:]&q[:-2,1:-1]&q[2:,1:-1]
    cost = 1.+55./(dist+1.)**2
    best = np.full(mask.shape,np.inf)
    best[root] = 0.
    parent = {}
    pending = [(0.,root)]
    while pending:
        d,(y,x) = heapq.heappop(pending)
        if d!=best[y,x]:
            continue
        for a,b in ((1,0),(0,1),(-1,0),(0,-1),(-1,-1),(1,-1),(-1,1),(1,1)):
            p = (y+a,x+b)
            if not (0<=p[0]<mask.shape[0] and 0<=p[1]<mask.shape[1] and mask[p]):
                continue
            new = d + cost[p]*(1.4142 if a*b else 1.)
            if new<best[p]:
                parent[p],best[p] = (y,x),new
                heapq.heappush(pending,(new,p))
    covered = {root}
    paths = []
    for tip in sorted(tips,key=lambda p:best[p],reverse=True):
        if tip not in parent:
            continue
        path = [tip]
        while path[-1] not in covered:
            path.append(parent[path[-1]])
        if len(path)<17:
            continue
        covered.update(path)
        points = []
        for k in np.unique(np.linspace(0,len(path)-1,max(4,len(path)//9)).astype(int)):
            i,j = path[k]
            y,x = np.mean(path[max(0,k-3):k+4],axis=0)
            r = max(2.6,min(dist[i,j]*.91,12.,3.+.45*k))
            points.append([x,y,r])
        paths.append(points[::-1])
    return paths


def isolate(cv):
    if 'front' not in cv:
        return cv,None
    front = cv['front']
    m,n = sample(front,1),sample(front,-1)
    mid = np.flatnonzero((m[:151,:8]&n[:151,:8]).sum(1)>=6)
    if not len(mid) or mid[0]<48:
        return cv,None
    crown = int(mid[0])
    # Require multiple narrow disconnected branches per side above the head.
    for half in (m,n):
        sky = half[:crown-5]
        spans = np.sum(np.diff(np.pad(sky.astype('i'),((0,0),(1,0))),axis=1)==1,axis=1)
        if (spans>=3).sum()<9 or not sky[:,140:].any() or np.median(sky.sum(1))>86:
            return cv,None
    if (m[:crown]&n[:crown]).sum()<.46*(m[:crown]|n[:crown]).sum():
        return cv,None
    width = np.median(np.argmax(~m[crown+44:crown+62],axis=1))
    if not 26<width<122:
        return cv,None
    end = min(crown+int(.55*width),len(m)-1)
    right = m[:end].copy()
    top = np.where(right.any(0),right.argmax(0),end+1)
    tips = []
    for x in range(int(width*.6),len(top)-1):
        lo,hi = max(0,x-18),min(len(top),x+19)
        if top[x]>crown-14 or top[x]!=top[lo:hi].min():
            continue
        if min(top[lo],top[hi-1])-top[x]<7 or any(abs(x-q)<18 for _,q in tips):
            continue
        tips.append((int(top[x]),x))
    # A short fork can sit directly under a taller one in the same columns.
    for y in range(9,crown-13):
        for l,r in np.flatnonzero(np.diff(np.r_[False,right[y],False])).reshape(-1,2):
            if l<width*.6 or r-l>10 or right[y-8:y,max(0,l-5):r+5].any():
                continue
            center = int((l+r-1)//2)
            if not any(abs(center-q)<16 and abs(y-p)<25 for p,q in tips):
                tips.append((y,center))
    if not 2<=len(tips)<=8:
        return cv,None
    y,x = np.where(right)
    at = np.argmin((x-.43*width)**2+(y-crown-.34*width)**2)
    paths = routes(right,(int(y[at]),int(x[at])),tips)
    if len(paths)<2 or max(p[0][0] for p in paths)<width:
        return cv,None
    clean = dict(cv)
    for name,c in cv.items():
        if name not in ('front','back','side'):
            continue
        z = (np.arange(len(c.mask))/c.Q+c.y0)[:,None]
        axis = np.arange(c.mask.shape[1])/c.Q+c.x0
        cap = width*np.sqrt(np.clip((z-crown+1)/(.6*width),0,1))
        clean[name] = copy.copy(c)
        clean[name].mask = c.mask & (z>=crown) & ((z>=end)|(abs(axis)<cap))
    return clean,paths


def profile(side,paths,crown):
    """Find distinct tines in the profile and track their centres to the tips.

    Use height order for correspondence when branches cross in the front.
    If the views disagree, keep the unconstrained mirrored estimate.
    """
    if side is None:return {}
    rows=[]
    for z in range(min(round(crown),160)):
        i=round((z-side.y0)*side.Q)
        if not 0<=i<len(side.mask):rows.append([]);continue
        spans=np.flatnonzero(np.diff(np.r_[False,side.mask[i],False])).reshape(-1,2)/side.Q+side.x0
        rows.append([float((a+b)*.5) for a,b in spans if 2<b-a<39])
    if not rows:return {}
    k=max((n for n in range(2,len(paths)+1) if sum(len(r)==n for r in rows)>=10),default=0)
    if not k:return {}
    seed=int(np.median([i for i,r in enumerate(rows) if len(r)==k]))
    if len(rows[seed])!=k:return {}
    tracks=[]
    for x in rows[seed]:
        trace={seed:x}
        for step in (-1,1):
            cur=x
            for i in range(seed+step,len(rows) if step>0 else -1,step):
                if not rows[i]:break
                t=min(rows[i],key=lambda q:abs(q-cur))
                if abs(cur-t)>5:break
                trace[i]=cur=t
        tracks.append(sorted(trace.items()))
    order=sorted(range(len(paths)),key=lambda i:paths[i][-1][1])
    if any(abs(paths[i][-1][1]-track[0][0])>22 for i,track in zip(order,sorted(tracks))):return {}
    if max(paths[i][-1][1] for i in order[:k])>=seed:return {}
    return dict(zip(order,sorted(tracks)))


def append(parts,paths,side=None):
    head = next(p for p in parts if p['name']=='head')
    rings = np.asarray(head['rings'])
    depth = .5*np.mean(rings[:4,3]+rings[:4,4])
    # With the true crown restored, an occluding mantle can leave a short
    # unobserved gap between the jaw and torso. Anchor a neck inside both.
    trunk = next(p for p in parts if p['name']=='torso')
    shoulder = np.asarray(trunk['rings'][0])
    jaw = rings[-1]
    if 0 < shoulder[0]-jaw[0]<60:
        width = min(jaw[2],shoulder[2])*.78
        mid = (jaw[3]+jaw[4]+shoulder[3]+shoulder[4])*.25
        trunk['rings'].insert(0,np.round([jaw[0]-10,-width,width,mid-width,mid+width],2).tolist())
    traces=profile(side,paths,rings[0,0])
    existing=[]
    for i,path in enumerate(paths):
        dots = []
        if i in traces:
            zs,ds=np.asarray(traces[i]).T
            # Start every child on the actual parent, including curved roots.
            x,y,_=path[0]
            base=min(existing,key=lambda q:(q[0]-x)**2+(q[1]-y)**2)[3] if existing else depth
        for x,y,r in path:
            # Depth is ambiguous for crossing tines. Sweep gently backward.
            d = depth + max(0,x-40)*.19 + max(0,rings[0,0]-y)*.09
            if i in traces:
                blend=np.clip((path[0][1]-y)/max(12.,path[0][1]-zs[-1]),0.,1.)
                d=base+(np.interp(y,zs,ds)-base)*blend
            elif traces and existing:
                d=min(existing,key=lambda q:(q[0]-x)**2+(q[1]-y)**2)[3]
            dots.append(np.round([x,y,r,d,r*.91],2).tolist())
        existing.extend(dots)
        parts.append(dict(name='antler.'+str(i+1),kind='tube',group='body',
                          dots=dots,mirror=True,blend=3,fit=False))
