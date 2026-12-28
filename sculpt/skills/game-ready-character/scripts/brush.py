"""Painterly marks shared by reconstruction and baked painting.

Coordinates are rest positions in metres. All colours here are linear RGB.
The public texkit wrappers perform the display-space conversion.
"""
import re
import numpy as np

F = np.float32
LUMA = np.array([.2126, .7152, .0722], F)
QUIET = r'face|head|eyes?|eyelids?|brows?|lips?|mouth|nose|iris|lashes|prints?|emblem|decal|metal|steel|gold|silver|zipper|studs?|snaps?|buttons?|buckle|gem|jewel|earrings?|unknown'
JOINTS = r'knees?|elbows?|knuckles?|hands?'
SKIN = r'skin|shoulders?|arms?|legs?|shin|chest|bust|breast|neck|pelvis|glutes|thigh|torso|forearms?|foot|calf|fingers?|' + JOINTS
PAINTERLY = dict(strength=1., quiet=[], seed=13, mode='flow', palette=False,
                 width_mm=26., length_mm=120., steps=6, stroke=1., folds=1.)


def config(settings=None):
    if settings is None:
        settings = {}
    if not isinstance(settings, dict):
        raise ValueError('painterly must be a dictionary')
    o = dict(PAINTERLY, **settings)
    for key,lo,hi in [('strength',0,2), ('width_mm',3,160), ('length_mm',5,500),
                      ('stroke',0,2), ('folds',0,2)]:
        x = o[key]
        if type(x) not in (float,int) or not lo<=x<=hi:
            raise ValueError(f'painterly {key} must be a number in {lo}..{hi}.')
    if not o['width_mm']<=o['length_mm']<=12*o['width_mm']:
        raise ValueError('Use strokes from one to twelve brush widths long.')
    if (type(o['steps'])!=int or not 0<=o['steps']<=16 or type(o['seed'])!=int
            or o['seed'] < 0
            or o['mode'] not in ('flow', 'dabs')
            or not isinstance(o['quiet'], list) or not all(isinstance(s, str) for s in o['quiet'])
            or not isinstance(o['palette'], bool)):
        raise ValueError('Expected painterly strength 0..2, non-negative integer seed, '
                         'steps 0..16, mode flow or dabs, quiet label list and boolean palette')
    return o


def kind(name, quiet=(), cloth=False, animal=False):
    text = name.replace('_', ' ').lower()
    if name in quiet or re.search(r'\b(?:' + QUIET + r')\b', text):
        return 'quiet'
    if cloth:
        return 'cloth'
    if animal or re.search(r'\b(?:hair|locks?|fringe|mane|fur|braids?)\b', text):
        return 'hair'
    if re.search(r'\b(?:' + SKIN + r')\b', text):
        return 'skin'
    return 'cloth'


def linear(a):
    return np.where(a <= .04045, a/12.92, ((np.maximum(0, a)+.055)/1.055)**2.4)


def srgb(a):
    a = a.clip(0, 1)
    return np.where(a <= .0031308, 12.92*a, 1.055*a**(1/2.4)-.055)


def smooth(t):
    x = np.clip(t, 0, 1)
    return x*x*(3-2*x)


def dot(a,b):
    return np.einsum('...j,...j->...', a, b)


def unit(a):
    return a/np.sqrt(np.maximum(1e-12, dot(a,a)))[...,None]


def tangent(along, normal):
    # A pole needs a stable fallback, e.g. the top of a shoulder.
    d = np.broadcast_to(along, normal.shape)
    q = d - dot(d, normal)[:,None]*normal
    flat = dot(q,q)<1.e-5
    if flat.any():
        m = normal[flat]
        q[flat] = np.cross(m, np.eye(3)[np.argmin(abs(m), axis=1)])
    return unit(q)


def noise(q, seed=0):
    """Smooth random numbers in space, deterministic across chunks and UV seams."""
    grid = np.random.default_rng(seed).uniform(-1,1,(32,32,32)).astype(F)
    i = np.floor(q).astype(np.int32)
    x,y,z = smooth((q-i).astype(F)).T
    a,b,c = i.T & 31
    def row(u,v):
        return grid[u,v,c]*(1-z) + grid[u,v,(c+1)&31]*z
    return ((1-x)*(row(a,b)*(1-y)+row(a,(b+1)&31)*y)
            + x*(row((a+1)&31,b)*(1-y)+row((a+1)&31,(b+1)&31)*y))


def dabs(q, d, wide, long, seed):
    """Two staggered lattices of tilted brush marks with ranked overlaps.

    A few candidate centres near the local tangent replace a large spatial
    search. The tangent may vary at each sample. No colour at a cell edge.
    """
    rng = np.random.default_rng(seed)
    ink = rng.uniform(-1,1,(32,32,32,8)).astype(F)
    p = q/(wide*1.17)
    rank = np.full(len(p), -2., F)
    result = np.zeros(len(p), F)
    # Walk along the tangent, sampling candidate cells at sub-cell intervals.
    for off in np.linspace(-.5,.5,max(4, int(long/wide*1.55)+1),dtype=F):
        key = np.floor(p + d*(off*long/(wide*1.17))).astype(np.int32)
        marks = ink[tuple(key.T & 31)]
        delta = (p-key.astype(F)-.5-.26*marks[:,:3])*(wide*1.17)
        aim = unit(d + .22*marks[:,3:6])
        u = dot(delta,aim)
        rad = np.maximum(0.,dot(delta,delta)-u*u)*4/(wide*wide)
        # Frayed, pointed tips. A mark's position, tilt and rank are fixed.
        tip = (u*(2/long))**2
        fray = .08*np.sin(delta[:,0]*(26/wide)+delta[:,2]*(17/wide))
        cover = smooth((1 + fray - rad - tip)*3.5)
        score = marks[:,6]+cover
        take = (score>rank)&(cover>.001)
        rank[take] = score[take]
        result[take] = marks[take,7]*cover[take]
    return result


def strokes(q, along=(0,0,1), wide=.026, long=.12, seed=0, mode='flow'):
    """A vector or one vector per point, in object space. Marks in [-1,1]."""
    q = np.asarray(q,F)
    d = unit(np.broadcast_to(np.asarray(along,F), q.shape))
    if wide<=0 or long<=0 or mode not in ('dabs','flow'):
        raise ValueError('Use positive brush dimensions and mode flow or dabs')
    if mode=='dabs':
        return (.68*dabs(q,d,wide,long,seed)+.42*dabs(q,d,.4*wide,.34*long,seed+7)).clip(-1,1)
    # Convolve in object space, not UV. Rotating the coordinate system around
    # the origin for every texel makes a moving arm look like shattered glass.
    r = q/float(wide)
    r = r + .21*noise(r/3,seed+9)[:,None]
    steps = min(9, max(3, int(np.ceil(long/wide*1.3))))
    s = np.zeros(len(r), F)
    for dt in np.linspace(-.5,.5,steps,dtype=F):
        s += noise(r + d*(dt*long/wide), seed)
    return smooth(.5+s*(2./steps))*2-1


def palette(rgb):
    """Trim the clipping and deep shadows. Input and outputs in linear light."""
    x = rgb[np.argsort(rgb @ LUMA)]
    def band(lo, hi):
        i = int(len(x)*lo)
        return x[i:max(i+1,int(len(x)*hi))].mean(0)
    return np.stack([band(.05,.22), band(.4,.9), band(.8,.95)])


def calibrate(rgb, target, measured):
    ratio = (target[1]/np.maximum(measured[1],.003)).clip(.35,1.6)
    return np.clip(rgb * ratio, 0, 1)


def projection_mask(c,x,y,color):
    """Reject pixels straddling the edge and narrow, filled background holes.

    A segmentation mask often fills the white gap between two legs. Check the
    nearby colours too. Preserve white cloth, enclosed prints and eye lights.
    """
    i,j = c.uv(x,y)
    w,h = c.mask.shape[1],c.mask.shape[0]
    i = np.rint(i).astype(int).clip(0,w-1)
    j = np.rint(j).astype(int).clip(0,h-1)
    margin = max(1,int(round(1.7*c.Q)))
    visible = c.mask[j,i].copy()
    for di,dj in ((0,margin),(0,-margin),(margin,0),(-margin,0)):
        visible &= c.mask[(j+dj).clip(0,h-1),(i+di).clip(0,w-1)]
    swatch = c.img[::14,::14][~c.mask[::14,::14]]
    if len(swatch)<30:
        return visible
    background = np.median(swatch,axis=0)
    if np.median(abs(swatch-background))>.045:
        return visible
    near = np.flatnonzero(visible&(np.max(abs(color-background),axis=1)<.40))
    if not len(near):
        return visible
    step = max(2,int(round(8.5*c.Q)))
    u,v = i[near],j[near]
    # Very narrow slits where the figure separates into legs or fingers.
    a = c.img[v,(u-step).clip(0,w-1)]
    b = c.img[v,(u+step).clip(0,w-1)]
    contrast = np.minimum(np.max(abs(a-background),1),np.max(abs(b-background),1))
    slit = (abs(x[near])<20)&(y[near]>420)&(contrast>.48)
    visible[near[slit]] = False
    return visible


def garments(cv, X, scale, labels):
    """Conservative clothing cues on an upright body, without choosing a skin hue.

    Require two independent views of three boundaries, common upper and
    lower swatches, and a return to the neck colour below the sleeve.
    With weak or conflicting evidence the original body is left alone.
    """
    if not {'front','back'}<=cv.keys():
        return None
    x,_,z = X.T/scale
    x,y = abs(x),1000-z
    neck = labels=='neck'
    arm = np.isin(labels,['upper_arm','forearm'])
    leg = np.isin(labels,['thigh','shin'])
    torso = np.isin(labels,['torso','chest','pelvis','glutes','neck','shoulder'])
    if any(m.sum()<40 or np.ptp(y[m])<12 for m in (neck,arm,leg,torso)):
        return None
    def sample(c,columns,rows):
        u,v = np.broadcast_arrays(columns,rows)
        i,j = c.uv(u,v)
        i = np.rint(i).astype(int).clip(0,c.mask.shape[1]-1)
        j = np.rint(j).astype(int).clip(0,c.mask.shape[0]-1)
        return np.median(c.img[j,i],axis=1),np.mean(c.mask[j,i],axis=1)>.8
    def transition(c,columns,rows):
        # Use symmetric differences and group the plateau of an abrupt cut.
        value,valid = sample(c,columns,rows[:,None])
        if len(value)<16:
            return None
        delta = np.linalg.norm(value[6:]-value[:-6],axis=1)
        delta *= valid[6:]&valid[:-6]
        i = int(delta.argmax())+3
        if delta.max()<.15 or i<6 or i+6>=len(value):
            return None
        w = delta*(abs(np.arange(len(delta))+3-i)<=5)
        row = float(np.average(rows[3:-3],weights=w))
        i = int(round(row-rows[0]))
        if i<5 or i+5>=len(value):
            return None
        return row,value[i-5],value[i+5]
    def same(a,b):
        return np.linalg.norm(unit(a)-unit(b))<.085 and abs(a.mean()-b.mean())<.20
    def line(mask,rows):
        yd = np.arange(y[mask].min(),y[mask].max(),12)
        xm = [np.median(x[mask&(abs(y-t)<12)]) if (mask&(abs(y-t)<12)).any() else np.nan for t in yd]
        ok = np.isfinite(xm)
        return np.interp(rows,yd[ok],np.array(xm)[ok])
    nr = np.arange(int(np.percentile(y[neck],5)),int(np.percentile(y[neck],95))+24)
    wr = np.arange(329,526)
    sr = np.arange(max(215,int(y[arm].min())),min(440,int(y[arm].max())))
    if len(sr)<16:
        return None
    ax = line(arm,sr)
    lr = np.arange(610,900,28)
    lx = line(leg,lr)
    offsets = np.array([-7,-3,0,3,7])
    center = np.array([-16,-12,-8,-5,5,8,12,16])
    estimates = []
    for view in ('front','back'):
        c = cv[view]
        neck_rows = nr if not estimates else nr[abs(nr-estimates[0][0])<=14]
        collar = transition(c,center,neck_rows)
        waist = transition(c,center,wr)
        if collar is None or waist is None:
            return None
        a,skin,shirt = collar
        b,other,lower = waist
        if (not same(shirt,other) or same(skin,shirt) or same(skin,lower)
                or np.linalg.norm(unit(skin)-unit(shirt))<.09):
            return None
        for sign in (-1,1):
            sleeve = transition(c,sign*(ax[:,None]+offsets),sr)
            if sleeve is None or not same(sleeve[1],shirt) or not same(sleeve[2],skin):
                return None
            legs,valid = sample(c,sign*(lx[:,None]+offsets),lr[:,None])
            if valid.mean()<.9 or not same(np.median(legs,axis=0),lower):
                return None
            estimates.append([a,b,sleeve[0]])
    if np.any(np.ptp(estimates,axis=0)>9):
        return None
    a,b,s = np.mean(estimates,axis=0)
    slope = np.clip(np.diff(np.interp([s-35,s+35],sr,ax))[0]/70,-.65,.65)
    hem = s-slope*(x-np.interp(s,sr,ax))
    shirt = (torso&(y>=a)&(y<b))|(arm&(y<hem))
    tights = (torso&(y>=b))|leg|(labels=='foot')
    return shirt,tights,dict(collar=round(a,2),waist=round(b,2),sleeve=round(s,2))


def band_tone(rgb,edge_distance,strength):
    """Suppress bleed at a cut line, retaining the painted interior ramp."""
    mid=np.median(rgb,axis=0)
    safe=np.clip(rgb,mid*.52,mid*1.34)
    if not strength:
        return mid*.69+safe*.31
    # Inside the garment the original modeling shadow carries most of its form.
    keep=.31+.58*smooth(np.clip(edge_distance/10,0,1))[:,None]
    return mid+(safe-mid)*keep


def tidy_knit(rgb,X,T,scale,shirt,tights):
    """Recover narrow contaminated edges from the same fabric locally.

    Correct bleed at the collar and sleeve, and isolated background hits in
    the gap between the legs. Preserve the interior drawing of both pieces.
    """
    x,_,z = X.T/scale
    for active in (shirt,tights):
        if not active.any():
            continue
        edge = np.zeros(len(X),bool)
        mixed = active[T]
        edge[T[mixed.any(1)&~mixed.all(1)].ravel()] = True
        u = np.flatnonzero(active)
        tone = np.median(rgb[u],axis=0)
        # A flat hole through a narrow slit has no drawing to preserve. Only
        # suppress very bright pixels if both legs are otherwise dark.
        dark = np.percentile(rgb[u].mean(1),90)<.42
        if active is tights and dark:
            slit = active&(abs(x)<12)&(z<520)&(z>310)
            suspect = slit&(rgb.mean(1)>max(.06,.64*tone.mean()))
            if suspect.any():
                beside = active&(abs(x)>12)&(abs(x)<21)&(z<500)&(z>340)
                if beside.any():
                    limit = np.median(rgb[beside],axis=0)*(.23+.72*smooth(abs(x[suspect])/12))[:,None]
                    rgb[suspect] = np.minimum(rgb[suspect],limit)
        # The raised seam lies halfway across adjacent vertices, so the
        # last row on the cloth side must keep the cloth's own colour.
        dirty = active&edge
        tint = (rgb[dirty].mean(1)/max(.02,tone.mean())).clip(.8,1.12)
        rgb[dirty] = .25*rgb[dirty]+.75*tone*tint[:,None]


def pigment(rgb, middle, turn, marks, *, material='cloth', seam=0., lip=0.,
            blush=0., lock=0., strength=1., steps=6, stroke=.105, folds=.26,
            shade=None, light=None, keep=.85, balance=True):
    """Retain the photograph's small drawing as a residual over a soft ramp.

    turn is broad signed relief. seam and lip are separate nonnegative masks,
    so highlights break up without darkening every outside edge of the model.
    """
    if strength==0 or material=='quiet' or not len(rgb):
        return rgb.copy()
    skin = material=='skin'
    lum = (middle @ LUMA)[:,None]
    if shade is None:
        warm = [.78,.61,.58] if skin else [.56,.45,.57]
        shade = ((lum+(middle-lum)*1.08)*np.array(warm,F)).clip(0,1)
    if light is None:
        bright = [1.19,1.15,1.12] if skin else [1.35,1.29,1.23]
        light = (middle*np.array(bright,F)+.006).clip(0,1)
    t = .5 + turn*folds + marks*stroke*(.25 if skin else 1.)
    if steps and not skin:
        # Strokes also push the boundary between tone steps.
        k = t*steps+.16*marks
        t = .55*t+.45*(np.floor(k)+smooth((k%1-.18)/.64))/steps
    t = np.clip(t,0,1)[:,None]
    laid = np.where(t<.5, shade+(middle-shade)*2*t, middle+(light-middle)*(t*2-1))
    laid += keep*(rgb-middle)
    # Compensate broad shifts; seam shadows and deliberate blush stay local.
    if balance:
        laid += (rgb-laid).mean(0)
    if skin:
        laid *= 1+np.asarray(blush)[...,None]*np.array([.08,-.046,-.048],F)
    elif material=='hair':
        laid *= (1+np.asarray(lock)[...,None])
    else:
        laid *= (1-.23*seam+.20*lip*smooth(.48+.72*marks))[:,None]
    return np.clip(rgb+strength*(laid-rgb),0,1)


def lock_tone(u, v):
    """Root to tip (0..1), signed cross-lock coordinate (-1..1)."""
    flank = smooth((abs(v)-.55)/.40)
    highlight = np.exp(-((u-.41-.11*np.sin(3*v))/.14)**2)
    taper = smooth((.96-u)/.06)
    rim = np.exp(-((u-.88)/.08)**2)*np.exp(-((abs(v)-.77)/.13)**2)
    return ((.29*highlight-.145*flank)*taper+.22*rim)


def sheet_axes(points, part):
    """Exact longitudinal and across coordinates of the laid strip grid.

    Strips precede any reduction. Their two optional cap vertices follow all
    rows. A mirrored pair consists of two consecutive independent strips.
    """
    hair = part['kind']=='lock'
    closed = not hair and part.get('closed',False)
    cols, caps = (22 if hair else 11), (0 if closed else 2)
    copies = 2 if part.get('mirror') else 1
    count = len(points)//copies
    if count*copies!=len(points) or (count-caps)%cols or count<cols*2+caps:
        return None
    d = np.zeros_like(points)
    band = np.zeros(len(points), F)
    for j in range(copies):
        start, end = count*j, count*(j+1)-caps
        rows = points[start:end].reshape(-1,cols,3)
        axis = rows.mean(axis=1)
        tangent = np.roll(axis,-1,0)-np.roll(axis,1,0) if closed else np.gradient(axis,axis=0)
        d[start:end] = np.repeat(unit(tangent),cols,axis=0)
        if caps:
            d[end:end+2] = unit(tangent[[0,-1]])
        if hair:
            t = np.r_[0,np.cumsum(np.linalg.norm(np.diff(axis,axis=0),axis=1))]
            u = t/max(t[-1],1.e-8)
            a = np.arange(cols)*2*np.pi/cols
            band[start:end] = lock_tone(u[:,None],np.cos(a)[None,:]).ravel()
    return d, band


def limb_axes(points, part, scale):
    """Follow the bone, including unusual bends and tube sleeves."""
    import dotkit
    path = dotkit.tube_line(part)[0].copy()
    path[:,2] = 1000-path[:,2]
    path *= scale
    path = path[np.unique(np.rint(np.linspace(0,len(path)-1,min(32,len(path)))).astype(int))]
    grad = unit(np.gradient(path,axis=0))
    distance = np.full(len(points),np.inf)
    direction = np.zeros_like(points)
    for i,vec in enumerate(np.diff(path, axis=0)):
        delta = points - path[i]
        t = np.clip((delta @ vec)/max(dot(vec,vec),1.e-12),0,1)
        delta -= t[:,None]*vec
        d = dot(delta,delta)
        use = d<distance
        distance[use] = d[use]
        direction[use] = grad[i] + t[use,None]*(grad[i+1]-grad[i])
    return direction


def surface(X,N,E,mean,rgb,labels,who,parts,cloth,scale,animal,settings,patches=None):
    """Return the painted surface and summary. Never re-shape the mesh.

    mean is the graph neighbourhood. A continuous edge between two skin
    labels is not a seam. A change of garment fabric is.
    """
    opts = config(settings)
    strength = opts['strength']
    result = rgb.copy()
    report = dict(strength=strength, mode=opts['mode'], settings=opts, changed=0, materials={})
    if strength == 0:
        return result,report
    names, ids = np.unique(labels,return_inverse=True)
    ids = ids.ravel()
    d = np.zeros_like(X)
    d[:,2] = -1
    lock = np.zeros(len(X),F)
    lock_owner = np.zeros(len(X),bool)
    keep = np.zeros(len(X), bool)
    for i,p in enumerate(parts):
        group = str(p.get('group',''))
        if (p['name'].rstrip("'") in opts['quiet'] or group in opts['quiet']
                or (group and kind(group)=='quiet')):
            keep[who==i] = True
        k = p.get('kind')
        if k not in ('tube','limb','lock','strap','ribbon'):
            continue
        selected = np.flatnonzero(who==i)
        if not len(selected):
            continue
        if k in ('tube','limb'):
            if len(p.get('dots',())) or '_line' in p:
                d[selected] = limb_axes(X[selected],p,scale)
        else:
            if k=='lock':
                lock_owner[selected] = True
            coords = sheet_axes(X[selected],p)
            if coords is not None:
                d[selected],lock[selected] = coords
    d = tangent(d,N)
    d = tangent(unit(.54*d+.46*mean(d)),N)
    # Neighbour averages give signed relief at two physical scales.
    Y = X.copy()
    narrow = dot(X-mean(Y),N)
    for _ in range(5):
        Y += .66*(mean(Y)-Y)
    turn = np.tanh(dot(X-Y,N)/.0018)
    seam = np.zeros(len(X), F)
    boundaries = E[cloth[E[:,0]]!=cloth[E[:,1]]]
    seam[boundaries.ravel()] = 1.
    seam = np.maximum(seam,np.clip(-narrow/.0007,0,1))
    lip = np.clip(mean(seam[:,None])[:,0]*2.5-seam+np.maximum(narrow/.001,0),0,1)
    # A sleeve or waistband on a skin label takes its own material.
    middle = (.4*rgb+.6*mean(rgb)).astype(F)
    marks = strokes(X,d,.001*opts['width_mm'],.001*opts['length_mm'],opts['seed'],opts['mode'])
    for j,name in enumerate(names):
        mask = (ids==j)&~keep
        for tag in np.unique(cloth[mask]):
            key = kind(str(name),opts['quiet'],tag>0,animal)
            if key=='quiet':
                continue
            ii = np.flatnonzero(mask&(cloth==tag))
            if lock_owner[ii].all():
                key = 'hair'
            base = rgb[ii].astype(F)
            mid = middle[ii].copy()
            # Reduce blur at high-contrast painted marks and seams.
            residual = np.max(abs(mid-base),axis=1)
            mid += (base-mid)*smooth((residual-.025)/.12)[:,None]
            patch = (patches or {}).get(str(name))
            low,high = None,None
            if patch is not None:
                target, source = patch
                base = calibrate(base,target,source)
                mid = calibrate(mid,target,source)
                low,high = target[0],target[2]
            warm = 0.
            if key=='skin':
                # Smooth falloff at the ends of the forearm, middle of the
                # hand, and the boundary between the thigh and the shin.
                label = str(name).lower()
                if re.search(r'hand|knuckle|elbow|knee|forearm|upper_arm|thigh|shin',label):
                    height = X[ii,2]
                    run = (height-height.min())/max(np.ptp(height),1.e-6)
                    t = .45 if 'hand' in label else 1. if label in ('forearm','shin') else 0.
                    warm = np.exp(-((run-t)/.21)**2)
            result[ii] = pigment(base,mid,turn[ii],marks[ii],material=key,blush=warm,
                                 seam=seam[ii],lip=lip[ii],lock=lock[ii],strength=strength,
                                 shade=low,light=high,keep=.97,steps=opts['steps'],
                                 folds=opts['folds']*(.15 if key=='skin' else .24),
                                 stroke=opts['stroke']*(.074 if tag else .095))
            report['materials'][str(name)+('/'+str(tag) if tag else '')] = dict(
                type=key, samples=len(ii), palette=patch is not None,
                mean_delta=round(float(np.max(abs((result[ii]-rgb[ii]).mean(0)))),6))
    report['changed'] = int(np.count_nonzero(np.any(result!=rgb,axis=1)))
    return result,report




def nose_registration(P,labels,c):
    # The side image constrains depth. Front views drawn in perspective
    # can place the dark nose below that tip. Search for a dark patch that
    # is bounded on both sides by the brighter coat, excluding the lip.
    muzzle = P[labels=='muzzle']
    if len(muzzle)<100:
        return
    width = np.percentile(abs(muzzle[:,0]),95)
    tip = np.percentile(muzzle[:,1],1)
    row = np.median(muzzle[muzzle[:,1]<tip+.14*width,2])
    yi = row+width*np.linspace(-.40,.70,47)
    xi = np.linspace(-.60,.60,41)*width
    xx,yy = np.meshgrid(xi,yi)
    luma = c.at(c.img,xx,yy).mean(2)
    valid = c.at(c.mask,xx,yy)>.7
    mid = np.median(luma[:,14:27],axis=1)
    side = np.minimum(luma[:,1:7].mean(1),luma[:,-7:-1].mean(1))
    marked = (side-mid>.09)&valid.all(1)
    hits = np.flatnonzero(np.convolve(marked.astype(float),np.ones(5),'same')>=4)
    if len(hits)<6:
        return
    center = yi[hits[0]]+.26*width
    delta = np.clip(center-row,-.38*width,.45*width)
    weight = smooth((1.18-abs(P[:,0])/width)/.63)*smooth((1.28-abs(P[:,2]-row)/width)/.74)
    weight *= smooth((tip+width*1.4-P[:,1])/width)
    return delta,weight


def face_view(P,labels,landmarks):
    """Front-view feature priority in the overlapping part of two cameras.

    The same eye often appears at a different depth in profile. Suppress
    secondary eyelids only on the camera-facing part of the head. Occluded
    texels without frontal support must retain their profile projection.
    """
    if not landmarks or 'eye' not in landmarks:
        return np.zeros(len(P),F)
    ex,ey,rx,ry = landmarks['eye']
    dy = (P[:,2]-ey)/max(ry,1.)
    dx = (abs(P[:,0])-abs(ex))/max(rx,1.)
    window = smooth((4.2-abs(dx))/1.75)*smooth((3.7-abs(dy))/1.45)
    return np.isin(labels,['eye','nose','mouth','head','muzzle'])*window



def hem_colors(rgb,ids,offsets,tag):
    """Keep fabric and skin colors distinct even when they share a vertex.

    Choose the prevailing group on each polygon, with the same tie policy
    as the material assignment. Interpolate mismatched corners from the
    matching portion of that face. Never sample across a disconnected layer.
    """
    counts = np.diff(np.r_[offsets,len(ids)])
    labels = tag[ids]
    mixed = np.maximum.reduceat(labels,offsets)!=np.minimum.reduceat(labels,offsets)
    if not mixed.any():
        return None,0
    corners = rgb[ids].copy()
    chosen = np.zeros(len(counts),labels.dtype)
    for k in np.unique(labels[np.repeat(mixed,counts)]):
        yes = np.add.reduceat((labels==k).astype(int),offsets)*2>=counts
        chosen[yes] = k
    correct = labels==np.repeat(chosen,counts)
    support = np.add.reduceat(correct.astype(int),offsets)
    total = np.add.reduceat(corners*correct[:,None],offsets,axis=0)
    bad = ~correct & np.repeat(support>0,counts)
    face = np.searchsorted(offsets,np.flatnonzero(bad),side='right')-1
    corners[bad] = total[face]/support[face,None]
    return corners,int(bad.sum())
