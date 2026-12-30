"""Semantic registration in DotSculpt canvas coordinates. Only NumPy is needed.
Part owners constrain inference, and artist/vision annotations take precedence.
"""
import json
from pathlib import Path
import numpy as np

PRIOR = json.loads(Path(__file__).with_name('anatomy.json').read_text(encoding='utf-8'))
VIEWS = {'front': (0, 1, -1), 'back': (0, 1, 1), 'side': (1, 0, 1)}


def config(folder, overrides, defaults=None):
    path = Path(folder)/'recognition.json'
    opts = json.loads(path.read_text(encoding='utf-8-sig')) if path.exists() else {}
    if not isinstance(opts, dict):
        raise ValueError('recognition.json must contain an object.')
    if defaults:
        from direction import merge
        opts = merge(defaults, opts)
    opts = dict(opts, **overrides)
    if opts.get('mode', 'auto') not in ('auto', 'humanoid', 'quadruped', 'parts'):
        raise ValueError('mode must be auto, humanoid, quadruped or parts.')
    if opts.get('form','fit') not in ('soft','fit','strong'):
        raise ValueError('form must be soft, fit or strong.')
    if opts.get('chest','auto') not in ('auto','flat','rounded','off'):
        raise ValueError('chest must be auto, flat, rounded or off.')
    for key,maximum in [('bulge',1.),('muscle',1.),('chest_gap',100.)]:
        n = opts.get(key,0.)
        if not isinstance(n,(int,float)) or not 0<=n<=maximum:
            raise ValueError(f'{key} must be a number in 0..{maximum}.')
    for key in ('maps','multiview','skirts','plume'):
        if key in opts and not isinstance(opts[key],bool):
            raise ValueError(key+' must be true or false.')
    def valid(name):
        return isinstance(name, str) and name.strip() and len(name.encode()) <= 57 and '\0' not in name
    if opts.keys() & {'landmarks','feet','sculpt','relief_mm','paw_digits'}:
        from direction import annotations, profile
        annotations({k:opts[k] for k in ('landmarks','feet','sculpt','paw_digits') if k in opts})
        profile({'relief_mm':opts.get('relief_mm',0)})
    labels, regions = opts.get('aliases', {}), opts.get('regions', [])
    if not isinstance(labels, dict) or not all(valid(k) and valid(v) for k, v in labels.items()):
        raise ValueError('aliases must map part names to short labels.')
    if not isinstance(regions, list):
        raise ValueError('regions must be a list.')
    for r in regions:
        if not isinstance(r, dict) or not valid(r.get('name')) or not VIEWS.keys() & r.keys():
            raise ValueError('Each region needs a short name and at least one view.')
        for v in VIEWS.keys() & r.keys():
            a = np.asarray(r[v], float)
            if a.shape != (4,) or not np.isfinite(a).all() or min(a[2:]) <= 0:
                raise ValueError(v + ' region must be [center, row, radius, heightRadius].')
    if not isinstance(opts.get('protect', []), list) or not all(map(valid, opts.get('protect', []))):
        raise ValueError('protect must be a list of names.')
    masks, palette = opts.get('masks',{}),opts.get('palette',{})
    if (not isinstance(masks,dict) or not masks.keys()<=VIEWS.keys() or
            not all(isinstance(v,str) and v for v in masks.values())):
        raise ValueError('masks maps view names to registered PNG filenames.')
    if masks:
        if not isinstance(palette,dict) or not 1<=len(palette)<=64:
            raise ValueError('masks need a palette of 1 to 64 RGB colours.')
        for code,name in palette.items():
            if len(code)!=6 or any(c not in '0123456789abcdefABCDEF' for c in code) or not valid(name):
                raise ValueError('palette maps six-digit RGB codes to part labels.')
    return opts


def posterior(zone, t):
    prior = PRIOR[zone]
    table = np.array(prior['table'])
    s = np.clip(t, 0, 1)*(len(table)-1)
    i = np.minimum(s.astype(int), len(table)-2)
    probs = table[i]+(table[i+1]-table[i])*(s-i)[:, None]
    return np.array(prior['labels'])[probs.argmax(1)], probs.max(1)


def head_frame(parts, P, ids):
    rings = next((np.array(p.get('rings', []), float) for p in parts if p['name']=='head'), None)
    if rings is not None and rings.size:
        return rings[0, 0], rings[-1, 0], np.max(rings[:, 2]-rings[:, 1])/2
    q = P[ids]
    return q[:, 2].min(), q[:, 2].max(), np.ptp(q[:, 0])*.5


def landmarks(frame, front=None, face=None):
    top, bottom, w = frame
    h = max(bottom-top, 1.)
    result = {}
    for name, (x, y, sx, sy) in PRIOR['landmarks'].items():
        result[name] = np.array([x*w, top+y*h, max(1., sx*w*1.85), max(1., sy*h*1.75)])
    # Paired high contrast near the expected eyelids. Reject the hairline and
    # one-sided highlights. Weak evidence keeps the anatomical estimate.
    if front is not None and w > 8:
        x, y, _, _ = result['eye']
        X, Y = np.meshgrid(x+np.linspace(-.14,.14,17)*w, y+np.linspace(-.09,.09,27)*h)
        def contrast(s):
            def sample(a, b):
                return front.at(front.img, s*(X+a*w), Y+b*h).mean(axis=-1)
            return np.minimum(sample(-.13, .045), sample(.13, .045))-sample(0, 0)
        score = np.minimum(contrast(1), contrast(-1))
        score -= .12*(((X-x)/(.14*w))**2+((Y-y)/(.09*h))**2)
        peak = np.unravel_index(np.argmax(score), score.shape)
        if score[peak] > .1:
            result['eye'][:2] = X[peak], Y[peak]
    if face and 'eye' in face:
        result['eye'] = np.asarray(face['eye'][:4], float)
        for name in ['nose','mouth']:
            if name in face:
                result[name][1] = face[name][-1]
                result[name][3] *= .72
    return result


def mask_region(P, normals, r):
    """Intersection of ellipses, clipped to the visible surface for one view.
    Multiple views specify a 3D volume, so an occluded flank is still selectable.
    """
    views = VIEWS.keys() & r.keys()
    active = np.ones(len(P), bool)
    for v in views:
        i, j, sign = VIEWS[v]
        u, y, a, b = r[v]
        column = P[:, i]
        if r.get('mirror') and i == 0:
            column, u = abs(column), abs(u)
        active &= ((column-u)/a)**2 + ((P[:, 2]-y)/b)**2 <= 1
        if len(views)==1:
            depth = sign*P[:, j]
            if v=='side' and r.get('mirror'):
                depth = abs(depth)
            cells = np.floor(P[:, [i,2]]/5).astype(np.int64)
            cells -= cells.min(axis=0)
            _, key = np.unique(cells[:, 0]*(1+cells[:, 1].max())+cells[:, 1], return_inverse=True)
            front = np.full(key.max()+1, -np.inf)
            np.maximum.at(front, key, depth)
            active &= depth >= front[key]-10
            facing = normals[:,j]*sign
            active &= (abs(facing) if v=='side' and r.get('mirror') else facing) > -.05
    return active


def classify(P, N, who, parts, options, front=None, face=None, votes=None):
    source = [p['name'].rstrip("'") for p in parts]
    # Cuts or unowned surface vertices have no positive part owner.
    raw = np.array(source+['unknown'])[np.where((who>=0)&(who<len(source)), who, len(source))]
    labels = raw.astype(object)
    trust = np.where(raw=='unknown', 0., .95)
    x, d, y = P.T
    points = {}
    notes = []
    # Baseline reconstruction keeps only geometric ownership and explicit
    # masks. Do not use the learned body tables or facial landmark template.
    if options['mode']=='humanoid' and not options.get('_no_prior'):
        def assign(mask, name, weight):
            labels[mask] = name
            trust[mask] = weight
        def infer(zone, ids, start, end):
            if ids.any() and end > start+1:
                result, conf = posterior(zone, (y[ids]-start)/(end-start))
                assign(ids, result, conf*.9)
        arm, leg, body = raw=='arm', raw=='leg', raw=='torso'
        # Pectoral plates share the torso surface. Record them as the
        # chest just like the paired rounded volumes, only on the front.
        for i,p in enumerate(parts):
            if p.get('pectorals'):
                peak,radius,_ = p['pectorals']
                plate = (who==i) & (N[:,1]<-.26) & (abs(y-peak)<radius)
                assign(plate,'chest',.84)
        if arm.any():
            a, b = np.percentile(y[arm], [.2,99.9])
            if np.any(np.char.startswith(raw,'hand.')):
                # These dots end at the wrist, not the fingertips.
                b = a+(b-a)/.76
            infer('arm', arm, a, b)
            assign(np.char.startswith(raw,'hand.'), 'hand', .95)
            # The deltoid straddles the smooth union between trunk and arm.
            root = abs(x[arm & (y<a+.15*(b-a))])
            if len(root):
                assign(body & (abs(x)>.64*np.median(root)) & (y<a+.14*(b-a)), 'shoulder', .78)
        if leg.any():
            foot = raw=='foot'
            end = np.max(y[leg|foot])
            base = np.min(y[leg])
            fork = np.max(y[body]) if body.any() else base
            fork = np.clip(fork, base, base+.24*(end-base))
            infer('leg', leg, base, end)
            if foot.any():
                assign(leg & (labels=='foot') & (y<np.min(y[foot])), 'shin', .8)
            hip = (body|leg) & (abs(y-fork)<.14*(end-base))
            if hip.any():
                width = max(np.percentile(abs(x[hip]), 99),1.)
                z = (y-fork)/width
                depth = (d-np.min(d[hip]))/max(np.ptp(d[hip]),1.)
                features = np.column_stack((abs(x)/width, z, depth))
                region = PRIOR['rear']
                dist = np.linalg.norm((features-region['center'])/region['sigma'],axis=1)
                assign(body & (z>-.98), 'pelvis', .76)
                posterior_hip = (leg|body) & (dist<2.6) & (N[:,1]>.1)
                assign(posterior_hip, 'glutes', .9-.1*dist[posterior_hip])
        head = raw=='head'
        if head.any():
            frame = head_frame(parts, P, head)
            top, chin, w = frame
            points = landmarks(frame, front, face)
            points.update({k:np.array(v,float) for k,v in options.get('landmarks',{}).items()})
            assign(body & (y < chin+.25*(chin-top)) & (abs(x)<w*.73), 'neck', .8)
            for key, (ex,ey,rx,ry) in points.items():
                radius = ((abs(x)-ex)/max(rx,.5))**2+((y-ey)/max(ry,.5))**2
                hit = head & (N[:,1]<-.30) & (d<np.median(d[head])) & (radius<1.2)
                assign(hit, key, .8-.22*radius[hit])
        else:
            notes.append('No head owner. Face landmarks skipped.')
    if options['mode']=='quadruped' and front is not None and np.any(raw=='head'):
        head = raw=='head'
        eye = options.get('landmarks',{}).get('eye')
        eye = np.asarray(eye,float) if eye is not None else animal_eyes(P,head,front)
        if eye is not None:
            ex,ey,rx,ry = eye
            hit = head & (N[:,1]<-.25) & (((abs(x)-ex)/rx)**2+((y-ey)/ry)**2<=1.)
            if hit.any():
                labels[hit], trust[hit], points['eye'] = 'eye',.68,eye
    if votes is not None:
        predicted, confidence = votes
        select = confidence>.48
        labels[select] = predicted[select]
        trust[select] = confidence[select]
        notes.append(f'Mask votes assigned {int(select.sum())} vertices before overrides.')
    for k, v in options.get('aliases', {}).items():
        hit = raw==k
        if not hit.any():
            notes.append('Unmatched owner: '+k)
        labels[hit], trust[hit] = v, 1.
    for r in options.get('regions', []):
        hit = mask_region(P, N, r)
        if not hit.any():
            notes.append('Region missed the surface: '+r['name'])
        labels[hit], trust[hit] = r['name'], 1.
    names, ids = np.unique(labels.astype(str), return_inverse=True)
    return names, ids, trust, points, notes


def cleanup(P, T, E, names, ids, trust, options, parts, who, auto, points=None, refine=None):
    """Constrained graph fairing. Smooth joins, respect delicate features and
    fixed controls. Reject any displacement that flips a triangle.
    """
    from kit import around
    labels = names[ids]
    nb = around(E, len(P))
    factor = np.array([{'eye':.15, 'nose':.22, 'mouth':.12, 'hand':.5,
                        'ear':.27, 'tail':.52, 'fore_paw':.54, 'hind_paw':.54, 'foot':.56,
                        'shoulder':.92, 'glutes':.88}.get(k,.78) for k in names])[ids]
    factor *= .55+.45*trust
    border = E[ids[E[:, 0]]!=ids[E[:, 1]]]
    factor[border.ravel()] *= .95 if auto else .72
    factors = factor[:, None]
    locked = np.isin(labels, options.get('protect', []))
    locked |= np.isin(who, [i for i,p in enumerate(parts) if not p.get('fit',True) or p.get('mold_pins')])
    # Open authored sheets retain their exact boundaries.
    n = len(P)
    u = T[:,[1,2,0]]
    keys, count = np.unique(np.minimum(u,T)*np.int64(n)+np.maximum(u,T), return_counts=True)
    rim = keys[count!=2]
    locked[rim//n] = True
    locked[rim%n] = True
    factors[locked] = 0
    Q = P.copy()
    for _ in range(19 if auto else 4):
        Q += .62*factors*(nb(Q)-Q)
        Q -= .39*factors*(nb(Q)-Q)
    if auto and options['mode']=='humanoid':
        seat = next((p['seat'] for p in parts if p.get('seat')),None)
        if seat:
            _,fold,width = seat
            support = np.isin(labels,['glutes','thigh','pelvis'])
            strength = .6*np.exp(-((Q[:,2]-fold)/(.7*width))**2)*support
            # Fair the two front joins more broadly than the rear fold.
            # Only diffuse across the connected mesh, never through the gap.
            x,d,y = Q.T
            u = abs(x)/max(1.,width)
            front = np.clip((-d/width-.15)*3.,0.,1.)
            join = np.exp(-((y-fold+.48*width)/(.36*width))**2)*support
            join *= front*np.exp(-((u-.4)/.52)**4)
            region = (strength+.18*join)[:,None]*factors
            for _ in range(9):
                Q += region*(nb(Q)-Q)
            # Smooth the change in slope, keeping the central fold and
            # side silhouette in place.
            for _ in range(22):
                Q[:,1] += .72*join*factor*(nb(Q[:,1:2])[:,0]-Q[:,1])
    limits = np.full(n, 4. if auto else .75)
    if auto and points is not None:
        from kit import normals
        Q[:,1] += sculpt(Q,-normals(Q,T),labels,points,nb,options['mode'],parts,options)
        Q[locked] = P[locked]
        limits[labels=='glutes'] = 6.
    if refine is not None:
        refine(Q,T,labels,nb)
    limits[locked] = 0
    for i, part in enumerate(parts):
        if 'fit_limit' in part and not auto:
            limits[who==i] = min(.75, part['fit_limit'])
    delta = Q-P
    delta *= np.minimum(1., limits/np.maximum(np.linalg.norm(delta,axis=1),1e-10))[:,None]
    def area(X):
        return np.cross(X[T[:,1]]-X[T[:,0]], X[T[:,2]]-X[T[:,0]])
    initial = area(P)
    for _ in range(10):
        bad = np.einsum('ij,ij->i', initial, area(P+delta))<=0.
        if not bad.any():
            break
        delta[T[bad].ravel()] *= .5
    else:
        delta.fill(0.)
    return P+delta, int(len(rim)), int((count>2).sum())


def animal_eyes(P, head, front):
    """Seek two matching dark eye marks on the muzzle side of a four-legged head."""
    q = P[head]
    w = np.percentile(abs(q[:,0]),98)
    low,high = np.percentile(q[:,2],[5,95])
    if w<8 or high-low<12:
        return
    X,Y = np.meshgrid(np.linspace(.27,.72,21)*w,np.linspace(low+.20*(high-low),low+.67*(high-low),36))
    radius = .11*w
    def contrast(s):
        def lum(x,y):
            return front.at(front.img,s*x,y).mean(-1)
        center = lum(X,Y)
        return (lum(X,Y-1.8*radius)+lum(X,Y+1.8*radius))*.5-center
    score = np.minimum(contrast(1),contrast(-1))
    if score.max()<.07:
        return
    idx = np.unravel_index(score.argmax(),score.shape)
    return np.array([X[idx],Y[idx],radius*1.55,radius])


def sculpt(Q, N, labels, points, nb, mode, parts=(), options=None):
    """Localized, image-registered shape residuals, limited again by cleanup().
    Use a smooth support field so no boundary becomes a hard step."""
    x,d,y = Q.T
    def envelope(*keys):
        w = np.isin(labels, keys).astype(float)[:,None]
        for _ in range(5):
            w = .3*w+.7*nb(w)
        return w[:,0]
    front = np.clip(-N[:,1]*1.6,0.,1.)
    delta = np.zeros(len(Q))
    if 'eye' in points:
        ex,ey,rx,ry = points['eye']
        u,v = (abs(x)-ex)/rx,(y-ey)/ry
        dist = u*u+v*v
        lids = np.exp(-((np.sqrt(dist)-.85)/.24)**2)
        bulb = np.exp(-1.85*dist)
        # Recess the socket, raise the eyeball and lower the brow ridge.
        delta += front*envelope('eye','head')*ry*(
            .32*np.exp(-.63*dist)-.36*bulb+.09*lids-.19*np.exp(-u*u-(v+1.34)**2/.3))
    if mode=='quadruped':
        ear = next((p for p in parts if p['name']=='ear'),{})
        if ear.get('view')=='side' and ear.get('dots'):
            rows = np.array(ear['dots'][::-1],float)
            if rows.shape[1]>=5 and np.all(np.diff(rows[:,1])>0):
                t = (y-rows[0,1])/max(np.ptp(rows[:,1]),1)
                w = np.interp(y,rows[:,1],rows[:,4])
                u = (abs(x)-np.interp(y,rows[:,1],rows[:,3]))/np.maximum(w,1)
                inside = np.exp(-((t-.53)/.30)**4)
                concha = np.exp(-(u/.57)**4)-.34*np.exp(-((abs(u)-.71)/.17)**2)
                delta += front*envelope('ear')*inside*concha*np.minimum(5.,w*.2)
        snout = next((p for p in parts if p['name']=='muzzle'),{})
        if snout.get('view')=='side' and snout.get('dots'):
            nose = np.array(snout['dots'][0],float)
            if len(nose)>=5 and min(nose[2],nose[4])>0:
                u,v = abs(x)/nose[4],(y-nose[1])/nose[2]
                rim = np.exp(-((np.hypot(u,v+.09)-.72)/.14)**2)
                nostril = np.exp(-((u-.28)/.15)**2-((v-.04)/.15)**2)
                delta += front*envelope('muzzle')*(2.3*rim+3.7*nostril)
    if mode=='humanoid':
        trunk = next((p for p in parts if p['name']=='torso'), {})
        if options and options.get('muscle') and trunk.get('rings'):
            rows = np.asarray(trunk['rings'],float)
            h = np.ptp(rows[:,0])
            lo,hi = rows[0,0]+h*.42, rows[0,0]+h*.71
            width = max(2.,np.interp((lo+hi)*.5,rows[:,0],rows[:,2]))
            a = abs(x)/width
            tone = .91*np.exp(-(a/.072)**2)+.34*np.exp(-((a-.51)/.115)**2)
            depth = min(1.,1./options.get('_height_m',1.7))*options['muscle']
            delta += front*envelope('torso','pelvis')*tone*depth*np.sin(
                np.pi*np.clip((y-lo)/max(hi-lo,1.),0.,1.))**2
        if 'mouth' in points:
            _,my,mw,mh = points['mouth']
            u,v = x/mw,(y-my)/mh
            delta += front*envelope('mouth','head')*np.exp(-2*u*u)*mh*(
                .23*np.exp(-((v+.19*u*u)/.26)**2)-.17*np.exp(-((v-.43)/.42)**2))
        glutes = labels=='glutes'
        if glutes.sum()>60 and not trunk.get('seat'):
            center = np.median(abs(x[glutes]))
            height = np.median(y[glutes])
            r = max(center,10)
            u,v = abs(x)/r,(y-height)/r
            rear = np.clip(N[:,1]*1.28,0.,1.)
            # The side-view profile gives the full depth at each cheek,
            # while a single loft tends to put the maximum at the midline.
            w = envelope('glutes','pelvis','thigh')
            delta += w*rear*r*np.exp(-v*v)*(.093*np.exp(-((u-1)/.60)**2)
                      -.146*np.exp(-(u/.32)**2))
    return delta


def quad_faces(X, T, ids):
    """Re-pair the long runs of split VDB cells. Keep refinement, hard
    angles and label seams triangular. Neither positions nor UVs are fitted.
    Returns (quads, unpaired triangles) with the source winding.
    """
    n = np.int64(len(X))
    diag = T[:,0]*n+T[:,2]
    groups = []
    used = np.zeros(len(T),bool)
    # The VDB conversion emits the first triangles, then the second
    # triangles in identical order. Winding determines the shared edge.
    for u,v,other in [(1,2,0),(0,1,2)]:
        key = T[:,u]*n+T[:,v]
        perm = np.argsort(key)
        match = perm[key[perm].searchsorted(diag).clip(max=len(T)-1)]
        a = np.flatnonzero((key[match]==diag)&(match>np.arange(len(T)))&~used&~used[match])
        if not len(a):
            continue
        b = match[a]
        # Require repeated offsets. Irregular transitions and isolated
        # coincidences have no corresponding run of split cells.
        repeated = np.bincount(b-a)[b-a]>=6
        a,b = a[repeated],b[repeated]
        count = np.bincount(np.r_[a,b],minlength=len(T))
        q = np.column_stack((T[a],T[b,other]))
        ok = (count[a]==1)&(count[b]==1)&(np.ptp(ids[q],axis=1)==0)
        a,b,q = a[ok],b[ok],q[ok]
        if not len(a):
            continue
        p = X[q]
        e = np.roll(p,-1,axis=1)-p
        lengths = np.linalg.norm(e,axis=2)
        e /= np.maximum(lengths[:,:,None],1e-12)
        cross = np.cross(e,np.roll(e,-1,axis=1))
        sine = np.linalg.norm(cross,axis=2)
        unit = cross/np.maximum(sine[:,:,None],1e-12)
        # All four corner normals agree, and no corner is nearly flat.
        ok = (sine.min(axis=1)>.54)&(lengths.min(axis=1)>.24*lengths.max(axis=1))
        ok &= np.einsum('ijk,ik->ij',unit,unit[:,1]).min(axis=1)>.93
        used[a[ok]] = used[b[ok]] = True
        groups.append(q[ok])
    return (np.concatenate(groups) if groups else np.empty((0,4),np.int64)),T[~used]
