"""Image-guided proposals. These only run on empty projects, never on authored dots."""
import numpy as np
import autotrace as trace
import recognition


def describe(cv, flood, options):
    mode = options.get('mode', 'auto')
    if mode == 'auto':
        side = cv.get('side')
        ratio = np.ptp(np.flatnonzero(side.mask.any(0)))/side.Q/1000 if side is not None and side.mask.any() else 0
        mode = 'quadruped' if ratio>1.15 else 'humanoid'
    options['mode'] = mode
    if mode=='parts':
        raise ValueError('For parts mode, add named volumes in dots.json or parts/*.json.')
    if mode=='quadruped':
        return quadruped(cv, flood, options)
    if not options.get('_no_prior') and options.get('plume',True):
        import plume20
        result=plume20.propose(cv,flood,options)
        if result:return result
    import branches
    body, paths = branches.isolate(cv) if options.get('branches',True) else (cv,None)
    import drapery
    body,strip=drapery.isolate(body) if options.get('drapery',True) else (body,None)
    measures = {}
    parts, notes = trace.trace(body, flood, robust=True, measures=measures)
    options['face'] = human(parts, body, flood, notes, measures, options)
    if not paths and options.get('fringe',True):
        import fringe
        fringe.shape(parts,cv['front'],notes,options.get('face'))
    if strip:
        parts.append(strip)
        notes.append('Separated a hanging cloth strip from the body using side and rear colour. Check its attachment or set drapery=false.')
    if paths:
        branches.append(parts,paths,cv.get('side'))
        notes.append('Traced a branching crown. Check the mirrored tines and side depth.')
    return parts, notes


def human(parts, cv, flood, notes, measures, options):
    by = {p['name']:p for p in parts}
    side = cv.get('side')
    if side is not None:
        rows = trace.outlines(side, flood)
        profile = np.array([max(row,key=lambda p:p[1]-p[0]) if len(row) else [np.nan]*2 for row in rows])
        profile[160:670] = trace.profile(rows)[160:670]
        near, far = (trace.smooth(col, 5) for col in profile.T)
    skull = by['head']
    head = np.asarray(skull['rings'])
    w = head[:,2].max()
    top, chin = head[[0,-1],0]
    body = by['torso']
    trunk = np.array(body['rings'])
    # A true neck precedes the slope to the shoulders. Measure how quickly
    # the silhouette opens up, instead of turning the collar into the jaw.
    if 65<chin-top<255 and w>18:
        h = chin-top
        widths = trunk[:,2]
        root = np.flatnonzero(widths > .85*np.median(widths))
        if len(root):
            stop = min(chin+.31*h,max(chin+1., trunk[root[0],0]))
            for q in trunk:
                if q[0]>=stop:
                    break
                k = np.clip((q[0]-chin)/(stop-chin),0,1)**2.6
                radius = min(q[2], .46*w)
                q[1:3] = (1-k)*np.array([-radius,radius])+k*q[1:3]
                if side is not None:
                    i = min(999,max(round(q[0]),round(chin+.09*h)))
                    q[3:] = k*q[3:]+(1-k)*np.array([near[i], far[i]])
        # Use a single round crown instead of a tiny flat ring, then a jaw
        # taper. Limit fringe inflation over the lower face.
        for q in head:
            t = (q[0]-top)/h
            width = w*np.interp(t, [0,.2,.42,.58,.75,.88,1], [.85,.86,1,.93,.79,.66,.43])
            if t<.28:
                q[1:3] = [-.89*w,.89*w]
                m = np.interp(top+.24*h,head[:,0],head[:,3]+head[:,4])*.5
                q[3:] = [m-w,m+w]
            elif t>.45:
                q[1:3] = [-width,width]
                if side is not None:
                    i = int(q[0])
                    q[3] = .72*near[i]+.28*q[3]
                    q[4] = min(q[4], q[3]+width*2.35)
        skull.update(cap=[round(.285*h,2),round(.115*h,2)], rings=head.round(2).tolist(), blend=9)
    if 'arm' in by:
        p = by['arm']
        a = np.array(p['dots'])
        a[:,2] *= .95
        # Front silhouette width overstates thickness along inclined arms.
        a[:,4] = np.minimum(a[:,2]*1.03, a[:,4])
        a[0,2:5:2] *= .88
        # Let the deltoid curve over the end of the clavicle rather than
        # making an extra knob in the trapezius.
        a[0,0] = max(a[0,0], a[1,0]*.87)
        a[0,1] += 3
        if side is not None:
            # The shoulder is posterior to the chest. Monochrome images
            # cannot reliably separate arm from trunk by colour.
            a[:,3] = trace.smooth(a[:,3], 3)
            t = (a[:,1]-a[0,1])/max(1.,np.ptp(a[:,1]))
            a[:,3] += np.interp(t,[0,.29,.7,1],[.4,.64,.14,-.3])*a[:,4]
            arm_depth(a, cv['front'], side, near, far)
        p.update(dots=a.round(2).tolist(), blend=22)
        if len(a)>=9:
            # Find the wrist just before the hand opens up. Keep the
            # existing tube for silhouettes without a convincing wrist.
            start = round(.64*(len(a)-1))
            candidates = np.flatnonzero((a[:,1]>=a[start,1]) & (a[:,1]<=a[-1,1]-54)
                                        & (a[:,1]>=a[-1,1]-124))
            # Separated fingers are often narrower than the wrist. Demand
            # visible palm expansion below each candidate before ranking.
            candidates = [j for j in candidates if j<len(a)-2 and a[j+1:-1,2].max()>1.12*a[j,2]]
            wrist = candidates[np.argmin(a[candidates,2])] if len(candidates) else start
            gap = a[-1,1]-a[wrist,1]
            if candidates:
                x,y,r,d,_ = a[wrist]
                tip = a[-1]
                width = np.clip(2*a[wrist+1:-1,2].max(),gap*.33,gap*.46)
                if gap>93:
                    x,y,d = [u+.26*(v-u) for u,v in zip((x,y,d),a[wrist+1,[0,1,3]])]
                p['dots'] = a[:wrist+1].round(2).tolist()
                p['dots'][-1]=[x,y,r,d,r]
                parts.append(dict(name='hand',kind='hand',group='body',mirror=True,snap=False,
                                  wrist=[x,y,d],tip=[tip[0],tip[1]+tip[2],tip[3]],
                                  thumb=[x-width*.35,y+.48*gap,d-width*.35],
                                  width=round(width,2),wrist_r=round(r,2),turn=54,
                                  curl=.17,fit_limit=1.5))
                notes.append('Fingers inferred from the wrist and tip. Verify digit separation in close-up.')
    if 'leg' in by:
        leg = by['leg']
        rows = np.asarray(leg['rings'])
        y0, y1 = rows[0,0], trunk[-1,0]
        # Feather the upper thigh inside the pelvis, trading one envelope for
        # two ovals gradually. The old pair of caps left a horizontal shelf.
        if y1>y0+10:
            for q in rows:
                a = np.clip((q[0]-y0)/(y1-y0),0,1)
                q[1] -= (1-a)*q[2]*.12
                q[2] *= .85+.15*a
                d = q[3:].mean()
                q[3:] = d+(q[3:]-d)*(.76+.24*a)
            for q in trunk:
                a = np.clip((q[0]-y0)/(y1-y0),0,1)
                q[1:3] *= 1-.16*a**2
                d = q[3:].mean()
                q[3:] = d+(q[3:]-d)*(1-.15*a**2)
            body.update(cap=[8,round(.55*(y1-y0),2)], blend=20)
        if 'foot' in by and side is not None:
            foot = by['foot']
            shoe = np.array(foot['rings'])
            ankle, end = shoe[[0,-1],0].astype(int)
            # Foreshortened toes and a ground shadow can taper the last
            # two scanlines to a spike. Carry the ball of the foot through
            # the sole and let the cap round just its very edge.
            base = int(ankle+.69*(end-ankle))
            widths = np.interp(base,shoe[:,0],shoe[:,2]-shoe[:,1])
            for q in shoe:
                i = min(round(q[0]), round(ankle+.80*(end-ankle)))
                q[3:] = [near[i],far[i]]
                if q[0]>base:
                    mid = q[1:3].mean()
                    radius = max(.43*widths,(q[2]-q[1])*.5)
                    q[1:3] = [mid-radius,mid+radius]
            # Introduce the foot inside the ankle and follow the side view
            # through the instep. Don't carry toe depth up the shin.
            for q in rows:
                if q[0]>ankle-45:
                    i = min(round(q[0]),ankle)
                    q[3:] = [near[i],far[i]]
            shoe[0,1:3] = shoe[0,1:3].mean()+.84*(shoe[0,1:3]-shoe[0,1:3].mean())
            foot.update(rings=shoe.round(2).tolist(), cap=[8,4], blend=9)
            # A weak or oblique profile can hide the heel altogether.
            # Only fit a sole when both views support a long forefoot.
            span = np.ptp(shoe[:,1:3],axis=1)
            run = np.ptp(shoe[:,3:5],axis=1)
            if 30<end-ankle<115 and 1.45*span.max()<run.max()<270:
                center = shoe[:,1:3].mean(1)
                splay = np.clip(center[-2]-center[0],-.19*span.max(),.24*span.max())
                heel = np.clip(.93*span[1]/span.max(),.53,.88)
                rise = np.clip((far[end-12]-far[end-2])*.29,1.,.10*(end-ankle))
                bare = options.get('feet','auto')
                toe = .065 if bare=='bare' else 0.
                # Preserve the projected taper near the floor when it
                # spans multiple rows. Never follow a final shadow fleck.
                shoe[-1,1:3] = center[-1]+np.array([-.5,.5])*max(
                    .66*span.max(),min(span[-1],span[-2]))
                shoe[-1,3] = min(shoe[-2,3]+.07*run.max(),near[end-3])
                shoe[-1,4] = max(shoe[-2,4]-.13*run.max(),min(far[end-4],shoe[-2,4]))
                foot.update(sole=np.round([splay,heel,rise,toe],3).tolist(),
                            rings=shoe.round(2).tolist(),cap=[8,3])
                notes.append('Measured ankle and ball of foot. Review sole and toe exposure.')
            leg['cap'][1] = 13
        leg.update(rings=rows.round(2).tolist(), blend=13)
    if 'armpit' in measures:
        trunk = shoulders(by, parts, trunk, measures, side, options)
        if side is not None:
            exposed_arm(by['arm'], cv['front'], side, measures, near, far, notes)
            fit_hand(parts, cv['front'], side, near, far, measures, notes)
            chest(parts, trunk, measures, near, options, notes)
    if 'leg' in by:
        fit_leg(leg, measures, options, side)
        # A smooth union extends the pelvic cap into the gap. Leave room
        # for that transition above the first measured split.
        trunk[-1,0] = max(trunk[-2,0]+5., measures['split']-5.)
        body['blend'] = 15.
        if side is not None:
            fit_seat(body, trunk, measures, far, cv.get('back'), notes)
    body['rings'] = trunk.round(2).tolist()
    if side is not None:
        mantle=measures.get('mantle') and not options.get('_no_prior')
        face = face_profile(skull, cv, near, far, parts, notes, options.get('_no_prior',False),mantle)
        if face and mantle:
            mantle_fit(parts,body,skull,face,trace.outlines(side, flood))
        if face:
            for key,(x,y,rx,ry) in options.get('landmarks',{}).items():
                if key=='eye':
                    face[key] = [x,y,rx,ry]
                else:
                    face[key] = [x,y]
                    face[key+'_width'] = rx
            if not any(p['name']=='hair' for p in parts):
                ears(skull,face,cv['front'],parts,notes)
        return face


def limb_settings(options, segment):
    return dict(kind='limb', segment=segment, rows=True, form=options.get('form','fit'),
                bulge=options.get('bulge',.8))


def shoulders(by, parts, trunk, m, side, options):
    """Separate the collar slope, shoulder cap and exposed arm. Tracing from
    the armpit all the way back to the neck cuts away the outer deltoid."""
    arm = by['arm']
    neck, pit, ribs = m['neck'], m['armpit'], m['ribs']
    widest = m['widest']
    path = np.array(arm['dots'])
    hit = np.flatnonzero(widest[neck:pit] >= .81*ribs)
    if not len(hit) or pit-neck < 22 or path[-1,1] <= pit+6:
        arm.update(limb_settings(options,'arm'),rows=False)
        return trunk
    root = min(pit-12, max(neck+6, neck+int(hit[0])))
    # Horizontal arm widths in the picture already account for inclination.
    # Use those same horizontal sections for the loft. The apex starts
    # inside the collar and opens into the measured outline.
    radius = float(np.median((m['bx']-m['ax'])[pit:pit+24]))*.5
    radius = np.clip(radius, 4., .59*ribs)
    knots = sorted(set([root, root+4, *range(root+8,pit,11), pit, pit+6,
                        *path[path[:,1]>pit+9,1]]))
    hand = next((p for p in parts if p['kind']=='hand'), None)
    if hand:
        knots = sorted(set([*knots, hand['wrist'][1]-10]))
    out = []
    for y in knots:
        k = round(y)
        d, rd = [np.interp(y,path[:,1],col) for col in path[:,3:].T]
        t = min(1., (y-root)/max(1,pit-root))
        if y < pit:
            cap = np.sqrt(max(.14,1-max(0.,1-(y-root)/radius)**2))
            r = radius*(1.19-.19*t)*cap
            rd = min(np.interp(y,trunk[:,0],trunk[:,4]-trunk[:,3])*.38, r*1.06)
            x = widest[k]-r
            center = np.interp(y,trunk[:,0],trunk[:,3]+trunk[:,4])*.5
            d = t*d+(1-t)*center
        else:
            a,b = m['ax'][k],m['bx'][k]
            x, r = (a+b)*.5, (b-a)*.5
            if hand and y>knots[-1]-35:
                r += .65
            if y==knots[-1] and hand:
                x, r = path[-1,0], path[-1,2]
            # Conservative depth for unobservable muscle. In an exposed arm
            # the profile matcher has already allocated the measured depth.
            frac = (y-root)/(knots[-1]-root)
            if side is None:
                rd = r*np.interp(frac,[.3,.45,.52,.63,.9,1],[1.06,1.1,.96,1.12,.95,.81])
        out.append([x,y,max(r,1.),d,max(rd,1.)])
    out = np.asarray(out)
    for j in (3,4):
        # Ease the change from inferred to observed depth under the sleeve.
        out[2:-2,j] = np.convolve(out[:,j],[.1,.23,.34,.23,.1],'valid')
    arm.update(limb_settings(options,'arm'),dots=np.round(out,2).tolist(),
               cap=[5.,3.],blend=16.)
    # Track the neckline until it reaches the top of the cap. Widen the
    # support under the sleeve, tapering it where the armpit reappears.
    extra = np.arange(neck, root+12, 5)
    t = np.unique(np.r_[trunk[:,0],extra])
    trunk = np.column_stack((t,*[np.interp(t,trunk[:,0],v) for v in trunk[:,1:].T]))
    for q in trunk:
        y = q[0]
        if neck<=y<=pit:
            radius = ribs*np.interp(y,[neck,root,pit],[1.,1.,1.055])
            width = min(widest[round(y)],radius)
            q[1:3] = [-width,width]
    return trunk


def exposed_arm(arm, front, side, m, near, far, notes):
    """Recover a bare arm or contrasting sleeve even where it covers the
    chest in front view. Accept only a coherent track through both views.
    For monochrome, noisy or occluded arms keep the blended shoulder."""
    if not arm.get('rows'):
        return
    base = np.asarray(arm['dots'])
    top, end = base[[0,-1],1]
    ys = np.unique(np.r_[base[:,1], np.arange(top+8.,end-6.,12.)])
    q = np.column_stack([np.interp(ys,base[:,1],v) for v in base.T])
    measured = np.full((len(q),4),np.nan)
    for j,(x,y,r,d,rd) in enumerate(q):
        i = round(y)
        # The shoulder root overlaps the collar. Exclude the cap's first
        # row where that overlap leaves no reliable sample.
        if not 0<=i<len(near) or r<5 or y==top:
            continue
        sample = front.at(front.img,x+np.array([-.24,0,.24])*r,y)
        c = np.median(sample,axis=0)
        if np.max(np.linalg.norm(sample-c,axis=1))>.13 or np.linalg.norm(c-front.at(front.img,0.,y))<.32:
            continue
        u = np.arange(max(0.,x-1.9*r),x+1.6*r)
        v = np.arange(near[i],far[i])
        intervals = []
        for canvas,axis,center,radius in [(front,u,x,r),(side,v,d,rd)]:
            diff = np.linalg.norm(canvas.at(canvas.img,axis,y)-c,axis=1)
            options = [(axis[a:b].mean(),.5*(b-a)) for a,b in trace.runs(diff<.16)
                       if 1.3*radius<b-a<2.95*radius and abs(axis[a:b].mean()-center)<.68*radius]
            if len(options)!=1:
                break
            intervals.extend(options[0])
        if len(intervals)==4:
            measured[j] = intervals
    good = np.isfinite(measured[:,0])
    upper = ys<m['armpit']
    if np.count_nonzero(good & upper)<4 or good.mean()<.67:
        return
    # Do not let a mistaken swatch introduce a new notch. Retain the
    # original endpoint and taper the correction before each missing run.
    ready = np.convolve(good.astype(float),[.22,.56,.22],'same')*good
    ready *= np.clip((ys-top)/10.,0.,1.)*np.clip((end-ys)/14.,0.,1.)
    cols = [0,2,3,4]
    change = np.where(good[:,None],measured-q[:,cols],0.)
    for j in range(4):
        change[:,j] = np.convolve(change[:,j],[.13,.74,.13],'same')
    q[:,cols] += change*ready[:,None]
    arm.update(dots=q.round(2).tolist())
    notes.append(f'Arm sections recovered from {int(good.sum())} matching front and side rows.')


def fit_hand(parts, front, side, near, far, measures, notes):
    """From the contrasting hand in profile recover palm breadth and roll.
    Hidden or same-colour palms retain a conservative estimate."""
    hand = next((p for p in parts if p['kind']=='hand'), None)
    if hand is None:
        return
    x,y,d = hand['wrist']
    length = hand['tip'][1]-y
    # Side-on palms show only finger thickness in front. Even if matching
    # fails on a solid clay render, the two outside edges constrain roll.
    row = min(999, int(y+.68*length))
    finger_span = measures['bx'][row]-measures['ax'][row]
    hand['turn'] = round(np.clip(np.degrees(np.arctan2(.77*finger_span,hand['width'])),15.,54.),1)
    hand['width'] = round(max(hand['width'],.424*length),2)
    hand['palm_depth'] = 1.36
    hand['spread'] = .33
    if hand.get('wrist_r',0.)>.31*hand['width']:
        hand['round_wrist'] = True
    hand['turn'] = min(54.,hand['turn']+6.)
    arc = (measures['ax'][row]+measures['bx'][row])*.5 - (x*.32+.68*hand['tip'][0])
    hand['palm_arc'] = round(np.clip(arc,-.19*hand['width'],.19*hand['width']),2)
    observations = []
    for t in np.linspace(.22,.54,8):
        i = int(y+t*length)
        if not 0<=i<len(near):
            continue
        center = x+t*(hand['tip'][0]-x)
        color = front.at(front.img,center,i)
        if np.linalg.norm(color-front.at(front.img,0.,i))<.28:
            continue
        u = np.arange(near[i],far[i])
        match = np.linalg.norm(side.at(side.img,u,i)-color,axis=1)<.22
        candidates = [(a,b) for a,b in trace.runs(match)
                      if .22*length<b-a<.63*length and abs(u[a:b].mean()-d)<.42*length]
        if len(candidates)==1:
            a,b = candidates[0]
            observations.append([u[a:b].mean(),b-a])
    if len(observations)<4:
        return
    center,depth = np.median(observations,axis=0)
    if np.std(np.array(observations)[:,1])>.15*depth:
        return
    # Estimate breadth from orthogonal projections of an oval. The thumb
    # extends the palm outline, so don't count its full length twice.
    low = min(999,round(y+.68*length))
    a, b = measures['ax'][low],measures['bx'][low]
    wf = min(hand['width']*.93,max(.2*length,1.10*(b-a)))
    width = np.clip(np.hypot(wf,depth*.94)/1.08,.33*length,.56*length)
    roll = np.degrees(np.arctan2(wf*.86,depth))
    arc = np.clip((a+b)*.5-(x*.35+.65*hand['tip'][0]),-.17*width,.17*width)
    hand.update(width=round(width,2),turn=round(roll,1),palm_arc=round(arc,2),
                palm_depth=1.05,spread=.235)
    hand['tip'][2] = round(d+np.clip(1.5*(center-d),-.26*length,.26*length),2)
    hand['tip'][0] += .6*arc
    hand['thumb'][0] = round(x-.17*width,2)
    hand['thumb'][1] = round(y+.50*length,2)
    hand['thumb'][2] = round(center-.45*depth,2)
    notes.append(f'Palm roll inferred from {len(observations)} contrasting profile rows.')


def chest(parts, trunk, m, near, options, notes):
    """A pair of shallow supported plates or rounded volumes blended into
    the rib cage. Find the profile maximum relative to the local waist."""
    mode = options.get('chest','auto')
    neck, hip = m['neck'], trunk[-1,0]
    span = hip-neck
    if mode=='off' or not 175<span<520:
        return
    search = np.arange(int(neck+.18*span),int(neck+.42*span))
    peak = int(search[np.argmin(near[search])])
    half = np.interp(peak,trunk[:,0],trunk[:,2])
    if half<18:
        return
    window = int(min(.15*span,.83*half))
    shoulder, waist = peak-window, peak+window
    rise = min(near[shoulder],near[waist])-near[peak]
    if mode=='auto':
        mode = 'rounded' if rise>.125*half else 'flat'
    rounded = mode=='rounded'
    gap = np.clip(options.get('chest_gap',.045*half),0.,.38*half)
    ry = np.clip(np.count_nonzero(near[shoulder:waist] < near[peak]+max(2.,rise*.67))*.62,
                 .45*half,.69*half)
    if not rounded:
        # A shallow pectoral should follow the chest wall. Ellipsoids here
        # produce the same round silhouette as a prominent bust.
        torso = next(p for p in parts if p['name']=='torso')
        torso['pectorals'] = [peak,round(ry,2),round(gap,2)]
        notes.append(f'Chest flat, profile peak row {peak}.')
        return
    center = half*.438
    rx = center+.054*half-gap*.5
    rd = half*.51
    depth = np.clip(rise*.49,.073*half,.23*half)
    recess = depth*np.exp(-((trunk[:,0]-peak)/(.88*ry))**2)
    trunk[:,3] += recess
    parts.append(dict(kind='ball',name='chest',group='body',mirror=True,snap=False,
                      at=np.round([center,peak-ry*.09,near[peak]+rd],2).tolist(),
                      size=np.round([rx,ry,rd],2).tolist(),
                      pitch=4, lean=-5, drop=.1,
                      blend=18.,blend_below=8.,fit_limit=2.))
    notes.append(f'Chest {mode}, profile peak row {peak}, '
                 +('artist spacing.' if 'chest_gap' in options else 'spacing estimated. Verify the front view.'))


def fit_leg(leg, m, options, side):
    """The mask controls the knee and inner thigh. Trust a coherent gap,
    preserving the ankle and hip blends from the original trace."""
    rows = np.asarray(leg.pop('rings'))
    split = m['split']
    for q in rows:
        i = round(q[0])
        # Let the observed daylight between the legs open at the right
        # level. The smooth union of the two lofts can bridge a 6-unit gap.
        if split-32<i<split+36:
            q[1] += 4.*np.exp(-((i-split)/23.)**2)
        if split+8<=i<rows[-1,0]-32:
            a,b = m['inner'][i],m['outer'][i]
            if .76 < (b-a)/(q[2]-q[1]) < 1.27:
                q[1:3] += .75*(np.array([a,b])-q[1:3])
    dots = np.column_stack(((rows[:,1]+rows[:,2])/2,rows[:,0],(rows[:,2]-rows[:,1])/2,
                            (rows[:,3]+rows[:,4])/2,(rows[:,4]-rows[:,3])/2))
    if side is None:
        fraction = (dots[:,1]-dots[0,1])/np.ptp(dots[:,1])
        dots[:,4] = dots[:,2]*np.interp(fraction,[0,.19,.46,.66,1],[.93,1.1,1.04,1.15,.96])
    leg.update(limb_settings(options,'leg'),dots=dots.round(2).tolist(),blend=16.)
    leg['cap'][0] = 37


def fit_seat(body, trunk, m, far, back, notes):
    """Constrain the two rear lobes by one continuous pelvic surface.
    Use separation in the back as a lower limit on the gluteal fold."""
    fork = int(m['split'])
    width = np.max(trunk[trunk[:,0]>fork-115,2])
    fold = fork
    if back is not None:
        rows = np.arange(max(0,fork-65),min(fork+45,1000))
        test = np.array([0,.46*width,-.46*width])
        mask = back.at(back.mask, test[None,:],rows[:,None])>.5
        valid = trace.runs(~mask[:,0]&mask[:,1]&mask[:,2])
        hit = [rows[a] for a,b in valid if b-a>=10]
        if hit:
            fold = int(hit[0])
    edge = max(0,int(fold-1.2*width))
    if width<24 or fold-edge<28:
        return
    peak = int(np.clip(edge+np.argmax(far[edge:fold]), fold-.95*width,fold-.37*width))
    body['seat'] = [peak,fold,round(width,2)]
    notes.append(f'Seat profile peak row {peak}, estimated lower fold {fold}.')


def arm_depth(path, front, side, near, far):
    # Locate a bare arm or a contrasting sleeve in the side image using the
    # corresponding front swatch. Ambiguous rows get no vote.
    observed = []
    for j,(x,y,r,center,rd) in enumerate(path):
        i = int(y)
        u = np.arange(near[i],far[i],1.)
        c = np.median(front.at(front.img,x+np.array([-.3,0,.3])*r,y),axis=0)
        if np.linalg.norm(c-front.at(front.img, 0.,y))<.23:
            continue
        error = np.linalg.norm(side.at(side.img,u,y)-c, axis=1)
        candidates = [(a,b) for a,b in trace.runs(error<.21) if rd*.95 < b-a < rd*3.6]
        if not candidates or np.mean(error<.21)>.88:
            continue
        a,b = min(candidates,key=lambda ab:abs(ab[1]-ab[0]-2*rd))
        observed.append((j, u[a:b].mean(), (b-a)/2))
    if len(observed)<3:
        return
    j,d,r = np.array(observed).T
    ix = np.arange(len(path))
    blend = np.interp(ix,j,np.ones_like(j),left=.4,right=.65)
    path[:,3] += blend*(trace.smooth(np.interp(ix,j,d),1)-path[:,3])
    path[:,4] += .75*blend*(np.clip(np.interp(ix,j,r),.75*path[:,4],1.55*path[:,4])-path[:,4])


def belly_profile(f,h,column):
    """Fit the visible underside between legs. A far leg can hide the flank.
    Extend the last visible contour across that occlusion, towards the hip.
    """
    x=np.linspace(f+.12*(h-f),f+.69*(h-f),64)
    top,base=np.asarray([column(i) for i in x],float).T
    good=(base>=top+215)&(base>405)&(base<660)
    if good.sum()<14 or np.ptp(x[good])<.18*(h-f):
        return None
    x,y=x[good],base[good]
    # Ignore a narrow whisker or the rising edge of a different leg.
    y=np.median(np.lib.stride_tricks.sliding_window_view(np.pad(y,2,mode='edge'),5),axis=1)
    peak=int(np.argmin(y))
    if x[peak]>f+.32*(h-f) and y[-1]>y[peak]+45:
        x,y=x[:peak+1],y[:peak+1]
    return np.r_[f,x,h],np.r_[min(655,y[0]+12),y,min(625,y[-1]+28)]


def quadruped(cv, flood, options=None):
    """Side-on, standing, muzzle left. Find paired leg tracks then sample the
    dorsal contour, muzzle and tail along the long axis. All distances in canvas units.
    """
    if 'side' not in cv or 'front' not in cv:
        raise ValueError('Quadrupeds need front and left-facing side views.')
    rows = trace.outlines(cv['side'], flood)
    front = trace.outlines(cv['front'], flood)
    hull = np.vstack([r for r in rows if len(r)])
    left, right = hull.min(), hull.max()
    width = right-left
    if width<850:
        raise ValueError('Expected a side view of a standing quadruped. Check orientation and crop.')
    def breadth(a,b):
        q = [max(abs(row[0,0]),abs(row[-1,1])) for row in front[a:b] if len(row)]
        return np.clip(np.median(q) if q else 175, 95, 300)
    chest = breadth(330,560)
    xt = breadth(690,870)*.67
    # Find the front and rear clusters on the floor. Side views often include
    # the opposite legs; choose the widest run in each cluster.
    tracks = []
    for i in range(710,901,5):
        r = rows[i]
        pair = [r[r.mean(axis=1)<left+.48*width],r[r.mean(axis=1)>=left+.48*width]]
        pair = [k[(np.ptp(k,axis=1)>21)&(np.ptp(k,axis=1)<235)] for k in pair]
        if all(len(k) for k in pair):
            # Follow the same near leg, even when the opposite leg appears
            # broader. The near hind hock is the rearmost one in profile.
            a,b = [k[-1] for k in pair]
            if b.mean()-a.mean() < .23*width:
                continue
            tracks.append([i,a.mean(),np.ptp(a)/2,b.mean(),np.ptp(b)/2])
    if len(tracks)<6:
        raise ValueError('No separate fore and hind paws detected. Check the side mask or place named tubes.')
    tracks = np.array(tracks)
    f,h = np.median(tracks[:,[1,3]],axis=0)
    if h-f<.2*width:
        raise ValueError('Legs too close in the side view. Use a clean profile.')
    # Rasterize just the main profile for vertical spans.
    grid = np.linspace(left,right,501)
    silhouettes = np.zeros((1001,len(grid)),bool)
    for i,row in enumerate(rows):
        for a,b in row:
            silhouettes[i,np.searchsorted(grid,a):np.searchsorted(grid,b)] = True
    def column(d):
        spans = trace.runs(silhouettes[:,np.clip(np.searchsorted(grid,d),0,len(grid)-1)])
        return max(spans,key=lambda p:p[1]-p[0]) if len(spans) else np.array([250,450])
    parts = []
    def tube(name, stations, mirror=False, blend=32):
        parts.append(dict(name=name,kind='tube',group='body',view='side',dots=np.round(stations,2).tolist(),
                          mirror=mirror,blend=blend,snap=False,fit_limit=4.))
    def ball(name, at, size, mirror=False):
        parts.append(dict(name=name,kind='ball',group='body',at=np.round(at,2).tolist(),
                          size=np.round(size,2).tolist(),mirror=mirror,blend=32,snap=False,fit_limit=5.))
    # Interpolate the belly behind the legs.
    pivot = f+.57*(h-f)
    a,b = column(pivot)
    belly = float(np.clip(b,492,605))
    underside=belly_profile(f,h,column)
    torso = []
    for d in np.linspace(f-45,h-110,7):
        roof,end = column(d)
        expected = belly+np.interp(d,[f,pivot,h],[77,0,22])
        floor = np.clip(end,expected-32,expected+32) if roof+120<end<670 else expected
        if underside is not None:
            floor=np.interp(d,*underside)
        r = np.clip((floor-roof)/2,118,235)
        torso.append([d,roof+r,r,0,chest*np.interp(d,[f,pivot,h],[.91,.78,.91])])
    torso = np.asarray(torso)
    torso[:,1] = trace.smooth(torso[:,1],2)
    torso[:,2] = trace.smooth(torso[:,2],2)
    tube('trunk',torso,blend=45)
    snout = left+.03*width
    head = left+.127*width
    a,b = column(snout)
    nose = np.clip((a+b)/2,135,365)
    head_y = nose-56
    tube('neck',[[head+42,head_y+12,106,0,chest*.6], [head+.10*width,head_y+50,139,0,chest*.73],
                 [f,torso[0][1]-12,168,0,chest*.84]],blend=48)
    ball('head',[0,head_y,head],[chest*.68,122,136])
    tube('muzzle',[[snout,nose,28,0,42],[head-85,nose-12,61,0,65],
                   [head,nose-24,85,0,78]],blend=25)
    # Round a slightly flared pinna into the skull, with a finite tip
    # radius so the silhouette survives reduction to the game budget.
    tube('ear',[[head+32,head_y-58,47,chest*.37,54],
                [head+14,head_y-122,31,chest*.49,40],
                [head-3,48,20,chest*.56,25],
                [head-10,15,10,chest*.60,10]],True,15)
    for name,j,root in [('foreleg',1,f),('hindleg',3,h)]:
        rear = j==3
        ankle,r = np.median(tracks[-9:,j:j+2],axis=0)
        r = float(np.clip(r,29,41))
        ankle = float(np.clip(ankle,root-29,root+29))
        leg = [[root-(160 if rear else 8),396,132 if rear else 108,xt*.83,100],
               [root-(122 if rear else 0),544,92 if rear else 68,xt,77 if rear else 62],
               [root-(45 if rear else 0),656,55 if rear else 48,xt,50]]
        for k in [750,835,921]:
            loc = np.median(tracks[np.abs(tracks[:,0]-k).argsort()[:7],j])
            leg.append([np.clip(loc,root-32,root+32),k,r*(1.13 if k==750 else 1.),xt,r])
        leg[-1][0] = (ankle+leg[-2][0])*.5
        leg.append([ankle-9,946,r,xt,r])
        tube(name,leg,True,36)
        ball('hind_paw' if rear else 'fore_paw',[xt,960,ankle-34],[r*1.32,39,r*1.84],True)
        count = (options or {}).get('paw_digits',4)
        if count:
            parts[-1].update(pads=count,blend=20.)
    tail = []
    for d in np.linspace(h-115,right-10,13):
        a,b = column(d)
        if b>780 or a>710:
            continue
        r = np.clip((b-a)*.5,12,84)
        tail.append([d,a+r,r,0,r*.88])
    if len(tail)>3 and tail[-1][0]-tail[0][0]>.12*width:
        tail[-1][2]=tail[-1][4]=9.
        tube('tail',tail,blend=27)
    return parts, ['Quadruped estimate. Check leg overlap, ear tips and tail root in the side view.']


def mantle_fit(parts,body,skull,face,rows):
    """Keep the cervical bridge inside the back of the jaw even at high collars."""
    z=face['chin'][1]
    w=max(r[2] for r in skull['rings'])
    back=np.array(body['rings'],float)
    nape=np.median([np.mean(r[3:]) for r in skull['rings'][4:8]])
    r=.51*w
    parts.append(dict(name='neck',group='body',kind='rings',blend=9,cap=[8,10],
                      fit_limit=1.,snap=False,rings=[
                        [z-33,-r,r,nape-r*1.2,nape+r],
                        [z,-r,r,nape-r*1.23,nape+r],
                        [z+43,-1.25*r,1.25*r,nape-r*1.5,nape+1.3*r]]))
    if not any(p['name']=='hair' for p in parts):return
    # A second rear span separated from the torso is evidence of trailing hair.
    end=[k for k in range(z+74,min(340,z+210))
         if len(rows[k])>1 and rows[k][-1,0]>0 and np.ptp(rows[k][-1])>10]
    if len(end)<9:return
    stop=int(np.percentile(end,85))
    anchors=np.linspace(z-56,stop,16).astype(int)
    profile=np.array([rows[k][-1,1] if len(rows[k]) else nape+w for k in anchors])
    profile=np.convolve(np.pad(profile,1,mode='edge'),[.2,.6,.2],'valid')
    for line in back:
        t=line[0]
        if t<stop:line[4]=min(line[4],max(line[3]+48,nape+w*.86))
    body['rings']=back.round(3).tolist()
    dims=[]
    for t,z1,b in zip(np.linspace(0,1,len(anchors)),anchors,profile):
        width=w*np.interp(t,[0,.25,.6,.9,1],[.69,1.15,1.18,.91,.61])
        near=min(b-15,nape+w*np.interp(t,[0,.33,.65,1],[.1,.24,.76,1.]))
        dims.append([z1,-width,width,near,b])
    parts.insert(next(i for i,p in enumerate(parts) if p['name']=='scalp_cut'),
                 dict(name='hair.nape',kind='rings',group='hair',snap=False,fit_limit=2.,
                      rings=np.round(dims,2).tolist(),cap=[9,14],blend=8))


def face_profile(skull, cv, near, far, parts, notes, no_prior=False,mantle=False):
    """Recover the jaw cutoff and nose tip independently of the head bob or
    fringe. Fit a complete scalp under a possible second, editable hair shell."""
    ring = np.array(skull['rings'])
    top, end = ring[[0,-1],0]
    h = end-top
    w = ring[:,2].max()
    if not (72 < h < 245 and .23*h<w<.70*h):
        return
    def at(t):
        return int(round(top+h*t))
    patch = np.arange(at(.83),at(1.12))
    jump = near[patch+3]-near[patch-3]
    if jump.max()<.13*w:
        notes.append('Uncertain jaw profile. Kept the head volume without relief.')
        return
    chin = patch[jump.argmax()]-1
    h = chin-top
    search = np.arange(at(.63),at(.84))
    prominence = near[search-10]*.5+near[search+10]*.5-near[search]
    nose = search[np.argmax(prominence)]
    if prominence.max()<.037*w:
        nose = at(.76)
    front = cv['front']
    # A strongly different crown and face colour supports a separate cap.
    cols = np.array([-.21,0,.21])*w
    def swatch(t):
        return np.median(front.at(front.img,cols,at(t)),axis=0)
    topcolor, cheek = swatch(.23),swatch(.77)
    has_hair = (np.linalg.norm(cheek-topcolor)>.34 and
                np.linalg.norm(swatch(.37)-topcolor)<.30 and
                np.linalg.norm(cheek-swatch(.83))<.23)
    # Estimate the offset at the temples from side-view fringe overhang.
    if mantle and far[at(.96)]-far[at(.34)]>.44*w:
        has_hair=True
    # Pale curls can have almost the same base colour as the cheeks.
    # Require a broad head, a textured crown and a rounded nape above a
    # narrower neck. A flat-colour helmet or a bare forehead should abstain.
    bob=False
    if (not has_hair and not no_prior and .50*h<w<.67*h and
            far[at(.57)]-far[at(1.1)]>.30*w and far[at(.57)]-near[at(.57)]>1.09*h):
        xx,yy=np.meshgrid(np.linspace(-.28,.28,31)*h,top+np.linspace(.22,.47,16)*h)
        light=front.at(front.img,xx.ravel(),yy.ravel()).mean(1)
        bob=bool(np.std(light)>.094)
        has_hair=bob
    allowance = np.clip(near[at(.62)]-near[at(.36)],.11*w,.25*w) if has_hair else 0.
    if bob:allowance=.27*w
    radius = w-allowance
    eye = nose-.135*h
    if no_prior:
        # Geometry-only baseline. Infer the eye line from nose and chin.
        ex,ey,ew,eh = .4*radius,eye,.19*radius,.04*h
    else:
        ex,ey,ew,eh = recognition.landmarks((top,chin,radius),front)['eye']
    if abs(ey-eye)>.068*h:
        ey = eye
    mouth = round(nose+.47*(chin-nose),2)
    # Recover the side contour without smearing the tip around the skull.
    profile_y = np.arange(at(.31),chin+1,2)
    depth = near[profile_y]
    bridge = near[int(ey)]
    if has_hair:
        depth = np.maximum(depth,bridge-3.-.5*np.maximum(profile_y-ey,0))
    face = dict(eye=[round(ex,2),round(ey,2),round(ew,2),round(eh,2)],
                nose=[0,int(nose)],mouth=[0,float(mouth)],chin=[0,int(chin)],
                mouth_width=round(radius*.245,2),nose_width=round(radius*.13,2),
                profile=np.column_stack((depth,profile_y)).round(2).tolist(),relief=.9)
    start = top+allowance*1.30
    c = .5*(near[at(.47)]+far[at(.47)])
    # Smooth skull and jaw. Ring depths represent the whole cheek, not the
    # protruding nose or the sudden drop to the throat.
    dims = []
    for t in [0,.16,.27,.38,.49,.60,.68,.75,.82,.89,.94,1.]:
        y = start+t*(chin+1-start)
        width = radius*np.interp(t,[0,.33,.52,.64,.75,.84,.94,1],[.97,.99,1,.97,.9,.81,.61,.42])
        b = np.interp(t,[0,.32,.52,.61,.77,.91,1],[c+radius,c+1.08*radius,c+1.10*radius,
                    c+1.05*radius,c+.85*radius,c+.47*radius,c+.1*radius])
        a = np.interp(t,[0,.30,.46,.57,.74,.88,1],[c-radius,c-1.02*radius,bridge-2,bridge+1,
                    bridge+2,near[at(.87)]+2,near[chin-6]+4])
        dims.append([y,-width,width,a,b])
    skull.update(rings=np.round(dims,2).tolist(),cap=[round(.36*(chin-start),2),round(.12*h,2)])
    if has_hair:
        cap = []
        for t in [0,.15,.26,.37,.43,.48,.52,.56,.63,.73,.83,.93,.98]:
            r = w*np.interp(t,[0,.3,.48,.61,.8,.98],[.96,.99,1.02,.99,.85,.53])
            # The cap rolls away from the face at the brow line.
            a = np.interp(t,[0,.34,.44,.48,.52,.56,.66,.98],
                          [c-w,c-w*1.08,c-w*1.06,c-w*.92,c-w*.64,c-w*.38,c-w*.17,c+.12*w])
            b = c+w*np.interp(t,[0,.35,.52,.72,.87,.98],[1.04,1.08,1.09,1.,.82,.52])
            cap.append([top+t*h,-r,r,a,b])
        parts.append(dict(name='hair',kind='rings',group='hair',rings=np.round(cap,2).tolist(),
                          snap=False,cap=[round(h*.36,2),round(h*.16,2)],fit_limit=1.5))
        # Leave a little overlap at the scalp to avoid a floating wig.
        cavity = np.array(dims)
        cavity[:,1:3] *= .95
        cavity[:,3:] = c+(cavity[:,3:]-c)*.95
        parts.append(dict(name='scalp_cut',kind='rings',group='hair',rings=cavity.round(2).tolist(),
                          snap=False,cap=skull['cap'],cut=True))
        if bob:
            # Flare at the temples and end beside the jaw, with short
            # inward tapers so that the facial profile remains exposed.
            for index,(z,depth,reach) in enumerate(((.31,-.61,.76),(.41,-.12,.95),(.51,.37,1.))):
                line=[]
                for t in (0.,.25,.5,.75,1.):
                    x=w*np.interp(t,[0,.42,.75,1.],[.68,1.,1.04,.76])*reach
                    y=top+h*(z+.51*t)
                    r=max(2.8,w*np.interp(t,[0.,.5,.78,1.],[.18,.21,.155,.035]))
                    d=c+w*(depth+.22*t-.15*np.sin(t*np.pi))
                    line.append([x,y,r,d,r*1.12])
                parts.append(dict(name='hair.sweep'+str(index),kind='tube',group='hair',snap=False,fit=False,
                                  dots=np.round(line,2).tolist(),mirror=True,blend=4.))
            notes.append('Short layers inferred from crown texture and nape. Review hairline in profile.')
        else:notes.append('Separate hair cap estimated by crown contrast. Review fringe and ears.')
    return face


def flood_runs(mask, seed):
    """Four-connected flood using horizontal runs. Union only overlapping
    intervals on adjacent scanlines instead of relabeling every pixel per pass."""
    h,w = mask.shape
    padded = np.zeros((h,w+2),bool)
    padded[:,1:-1] = mask
    changes = np.flatnonzero(padded[:,1:]!=padded[:,:-1])
    a,b = changes[::2], changes[1::2]
    if not len(a):
        return np.zeros_like(mask)
    # Two runs overlap iff the left endpoint of one lies inside the other.
    parent = np.arange(len(a))
    left,right = [],[]
    for step in (w+1,-w-1):
        key = a+step
        i = a.searchsorted(key,side='right')-1
        ok = (i>=0)&(key<b[i])
        left.append(parent[ok])
        right.append(i[ok])
    u,v = np.concatenate(left), np.concatenate(right)
    while len(u):
        big,small = np.maximum(u,v), np.minimum(u,v)
        np.minimum.at(parent,big,small)
        while True:
            shorter = parent[parent]
            if np.array_equal(shorter,parent):
                break
            parent = shorter
        u,v = parent[u],parent[v]
        active = u!=v
        u,v = u[active],v[active]
    padded[:,1:-1] = seed & mask
    touched = np.logical_or.reduceat(padded[:,1:].ravel(),a)
    selected = np.zeros(len(a),bool)
    selected[parent[touched]] = True
    on = selected[parent]
    out = np.zeros(h*(w+1),np.uint8)
    out[a[on]] = out[b[on]] = 1
    np.cumsum(out,out=out,dtype=np.uint8)
    return (out.reshape(h,w+1)[:,:w]&1).astype(bool)



def ears(skull,face,canvas,parts,notes):
    """Require a paired, local widening at eye level on a bare skull.

    The width used for a temple must not include the protruding auricle.
    Hair, helmets and long animal ears should be authored separately.
    """
    rings = np.array(skull['rings'])
    top, chin = rings[[0,-1],0]
    h = chin-top
    w = rings[:,2].max()
    if w<13 or h<50:
        return
    t = np.linspace(.28,.80,45)
    y = top+h*t
    d = np.linspace(.48,1.45,85)*w
    x,z = np.meshgrid(d,y)
    bounds = [np.max((canvas.at(canvas.mask,x*sign,z)>.5)*d,axis=1) for sign in (1,-1)]
    width = np.minimum(*bounds)
    crown = np.median(width[t<.42])
    cheek = np.median(width[t>.74])
    if not .6*w<crown<1.22*w or not .56*crown<cheek<1.05*crown:
        return
    hit = np.flatnonzero((t>.425)&(t<.73)&(width>1.062*crown))
    if not len(hit) or np.ptp(t[hit])<.075 or t[hit[0]]>.57:
        return
    l,r = hit[[0,-1]]
    if np.ptp(t[hit])>.29 or abs(y[hit].mean()-face['eye'][1])>.145*h:
        return
    edge = np.percentile(width[hit],90)
    if not 1.08*crown<edge<1.37*crown:
        return
    yc = (y[l]+y[r])*.5
    ry = np.clip(.5*(y[r]-y[l])+1,.08*h,.14*h)
    rx = .59*(edge-.84*crown)
    center = edge-rx
    # Release the added width from the skull. A broad attachment survives
    # voxelization even when the surrounding jaw slopes away sharply.
    rings[:,2] = np.minimum(rings[:,2],np.interp((rings[:,0]-top)/h,
                                    [0,.4,.53,.68,.86,1],[crown*.94,crown,crown*.98,
                                                       crown*.89,cheek*.94,cheek*.68]))
    rings[:,1] = -rings[:,2]
    skull['rings'] = rings.round(2).tolist()
    depth = np.interp(yc,rings[:,0],rings[:,3]*.47+rings[:,4]*.53)
    parts.append(dict(kind='ball',name='ear',group='body',mirror=True,snap=False,
                      at=np.round([center,yc,depth],2).tolist(),
                      size=np.round([rx,ry,.18*crown],2).tolist(),
                      lean=12,pitch=9,blend=4.,fit_limit=1.5))
    notes.append('Paired ear contours. Check the placement in profile.')
