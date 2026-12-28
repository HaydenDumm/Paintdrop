"""Tighten stable silhouettes after fairing. All distances in canvas units."""
import numpy as np
import sheetcheck


def observed(c,offset,width,variation):
    j = np.rint((np.arange(1001)-c.y0)*c.Q).astype(int)
    i = np.rint((np.arange(width)+offset+.5-c.x0)*c.Q).astype(int)
    h,w = c.mask.shape
    ix = np.ix_(j.clip(0,h-1),i.clip(0,w-1))
    mask = c.mask[ix] & ((i>=0)&(i<w))[None,:] & ((j>=0)&(j<h))[:,None]
    return mask if sheetcheck.trust(mask,variation)['trusted'] else None


def sample(subject,other,model,tri,faces,points):
    """Pair spans, declining crossing limbs, occlusion changes and noisy tips."""
    indices,targets,strengths = [],[],[]
    for y in range(8,994,2):
        a,b = sheetcheck.runs(subject[y]),sheetcheck.runs(model[y])
        if not a or len(a)!=len(b):
            continue
        c = sheetcheck.runs(other[y]) if other is not None else []
        for j, ((l,r),(u,v)) in enumerate(zip(a,b)):
            width = v-u
            if min(width,r-l)<10 or min(v,r)-max(u,l)<.65*width:
                continue
            for k,(edge,goal) in enumerate(((u,l),(v,r))):
                if abs(edge-goal)>min(10.,.28*width):
                    continue
                if len(c)==len(a) and abs(goal-c[j][k])<5:
                    goal = .65*goal+.35*c[j][k]
                # A wide shoulder suddenly narrowing to an elbow is not
                # a measurement of thickness near the change in topology.
                index = tri[y,edge-k]
                if index<0:
                    continue
                indices.append(index)
                targets.append(goal-edge)
                strengths.append(min(1.,width/22.))
    if not indices:
        return np.zeros((len(points),2))
    ids = faces[indices].ravel()
    values = np.repeat(np.column_stack((np.array(targets)*strengths,strengths)),3,axis=0)
    return np.column_stack([np.bincount(ids,v,minlength=len(points)) for v in values.T])


def refine(Q,T,labels,mean,views,variation,report,seat=None):
    """Diffuse measured residuals along the mesh instead of through space.
    One damped step only. The caller enforces pins, move limits and orientation.
    """
    for view,axis in [('front',0),('side',1)]:
        if view not in views:
            continue
        c = views[view]
        offset = int(np.floor(min(c.x0,Q[:,axis].min()-6)))
        width = int(np.ceil(max(c.x0+c.mask.shape[1]/c.Q,Q[:,axis].max()+6)))-offset
        if width>4096:
            continue
        subject = observed(c,offset,width,variation.get(view))
        if subject is None:
            report[view] = dict(applied=False,reason='mask')
            continue
        back = observed(views['back'],offset,width,variation.get('back')) if axis==0 and 'back' in views else None
        _,tri = sheetcheck.render(Q,T,view,offset,width)
        field = sample(subject,back,tri>=0,tri,T,Q)
        fixed = np.isin(labels,['nose','eye','mouth','ear','hair'])
        field[fixed] = 0
        for _ in range(10):
            field += .77*(mean(field)-field)
        move = 3.*np.tanh(field[:,0]/(3.*(field[:,1]+.032)))
        # A half pixel can come from raster rounding alone. Leave a
        # smooth dead band to avoid inflating thin limbs on an AA fringe.
        move *= np.clip((abs(move)-.23)/.85,0.,1.)
        if axis and seat is not None:
            # Near the hip joint, the nearest leg switches as the view
            # crosses the pelvic cap. A side silhouette cannot say which
            # of the two legs owns the residual. Trust the blended form
            # through that short transition, including the gluteal fold.
            _,fold,span = seat
            t = (Q[:,2]-fold)/max(1.,span)
            move *= 1.-.96*np.exp(-((t+.42)/.66)**2)
        move[fixed] = 0.
        move *= np.where(np.isin(labels,['head','hand']),.42,.82)
        Q[:,axis] += move
        report[view] = dict(applied=True,other_view=back is not None,
                            vertices=int((abs(move)>.1).sum()),max_units=round(float(abs(move).max()),3))



def corrections(Q,N,labels,settings,height,report):
    """Broad sculpt strokes in canvas space. Signed amounts in millimetres."""
    size = np.zeros(len(Q),float)
    hits = []
    for stroke in settings:
        x = abs(Q[:,0]) if stroke.get('mirror',False) else Q[:,0]
        center,radii = stroke['center'],stroke['radii']
        t = ((x-center[0])/radii[0])**2
        for i in (1,2):
            t += ((Q[:,i]-center[i])/radii[i])**2
        power = np.maximum(1.-t,0.)**3
        if 'on' in stroke:
            power[~np.isin(labels,stroke['on'])] = 0.
        hits.append(int((power>0).sum()))
        size += power*stroke['mm']
    report['sculpt'] = dict(affected=hits,missed=[i for i,count in enumerate(hits) if not count])
    return N*(np.clip(size,-6,6)/height)[:,None]


def relief(Q,N,labels,mean,visibility,amount,height,report):
    """Transfer shallow tonal relief, downweighting seams and highlights.

    Work along the surface to avoid transferring a cuff onto the hip.
    A low frequency signal handles lighting. Only the local residual can
    displace geometry. Disabled without an explicit direction setting.
    """
    rgb = np.zeros_like(Q,dtype=np.float32)
    mass = np.zeros(len(Q),np.float32)
    for name,(score,c) in visibility.items():
        mask = np.flatnonzero(score>.28)
        if not len(mask):
            continue
        x,y = Q[mask,int(name.startswith('side'))],Q[mask,2]
        w = score[mask]**2*(c.at(c.mask,x,y)>.94)
        rgb[mask] += c.at(c.img,x,y)*w[:,None]
        mass[mask] += w
    valid = mass>.09
    rgb /= np.maximum(mass,.01)[:,None]
    light = rgb @ np.array([.213,.715,.072],np.float32)
    # A gradient in hue, a hard printed boundary, a dark silhouette gap
    # and an occlusion are all weaker evidence than a smooth value change.
    hsv = rgb / np.maximum(light,.12)[:,None]
    reliable = valid & (light>.07)&(light<.96)
    reliable &= ~np.isin(labels,['head','hair','eye','nose','ear','mouth','hand','foot'])
    diff = np.linalg.norm(hsv-mean(hsv),axis=1)
    hard = np.abs(light-mean(light[:,None])[:,0])
    reliable &= (hard<.042)&(diff<.055)
    low = np.column_stack((reliable*light,reliable.astype(float),reliable*light**2))
    for i in range(16):
        low += .82*(mean(low)-low)
        if i==1:
            narrow = low[:,0]/np.maximum(low[:,1],.04)
    wide = low[:,0]/np.maximum(low[:,1],.04)
    variance = np.maximum(0.,low[:,2]/np.maximum(low[:,1],.04)-wide**2)
    gate = np.clip((low[:,1]-.44)*2.1,0.,1.)*reliable
    gate *= np.clip(1.4-np.sqrt(variance)/.07,0.,1.)
    delta = gate*np.tanh((narrow-wide)/np.maximum(.028,.065*wide))
    for _ in range(3):
        delta += .74*(mean(delta[:,None])[:,0]-delta)
    delta *= amount
    report['relief'] = dict(requested_mm=amount,mean_mm=float(np.mean(abs(delta))),
                            max_mm=float(np.max(abs(delta))))
    return N*(delta/height)[:,None]
