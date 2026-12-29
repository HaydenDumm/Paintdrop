"""Measured landmarks. Local -Y front, +Z up. Geometry in mm until worker exit."""
import json
from pathlib import Path
import numpy as np

SIDES = ('L','R')
LIDS = ('upper','lower')
EYES = LIDS + ('fold','duct','iris','pupil','brow')


def sample(c,n):
    s = np.r_[0,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))]
    return np.stack([np.interp(np.linspace(0,s[-1],n),s,x) for x in c.T],1)


def calibrate(view,h,warnings):
    # Height sets both axes, width is a held-out diagnostic.
    roll = float(view.get('roll',0))
    if 'level' in view:
        dx,dy = np.diff(view['level'],axis=0)[0]
        roll = np.degrees(np.arctan2(dy,dx))
    if abs(roll)>1:
        warnings.append('Removed %.2f degrees roll'%roll)
    if abs((np.array(view['line'])-view['chin'])[0])>.15*np.linalg.norm(np.array(view['line'])-view['chin']) or view.get('pitch') or view.get('yaw'):
        warnings.append('Turn or pitch: recheck orthographic landmarks')
    a = np.radians(roll)
    basis = np.array([[np.cos(a),np.sin(a)],[np.sin(a),-np.cos(a)]])
    origin = np.array(view['chin'],float)
    height = abs(((np.array(view['line'])-origin)@basis)[1])
    if min(h,height)<=0:
        raise ValueError('Need independent positive model and sheet heights')
    sy = h/height
    sx = None
    if 'check' in view:
        l,r,mm = view['check']
        sx = float(mm)/abs(((np.array(r)-l)@basis)[0])
        if abs(sx/sy-1)>.03:
            warnings.append('Scale disagreement >3%: using height only, confirm before fitting')
    else:
        warnings.append('Horizontal scale unconfirmed: supply independent check')
    def project(points):
        return (np.array(points)-origin)@basis*sy
    return project,dict(x=None if sx is None else round(sx,6),y=round(sy,6)),basis*sy


def trace(view,h,warnings):
    convert,scale,basis = calibrate(view,h,warnings)
    out = {}
    for key,points in view.get('points',{}).items():
        rows = []
        for i,p in enumerate(points):
            state = p[2] if len(p)>2 else 'visible'
            if state not in ('visible','guessed','hidden'):
                raise ValueError('Unknown visibility '+str(state))
            if state!='hidden':
                rows.append([*convert(p[:2]),.25 if state=='guessed' else 1.,i])
        if rows:
            out[key] = np.array(rows)
        if len(rows)!=len(points):
            if key.split('.')[0] in LIDS and rows:
                out.pop(key,None)
            warnings.append(key+' hidden samples excluded')
    return out,scale,basis


def pairs(curves,h,warnings,mirror):
    for name in EYES+('nostril','wing','ear','cheek','jaw'):
        l,r = (curves.get(name+'.'+s) for s in SIDES)
        if l is None or r is None:
            continue
        if len(l)!=len(r) or not np.array_equal(l[:,3],r[:,3]):
            warnings.append(name+' partial or unequal sampling: symmetry skipped')
            continue
        a,b = l[:,:2],r[:,:2]
        sign = np.array([-1,1])
        if np.max(np.linalg.norm(a-b*sign,axis=1))>.03*h:
            warnings.append(name+' asymmetric: check turn or intentional expression')
            if mirror!='force':
                continue
        if mirror:
            a[:] = (a*l[:,2:3]+b*sign*r[:,2:3])/(l[:,2:3]+r[:,2:3])
            b[:] = a*sign


def curves(doc,warnings,mirror=True):
    h = doc['height_mm']
    views = doc['front']
    if 'landmarker' in views:
        if __package__:
            from .landmarks import front
        else:
            from landmarks import front
        imported=front(views['landmarker'],*views['image_size'],views.get('face_index',0))
        imported['points'].update(views.get('points',{}))
        views={**imported,**views,'points':imported['points']}
        doc['front']=views
        warnings.append('Detector trace. Check roll, occlusions and both lid curves before fitting')
    a,scale,basis = trace(views,h,warnings)
    if 'costume' in doc:
        b,sc,_ = trace(doc['costume'],h,warnings)
        conflicts = {}
        for k in a.keys() & b.keys():
            x,y = a[k][:,:2],b[k][:,:2]
            if np.linalg.norm(x.mean(0)-y.mean(0))>.01*h or abs(np.ptp(x[:,0])-np.ptp(y[:,0]))>.01*h:
                conflicts[k] = [np.round([*p.mean(0),np.ptp(p[:,0])],2).tolist() for p in (x,y)]
        if conflicts:
            warnings.append('Sheets disagree: choose lead per feature (base or costume)')
        scale['costume'] = sc
        scale['conflicts'] = conflicts
        for k,c in b.items():
            name = k.split('.')[0]
            if k not in a or doc.get('lead',{}).get(name,'costume' if name in EYES else 'base')=='costume':
                a[k] = c
    pairs(a,h,warnings,mirror)
    if 'side' in doc:
        side,scale['side'],_ = trace(doc['side'],h,warnings)
        a.update({'side/'+k:v for k,v in side.items()})
    else:
        warnings.append('Missing profile: depth retained, unverified')
    return a,scale,basis


def value(c,x):
    p = c[c[:,0].argsort()]
    return np.interp(x,*p[:,:2].T)


def metrics(C):
    m,centres = {},{}
    for k,c in C.items():
        q = sample(c[:,:2],101) if k.split('.')[0] in LIDS else c[:,:2]
        x,z = q.T
        m[k+' x'],m[k+' z'] = x.mean(),z.mean()
        name = k.split('.')[0]
        if name in ('iris','pupil','nose','wing','mouth','lips','ear'):
            m[k+' width'] = np.ptp(x)
        if name in ('lips','bridge','chin','ear'):
            m[k+' height'] = np.ptp(z)
        if name=='brow':
            m[k+' rise'] = z[-1]-z[0]
    for s in SIDES:
        u,l,b,i = (C.get(k+'.'+s) for k in ('upper','lower','brow','iris'))
        if u is None or l is None:
            continue
        x = (u[:,0].max()+u[:,0].min())/2
        centres[s] = x
        z = value(u,x)
        m['eye width '+s] = np.ptp(u[:,0])
        m['eye opening '+s] = z-value(l,x)
        m['eye tilt '+s] = u[-1,1]-u[0,1]
        if b is not None:
            m['brow height '+s] = value(b,x)-z
        if i is not None:
            x,y = i[:,:2].mean(0)
            r = np.ptp(i[:,0])/2
            m['iris upper cover '+s] = max(0,y+r-value(u,x))
            m['iris lower cover '+s] = max(0,value(l,x)-y+r)
    if len(centres)==2:
        m['eye spacing'] = abs(centres['R']-centres['L'])
    if 'jaw.L' in C and 'jaw.R' in C:
        for i,(a,b) in enumerate(zip(C['jaw.L'],C['jaw.R'])):
            m['jaw width '+str(i)] = abs(a[0]-b[0])
    for name in ('wing','nostril'):
        if name+'.L' in C and name+'.R' in C:
            m[name+' span'] = abs(m[name+'.R x']-m[name+'.L x'])
    if 'tip' in C and 'bridge' in C:
        m['nose length'] = C['bridge'][:,1].max()-m['tip z']
    if 'mouth' in C:
        m['chin height'] = m['mouth z']
    return m


def compare(a,b,h):
    A,B = metrics(a),metrics(b)
    rows = [[k,*[round(float(x),3) for x in (A[k],B[k],B[k]-A[k],100*(B[k]-A[k])/h)]] for k in sorted(A.keys()&B.keys())]
    rows.sort(key=lambda r:-abs(r[3]))
    err = {}
    for k in a.keys() & b.keys():
        if k.split('.')[0] in LIDS:
            d = np.linalg.norm(sample(a[k][:,:2],101)-sample(b[k][:,:2],101),axis=1)
            err[k] = [round(float(d.mean()),4),round(float(d.max()),4)]
    return rows,err


def observe(v,f,doc,a,warnings):
    """Bindings are vertex indices, never coordinates copied from a target."""
    out = {}
    for k,ids in doc.get('bindings',{}).items():
        if k in a:
            pick = np.array(ids,dtype=int)[a[k][:,3].astype(int)]
            if min(pick)<0 or max(pick)>=len(v):
                raise ValueError('Stale vertex binding '+k)
            out[k] = v[pick][:,[int(k.startswith('side/')),2]]
    if 'jaw_cut' in doc:
        edges = np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
        p,q = v[edges[:,0]],v[edges[:,1]]
        for s in SIDES:
            k = 'jaw.'+s
            if k not in a or k in out:
                continue
            rows = []
            for x,z in a[k][:,:2]:
                match = (p[:,2]>z)!=(q[:,2]>z)
                u,d = p[match],q[match]-p[match]
                hit = u+d*((z-u[:,2])/d[:,2])[:,None]
                hit = hit[hit[:,1]<doc['jaw_cut']]
                if len(hit):
                    rows.append([hit[np.argmax(hit[:,0]*np.sign(x)),0],z])
            if len(rows)==len(a[k]):
                out[k] = np.array(rows)
    if 'socket_cut' in doc:
        from mathutils.bvhtree import BVHTree
        tree = BVHTree.FromPolygons(v.tolist(),f.tolist(),all_triangles=True)
        h = doc['height_mm']
        for s in SIDES:
            uk,lk = 'upper.'+s,'lower.'+s
            if uk not in a or lk not in a or uk in out or lk in out:
                continue
            if any(len(q)!=1+q[-1,3] for q in (a[uk],a[lk])):
                warnings.append('Partial lids: use bindings for visible samples')
                continue
            mid = np.vstack([a[uk],a[lk]])[:,:2].mean(0)
            xs = np.arange(.04*h,.59*h,.15)*np.sign(mid[0])
            zs = np.arange(mid[1]-.16*h,mid[1]+.16*h,.08)
            up,lo = [],[]
            start = float(v[:,1].min()-1)
            for x in xs:
                hits = [z for z in zs if tree.ray_cast((x,start,z),(0,1,0),doc['socket_cut']-start)[0] is None]
                if hits and hits[0]>zs[0] and hits[-1]<zs[-1]:
                    up.append((x,hits[-1]+.04))
                    lo.append((x,hits[0]-.04))
            if up:
                out[uk],out[lk] = np.array(up),np.array(lo)
            else:
                warnings.append('No open socket '+s)
    return out


def express(a,settings):
    if not settings:
        return
    if not settings.get('description'):
        raise ValueError('Describe expression from full character art first')
    for k,p in a.items():
        t = np.linspace(0,1,len(p))
        name = k.split('.')[0]
        if name=='brow':
            p[:,1] += settings.get('brow_height',0)+(t-.5)*np.ptp(p[:,0])*np.tan(np.radians(settings.get('brow_angle',0)))
        if name=='upper':
            p[:,1] += np.sin(np.pi*t)*(settings.get('lid_height',0)-t*settings.get('droop',0))
        if name in ('lips','mouth','corner'):
            p[:,1] += settings.get('corners',0)*(np.abs(p[:,0])/max(abs(p[:,0]).max(),.001))**2


def fit(v,a,b,doc,opt,mask):
    """Two bounded passes: feature centres, then compact interpolating curve corrections."""
    out = v.copy()
    h = doc['height_mm']
    keys = opt.get('features')
    strength = float(opt.get('strength',1))
    if not 0<=strength<=1:
        raise ValueError('Expected strength in [0,1]')
    groups = {}
    for k in sorted(a.keys()&b.keys()):
        name = k.split('.')[0]
        if keys is not None and name not in keys and k not in keys:
            continue
        axes = [int(k.startswith('side/')),2]
        targets = a[k][:,:2]
        confidence = a[k][:,2]
        if k in doc.get('bindings',{}):
            ids = np.array(doc['bindings'][k])[a[k][:,3].astype(int)]
        else:
            # Sample measured contour, then attach to nearest front-facing surface vertices.
            eligible = np.flatnonzero(v[:,1]<doc.get('jaw_cut',h*.5))
            if not len(eligible):
                raise ValueError('No vertices inside face depth limit')
            # Move the measured boundary by the desired offset. Snapping skin
            # vertices directly to sampled locations would collapse lid thickness.
            count = min(64,len(b[k]))
            measured = sample(b[k],count)
            src = v[eligible][:,axes]
            ids = [eligible[np.argmin(((src-p)**2).sum(1))] for p in measured]
            targets = v[ids][:,axes]+sample(targets,count)-measured
            confidence = np.interp(np.linspace(0,1,count),np.linspace(0,1,len(confidence)),confidence)
        if len(targets)!=len(ids):
            targets = sample(targets,len(ids))
        for i,q,w in zip(ids,targets,confidence):
            for axis,val in zip(axes,q):
                groups.setdefault((int(i),axis),[]).append((val-v[i,axis])*w*strength)
    if not groups:
        raise ValueError('No visible bound controls for selected features')
    for axis in range(3):
        ids = np.array([i for i,j in groups if j==axis],int)
        if not len(ids):
            continue
        if len(ids)>900:
            raise ValueError('Use at most 900 controls per axis')
        dest = v[ids,axis]+[np.mean(groups[i,axis]) for i in ids]
        for radius in (.18*h,.065*h):
            pts = out[ids].copy()
            def kernel(p):
                d = np.linalg.norm(p[:,None]-pts,axis=2)/radius
                return np.maximum(0,1-d)**4*(1+4*d)
            residual = dest-out[ids,axis]
            if radius>.1*h:
                residual = .65*residual
            weights = np.linalg.solve(kernel(pts)+np.eye(len(ids))*1e-7,residual)
            use = np.flatnonzero(((out>=pts.min(0)-radius)&(out<=pts.max(0)+radius)).all(1))
            for chunk in range(0,len(use),1024):
                ix = use[chunk:chunk+1024]
                d = kernel(out[ix])@weights
                out[ix,axis] += np.clip(d,-abs(residual).max(),abs(residual).max())*(1-mask[ix])
    return out


def process(data,opt,root):
    import faceproof
    doc = opt['face']
    action = opt['action']
    if action=='face_grid':
        return faceproof.grids(doc,root)
    warnings = []
    h = float(doc['height_mm'])
    units = float(doc.get('mm_per_unit',1000))
    origin = np.array(doc['origin_mm'])
    v = data['v'].astype(float)*units-origin
    if units<=0 or not np.isfinite(v).all():
        raise ValueError('Invalid local scale')
    f = data['f']
    if 'skin_faces' in data:
        f = f[data['skin_faces']]
    a,scale,_ = curves(doc,warnings,opt.get('symmetry',True))
    if opt.get('expression') and opt['expression'].get('gaze') and action!='face_eyes':
        warnings.append('Gaze applies only to face_eyes')
    b = observe(v,f,doc,a,warnings)
    if action=='face_fit' and opt.get('expression'):
        # Pose the existing controls independently of sheet placement.
        pose = {}
        for k,p in b.items():
            if k.split('.')[0] not in ('upper','lower','brow','lips','mouth','corner'):
                continue
            pose[k] = np.column_stack((p,a[k][:,2:] if len(a[k])==len(p)
                                      else np.column_stack((np.ones(len(p)),np.arange(len(p))))))
        express(pose,opt['expression'])
        a.update(pose)
        opt = dict(opt,features=[k for k in pose if not opt.get('features') or
                                 k in opt['features'] or k.split('.')[0] in opt['features']])
        warnings.append('Expression only: lid, brow and mouth targets relative to existing pose')
    elif action=='face_eyes':
        express(a,opt.get('expression'))
    if action=='face_eyes':
        import faceeyes
        return faceeyes.prepare(v,f,a,doc,opt,root,warnings)
    if action=='face_fit':
        if (scale.get('conflicts') or any('>3%' in s for s in warnings)) and not opt.get('confirmed'):
            raise ValueError('Review scale and lead conflicts with face_measure, then confirm')
        fitted = fit(v,a,b,doc,opt,data['mask'])
        if 'socket_cut' in doc and opt.get('strength',1)==1 and not opt.get('expression'):
            # Iterate on re-measured openings only. No reapplication of expression or other changes.
            lids = {k:q for k,q in a.items() if k.split('.')[0] in LIDS and k in b
                    and k not in doc.get('bindings',{}) and np.all(q[:,2]==1)
                    and ('features' not in opt or k in opt['features'] or k.split('.')[0] in opt['features'])}
            best = float('inf')
            for step in range(4 if lids else 0):
                measured = observe(fitted,f,doc,lids,warnings)
                err = compare(lids,measured,h)[1]
                if len(err)!=len(lids):
                    raise ValueError('Opening lost during fit; reduce strength')
                score = max(x[0]+x[1]*.2 for x in err.values())
                if score>=best:
                    fitted = prev
                    break
                best,prev = score,fitted
                if step==3 or all(x[0]<.15 and x[1]<.5 for x in err.values()):
                    break
                fitted = fit(fitted,lids,measured,doc,dict(opt,strength=.75),data['mask'])
        delta = ((fitted-v)/units).astype('f')
        if not np.isfinite(delta).all():
            raise ValueError('Invalid fit')
        delta[np.abs(delta)*units<.0001] = 0
        v_actual = v+delta*units
        def normals(x):
            return np.cross(x[f[:,1]]-x[f[:,0]],x[f[:,2]]-x[f[:,0]])
        n1,n2 = normals(v),normals(v_actual)
        flipped = int(((n1*n2).sum(1)<0).sum())
        if flipped:
            warnings.append('%d reversed normals: reduce strength before applying'%flipped)
        np.save(root/'delta.npy',delta)
        v = v_actual
        b = observe(v,f,doc,a,warnings)
    rows,lids = compare(a,b,h)
    if a.keys()-b.keys():
        warnings.append('Unmeasured: '+', '.join(sorted(a.keys()-b.keys())[:15]))
    path = root/'proof.png'
    faceproof.card(doc,v,f,b,data,path)
    if 'costume' in doc:
        faceproof.card(dict(doc,front=doc['costume']),v,f,b,data,root/'costume.png')
    def angles(c):
        return {k:round(float(np.degrees(np.arctan2(q[-1,1]-q[0,1],abs(q[-1,0]-q[0,0])))),2)
                for k,q in c.items() if k.split('.')[0] in ('brow','upper') and len(q)>1}
    result = dict(angles_deg=[angles(a),angles(b)],scale=scale,columns='feature,sheet mm,mesh mm,delta mm,% height',table=rows,
                  lids_mean_max_mm=lids,warnings=list(dict.fromkeys(warnings)),
                  proof=str(path),note='Trace residuals only. Standard RGB preview; blank reference = model only.')
    def coverage(C):
        values={}
        for side in SIDES:
            u,l,i,pupil=(C.get(name+'.'+side) for name in ('upper','lower','iris','pupil'))
            if u is None or l is None or i is None:
                continue
            width=float(np.ptp(u[:,0]))
            diameter=float(np.ptp(i[:,0]))
            x=float(np.mean(i[:,0]))
            gap=float(value(u,x)-value(l,x))
            if min(gap,diameter,width)<=0:
                continue
            values[side]=dict(iris_to_width=round(diameter/width,4),
                              iris_to_opening=round(diameter/gap,4),
                              pupil_to_iris=None if pupil is None else round(float(np.ptp(pupil[:,0]))/diameter,4))
        return values
    result['eyes']={'trace':coverage(a),'model':coverage(b)}
    report = root/'measure.json'
    report.write_text(json.dumps(result,allow_nan=False))
    if 'costume' in doc:
        result['costume_proof'] = str(root/'costume.png')
    result['table'] = rows[:12]
    result['report'] = str(report)
    return result
