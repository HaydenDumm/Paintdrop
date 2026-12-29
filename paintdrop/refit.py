"""Local, bounded separation of existing garments from named inner layers."""
import numpy as np
import kit
from wear import tree, scalar


def fit(data,cfg,root,proof):
    spec=cfg['design']
    mm=1/scalar(spec,'mm_per_unit',1000,.1,100000)
    gap=scalar(spec,'gap_mm',3,.05,60)*mm+cfg.get('inward',0.)
    limit=scalar(spec,'limit_mm',18,.2,120)*mm
    steps=int(scalar(spec,'passes',5,1,12))
    layers=[tree(data['v'+str(k)],data['f'+str(k)]) for k in range(len(cfg['parts']))]
    p=data['v'].astype(float)
    f=data['f']
    normal=kit.normals(p,f)
    weight=1-data['mask']
    if 'center' in cfg:
        r=np.linalg.norm(p-cfg['center'],axis=1)/cfg['radius']
        weight*=np.clip(2-2*r*r,0,1)**2
    # Move only outwards on the original cloth normals. The artist can reverse
    # this direction for a panel whose normals deliberately point inwards.
    if 'axis' in spec and 'direction' in spec:
        raise ValueError('Use either a radial axis or one direction')
    if 'axis' in spec:
        normal[:,:2]=p[:,:2]-np.array(spec['axis'])
        normal[:,2]=0
    if 'direction' in spec:
        normal[:]=spec['direction']
    normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1.e-10)
    if spec.get('reverse'):
        normal*=-1
    def areas(x):
        a,b,c=x[f].transpose(1,0,2)
        return np.cross(b-a,c-a)
    def pairs(x):
        current=tree(x,f)
        return [len(current.overlap(other)) for other in layers]
    start=areas(p)
    active=np.flatnonzero(weight>0)
    faces=f[(weight[f]>0).any(1)]
    if len(active)*len(layers)>1200000:
        raise ValueError('Narrow the brush or use fewer layers')
    # Include centroids. A loose garment triangle may span a protrusion
    # without any one of its corners touching the inner mesh.
    direction=np.vstack((normal[active],normal[faces].mean(1)))
    direction/=np.maximum(np.linalg.norm(direction,axis=1,keepdims=True),1.e-10)
    smoothing=int(scalar(spec,'smooth',6,1,30))
    spread=int(scalar(spec,'spread',0,0,24))
    indices=f.ravel()
    degree=np.maximum(1,np.bincount(indices,minlength=len(p)))
    amount=np.zeros(len(p))
    current=p
    original=best=pairs(p)
    for _ in range(steps):
        needed=np.zeros(len(p))
        samples=np.vstack((current[active],current[faces].mean(1)))
        for inner in layers:
            for i,x in enumerate(samples):
                ray=direction[i]
                if np.linalg.norm(ray)<.2:
                    continue
                # Cast from the outside towards the inside. This also works on
                # thin open sheets and avoids pushing into a solidified lining.
                hit,_,_,_=inner.ray_cast(x+ray*limit,-ray,limit+gap)
                if hit is None:
                    continue
                correction=np.dot(np.asarray(hit)-x,ray)/ray.dot(ray)+gap
                if correction>1.e-7:
                    ids=active[i:i+1] if i<len(active) else faces[i-len(active)]
                    needed[ids]=np.maximum(needed[ids],correction)
        if not needed.any():
            break
        # Carry broad pushes across narrow folds without flattening them.
        for _ in range(spread):
            peaks=needed[f].max(1)*.94
            np.maximum.at(needed,indices,np.repeat(peaks,3))
        for _ in range(smoothing):
            average=np.bincount(indices,np.repeat(needed[f].mean(1),3),minlength=len(p))/degree
            needed=np.maximum(needed,average*.94)
        for damp in (1.,.7,.45,.25,.125,.0625):
            distance=np.minimum(weight*limit,amount+needed*weight*cfg['strength']*damp)
            # Dampen only the neighbourhood of a sharp fold. A tiny rolled
            # corner should not block all other corrections on the garment.
            for _ in range(9):
                proposal=p+normal*distance[:,None]
                bad=(areas(proposal)*start).sum(1)<.06*(start*start).sum(1)
                if not bad.any():
                    break
                ids=np.unique(f[bad])
                distance[ids]=(distance[ids]+amount[ids])*.5
            if bad.any():
                continue
            checked=pairs(proposal)
            if sum(checked)<=sum(best) and all(not a or b for a,b in zip(checked,best)):
                best,current,amount=checked,proposal,distance
                break
        else:
            break
    delta=(current-p).astype('f')
    np.save(root/'delta.npy',delta)
    if cfg.get('proof'):
        proof(data['v'],f,delta,cfg)
    return dict(clearance_mm=round(gap/mm,3),triangle_pairs=[sum(original),sum(best)],per_layer=list(zip(original,best)),
                moved=int((amount>0).sum()),max_mm=round(float(amount.max()/mm),3),
                note='Control surface versus evaluated inner layers. Review thickness, folds and poses.')
