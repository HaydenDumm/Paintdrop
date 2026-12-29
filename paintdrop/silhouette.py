"""Bounded multiview silhouette fitting. Never recalibrate to a candidate mesh."""
import numpy as np
import projection
import kit


class View:
    def __init__(self,item):
        self.axis,self.sign,_,_=projection._AXES[item['view']]
        self.name=item['view']
        self.mask=projection._read(item,384**2)[:,:,3]>.5
        self.h,self.w=self.mask.shape
        if min(self.mask.shape)<16 or self.mask.all() or not self.mask.any():
            raise ValueError('Use a cutout with transparent margins')
        l,t,r,b=item.get('visible',[0,0,1,1])
        if not 0<=l<r<=1 or not 0<=t<b<=1:
            raise ValueError('Use normalized visible bounds inside the crop')
        self.visible=np.zeros_like(self.mask)
        self.visible[round((1-b)*self.h):round((1-t)*self.h),round(l*self.w):round(r*self.w)]=True
        if not (self.mask & self.visible).any():
            raise ValueError('Visible window misses the cutout')
        self.x,self.z,right,top=item['frame']
        if right<=self.x or top<=self.z:
            raise ValueError('Frame needs local left,bottom,right,top')
        self.sx=self.w/(right-self.x)
        self.sz=self.h/(top-self.z)

    def project(self,p):
        return np.stack([(self.sign*p[:,self.axis]-self.x)*self.sx-.5,
                         (p[:,2]-self.z)*self.sz-.5],axis=1)

    def raster(self,p,f):
        uv=self.project(p)
        if (uv<-.5).any() or (uv>[self.w-.5,self.h-.5]).any():
            raise ValueError('Full object must be inside the fixed view frame')
        mask=np.zeros_like(self.mask)
        for _,x,y,_ in projection._samples(uv[f],self.w,0,self.h):
            mask[y,x]=True
        return mask

    def score(self,mask):
        return float(np.count_nonzero(mask&self.mask&self.visible)/np.count_nonzero((mask|self.mask)&self.visible))

    def shift(self,p,mask):
        def limits(m):
            return np.stack([m.argmax(1),self.w-1-m[:,::-1].argmax(1)],1)
        ok=(self.mask&self.visible).any(1)&(mask&self.visible).any(1)
        if not ok.any():
            raise ValueError('No common scanlines. Check alignment.')
        model=limits(mask)
        target=limits(self.mask)
        correction=(target-model).astype(float)
        # Ignore a missing flank rather than turning the crop border into a trace.
        correction[~self.visible[np.arange(self.h)[:,None],target]]=0
        # A boundary vertex can round to a pixel just outside the raster.
        valid=np.flatnonzero(ok)
        for axis in (0,1):
            correction[:,axis]=np.interp(np.arange(self.h),valid,correction[valid,axis])
        for _ in range(6):
            pad=np.pad(correction,((1,1),(0,0)),mode='edge')
            correction=(pad[:-2]+2*pad[1:-1]+pad[2:])*.25
        xy=self.project(p)
        row=np.clip(np.rint(xy[:,1]).astype(int),0,self.h-1)
        pos=np.searchsorted(valid,row).clip(0,len(valid)-1)
        prev=np.maximum(0,pos-1)
        near=np.where(abs(row-valid[pos])<abs(row-valid[prev]),valid[pos],valid[prev])
        left,right=model[near].T
        t=np.clip((xy[:,0]-left)/np.maximum(1,right-left),0,1)
        gate=self.visible[row,np.rint(xy[:,0]).astype(int).clip(0,self.w-1)]
        return gate*(abs(near-row)<=2)*(correction[row,0]*(1-t)+correction[row,1]*t)*self.sign/self.sx

    def overlay(self,mask):
        result=np.full((*mask.shape,3),.055,'f')
        result[mask]=(.96,.35,.17)
        result[self.mask]=(.1,.65,.95)
        result[mask&self.mask]=(.76,.8,.82)
        result[~self.visible]*=.28
        return result


def fit(data,cfg,root):
    views=[View(item) for item in cfg['views']]
    if len(views)>4 or len(set(v.name for v in views))!=len(views):
        raise ValueError('Use up to four distinct directions')
    spec=cfg.get('design',{})
    steps=int(spec.get('passes',5))
    max_move=float(spec.get('limit',.008))
    if not 1<=steps<=12 or not 0<max_move<=1:
        raise ValueError('Use 1-12 passes and a positive local movement limit up to 1')
    start=data['v']
    f=data['f']
    weight=1-data['mask']
    if 'center' in cfg:
        d=np.linalg.norm(start-cfg['center'],axis=1)/cfg['radius']
        weight*=np.clip(1-d*d,0,1)**2
    def normals(p):
        a,b,c=p[f].transpose(1,0,2)
        return np.cross(b-a,c-a)
    from wear import tree
    layers=[tree(data['v'+str(i)],data['f'+str(i)]) for i in range(len(cfg.get('parts',[])))]
    def contacts(vertices):
        if not layers:
            return []
        surface=tree(vertices,f)
        return [len(surface.overlap(layer)) for layer in layers]
    previous=original=contacts(start)
    n=normals(start)
    # Smooth the motion field rather than smoothing away the sculpted folds.
    ids=f.ravel()
    degree=np.maximum(1,np.bincount(ids,minlength=len(start)))
    smooth=int(spec.get('smooth',2))
    if not 0<=smooth<=12:
        raise ValueError('Use 0-12 motion smoothing steps')
    p=start.copy()
    initial=masks=[v.raster(p,f) for v in views]
    def score(items):
        return np.array([v.score(m) for v,m in zip(views,items)])
    before=best=score(masks)
    scores=[round(float(best.mean()),5)]
    for _ in range(steps):
        shift=np.zeros_like(start)
        counts=np.zeros(3)
        for v,m in zip(views,masks):
            shift[:,v.axis]+=v.shift(p,m)
            counts[v.axis]+=1
        shift/=np.maximum(1,counts)
        moving=shift!=0
        for _ in range(smooth):
            for axis in np.flatnonzero(counts):
                avg=shift[f,axis].mean(1)
                adjacent=np.bincount(ids,np.repeat(avg,3),minlength=len(start))/degree
                shift[:,axis]=.55*shift[:,axis]+.45*adjacent
        shift[~moving]=0
        # Limit total displacement, including repeated passes with a partial mask.
        cap=max_move*weight
        for damp in (1.,.5,.25):
            delta=p-start+shift*(damp*cfg['strength']*weight[:,None])
            delta*=np.minimum(1,cap/np.maximum(1.e-10,np.linalg.norm(delta,axis=1)))[:,None]
            candidate=start+delta
            # Preserve the original face orientation at sharp folds. A local
            # constraint should not block a good step on the opposite side.
            for _ in range(8):
                flipped=(n*normals(candidate)).sum(1)<.05*(n*n).sum(1)
                if not flipped.any():
                    break
                corners=np.unique(f[flipped])
                candidate[corners]=.5*(candidate[corners]+p[corners])
            if flipped.any():
                continue
            if any((v.project(candidate)<-.5).any() or
                   (v.project(candidate)>[v.w-.5,v.h-.5]).any() for v in views):
                continue
            trial=[v.raster(candidate,f) for v in views]
            quality=score(trial)
            if quality.mean()>best.mean()+1.e-5 and (quality>=best-1.e-6).all():
                current=contacts(candidate)
                if any(x>y for x,y in zip(current,previous)):
                    continue
                previous=current
                p,masks,best=candidate,trial,quality
                scores.append(round(float(best.mean()),5))
                break
        else:
            break
    np.save(root/'delta.npy',p-start)
    width=max(v.w for v in views)
    panels=[]
    for v,a,b in zip(views,initial,masks):
        row=np.concatenate((v.overlay(a),v.overlay(b)),1)
        panels.append(np.pad(row,((0,0),(0,2*width-len(row[0])),(0,0))))
    kit.save(np.concatenate(panels[::-1]),str(root/'proof.png'))
    return dict(contacts=[original,previous],iou={v.name:[round(float(a),5),round(float(b),5)] for v,a,b in zip(views,before,best)},
                accepted=scores,preview=str(root/'proof.png'),
                max_move=round(float(np.linalg.norm(p-start,axis=1).max()),7),
                note='Before | after. Blue missing, orange excess. Outer width only. Check depth and folds.')
