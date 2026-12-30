"""Infer an independent garment where a long skirt hides the leg split."""
import numpy as np
from autotrace import outlines


def propose(cv, flood, parts, options):
    by={part['name']:part for part in parts}
    if not {'front','side','back'}<=cv.keys() or not {'torso','leg','head'}<=by.keys():return
    if 'foot' in by or 'arm' not in by or options.get('_plume'):return
    trunk=by['torso']
    rings=np.asarray(trunk['rings'])
    hip=round(500+.25*(by['head']['rings'][-1][0]-145))
    end=rings[-1,0]
    if end<hip+290 or end>970 or abs(hip-500)>42:return
    front,back,side=[outlines(cv[k],flood) for k in ('front','back','side')]
    def flank(r):
        return max(r,key=lambda p:p[1]-p[0]) if len(r) else (np.nan,np.nan)
    def span(view,z):
        return np.nanmedian([flank(r) for r in view[z-6:z+7]],axis=0)
    # A split with two supported feet and a fabric-wide band above it.
    feet=[r for r in front[934:994] if len(r)==2 and r[0,1]<-12 and r[1,0]>12]
    if len(feet)<12:return
    axis=np.median([np.mean(abs(r)) for r in feet])
    radius=np.median([np.mean(np.diff(r,axis=1))/2 for r in feet])
    if not 25<axis<145 or not 10<=radius<55:return
    bands=[]
    for z in range(hip-102, min(800,int(end-26)),22):
        x=span(front,z)
        y=span(side,z)
        b=span(back,z)
        if not np.isfinite(np.r_[x,y,b]).all() or min(np.ptp(x),np.ptp(b))<92 or np.ptp(y)<50:return
        left,right=(x+b)*.50
        bands.append([z,left-4,right+4,y[0]-5,y[1]+5])
    if len(bands)<12:return
    near,far=span(side,987)
    if not np.isfinite([near,far]).all() or far-near<32:return
    r=np.asarray(bands)
    for j in range(1,5):r[:,j]=np.convolve(np.pad(r[:,j],2,mode='edge'),[.10,.20,.40,.20,.10],'valid')
    waist=r[0]
    lower=r[-1]
    length=min(960.,end+34)
    out=r.tolist()+[[length,lower[1]-6,lower[2]+4,lower[3]+6,lower[4]+8]]
    a=hip-93
    pelvis=[q for q in trunk['rings'] if q[0]<a-16]
    width=(r[4,2]-r[4,1])*.415
    mid=(r[4,3]+r[4,4])*.5
    depth=(r[4,4]-r[4,3])*.40
    for z,k in [(a,.81),(hip-48,.98),(hip-12,1.),(hip+22,.82)]:
        pelvis.append([z,-width*k,width*k,mid-depth*k,mid+depth*k])
    trunk.update(rings=pelvis,cap=[9,22],fit_limit=3.)
    trunk.pop('seat',None)
    ankle=near*.20+far*.80
    dots=[]
    for z,t,w in [(hip-33,.0,.96),(hip+35,.08,1),(hip+110,.29,.82),
                  (688,.5,.62),(730,.57,.62),(790,.72,.71),(873,.88,.54),(949,1.,.45)]:
        x=width*.51*(1-t)+axis*t
        dots.append([x,z,width*.45*w,mid*(1-t)+ankle*t,width*.53*w])
    by['leg'].update(dots=dots,cap=[26,16],fit_limit=1.)
    boots=[]
    for z,k,f in [(913,.68,.76),(950,.79,.66),(978,1.,.04),(997,.96,0)]:
        boots.append([z,axis-radius*k,axis+radius*k,near+(far-near)*f,far+4])
    parts.append(dict(name='foot',kind='rings',group='body',rings=boots,cap=[6,3],
                      snap=False,mirror=True,blend=8,fit_limit=2.))
    side_gap=sum((abs(r[0][0])>abs(r[-1][-1])) for r in front[800:885] if len(r))
    return dict(name='skirt',group='skirt',kind='ruffle',rings=np.round(out,3).tolist(),
                folds=13,depth=3.,thick=1.7,fit=False,compact=True,
                bias=(-1 if side_gap>42 else 1)*min(66.,(end-hip)*.14))
