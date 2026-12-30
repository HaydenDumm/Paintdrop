"""Separate a large raised tail from a small biped using its open profile gap."""
import numpy as np
from autotrace import outlines


def propose(cv, flood, options):
    if not all(k in cv for k in ('front','side','back')):return
    side = outlines(cv['side'],flood)
    front = outlines(cv['front'],flood)
    rear = outlines(cv['back'],flood)
    def span(rows,t,r=5):
        chunk = [row for row in rows[max(0,t-r):t+r+1] if len(row)]
        if not chunk:return 0.,0.
        return np.median([(row[0,0],row[-1,-1]) for row in chunk],axis=0)
    gap = [i for i in range(70,320) if len(side[i])>=2
           and np.ptp(side[i][0])>60 and np.ptp(side[i][-1])>115
           and side[i][-1,0]-side[i][0,1]>18]
    if len(gap)<45:return
    feet = [r for r in front[875:977] if len(r)==2 and np.min(np.diff(r,axis=1))>25]
    if len(feet)<30:return
    foot_x = np.median([np.ptp(a)*.5 for a in feet])
    if not 75<foot_x<240:return
    t = int(np.median(gap))
    extrema = np.median([span(front,i)+np.zeros(2) for i in gap],axis=0)
    sign = np.sign(sum(extrema))
    if abs(sum(extrema))<75:return
    radius = -extrema[0] if sign>0 else extrema[1]
    if not 85<radius<230:return
    # Require side and rear support for a wide, asymmetric appendage.
    if np.ptp(span(rear,t))<2.3*radius or np.ptp(span(side,t))<370:return
    top = next((i for i in range(60,t) if len(side[i]) and side[i][0,0]<-80),None)
    if top is None:return
    chin = min(range(max(t+60,290),421),key=lambda i:np.ptp(span(front,i,9)))
    if chin-top<145:return
    center = np.median([r.mean() for r in side[880:930] if len(r)])+24
    if not np.isfinite(center):return
    parts = []
    def rings(name,rows,mirror=False,cap=(8,8),blend=9):
        table = np.round(np.array(rows,dtype=float),2)
        if not np.isfinite(table).all() or (np.diff(table[:,0])<=0).any():
            raise ValueError('Check plume station ordering')
        parts.append(dict(name=name,kind='rings',rings=table.tolist(),group='body',mirror=mirror,
                          cap=list(cap),blend=blend,snap=False,square=2.,fit_limit=4))
    def row(z,x,w,y,d):
        return [z,x-max(6,w),x+max(6,w),y-max(6,d),y+max(6,d)]
    def flank(i):
        a,b = span(front,i)
        return -a if sign>0 else b
    head=[]
    for u,w,d in [(0.09,.42,.44),(.21,.78,.76),(.41,.94,.98),(.65,1.,1.),(.82,.95,.92),(.96,.7,.62)]:
        z=round(top+u*(chin-top))
        near=span(side,z)[0]
        r=radius*w if u<.4 else np.clip(flank(z),.7*radius,1.16*radius)
        head.append(row(z,0,r,near+radius*.84*d,radius*.84*d))
    rings('head',head,cap=(15,18))
    rings('ear',[row(top+9,radius*.70,18,center,20),
                 row(top+34,radius*.72,radius*.29,center,39),
                 row(top+(chin-top)*.34,radius*.59,radius*.26,center,38)],True,cap=(12,9))
    rings('muzzle',[row(top+u*(chin-top),0,radius*w,span(side,round(top+u*(chin-top)))[0]+47,50)
                    for u,w in [(.55,.22),(.69,.45),(.81,.39)]])
    def trunk(i,w):
        a=span(side,i)[0]
        return row(i,0,w,(a+center+w*.82)/2,(center+w*.82-a)/2)
    body_width=np.clip(flank(774)*.92,radius*.84,radius*1.30)
    rings('torso',[trunk(chin-42,radius*.58),trunk(chin+12,radius*.78),
          trunk(474,radius),trunk(555,body_width*.78),trunk(622,body_width*.94),
          trunk(706,body_width*1.06),trunk(775,body_width),trunk(819,body_width*.67)],cap=(15,16))
    def limb(z,w):
        w*=radius
        # Give the wrist room to move even when the front artwork overlaps
        # the coat. The shoulder alone must merge into the trunk.
        root=np.interp(z,[430,487,515,555,622,706,744],
                      [.26*radius,.52*radius,.88*body_width,.93*body_width,
                       1.11*body_width,1.17*body_width,1.15*body_width])
        r=min(w,max(.158*radius,.5*(flank(z)-root)))
        x=max(root+r,flank(z)-r)
        return row(z,x,r,center-.20*(z-450),w*1.12)
    rings('arm',[limb(z,w) for z,w in [(430,.27),(487,.31),(555,.35),(604,.29),(655,.23)]],True)
    rings('hand',[limb(z,w) for z,w in [(640,.23),(679,.25),(713,.18),(744,.1)]],True)
    dx=foot_x*.65
    rings('leg',[row(z,dx,w*dx,center,d*dx) for z,w,d in
                 [(732,1.,1.08),(808,1.,1.12),(862,.68,.73),(915,.47,.65),(955,.43,.62)]],True)
    rings('foot',[row(z,dx,w*dx,center-b*dx,d*dx) for z,w,d,b in
                  [(930,.44,.55,.1),(958,.59,.84,.24),(981,.69,1.05,.46),(997,.62,.97,.5)]],True,cap=(8,3))
    plume=[]
    for z in [7,25,60,102,155,220,278,339,402,461,533,606,681,743]:
        x=span(front,z)
        far=span(side,z)[1]
        outer=max(sign*x)
        width=min(.96*radius, np.ptp(x)/2 if z<top else outer*.41)
        if z>410:width*=np.interp(z,[410,743],[1,.48])
        if z>580:outer*=np.interp(z,[580,743],[1,.25])
        near=span(side,z)[0] if z<top else (side[z][-1,0] if z in gap else max(center+50,far-2*width))
        plume.append(row(z,sign*(outer-width),width,(near+far)*.5,(far-near)*.5))
    # Fair the leading edge across the open gap and the curled tip.
    for j in (1,2,3,4):
        v=np.array([r[j] for r in plume])
        for i,value in enumerate(np.convolve(v,[.23,.54,.23],'valid'),1):plume[i][j]=value
    rings('tail',plume,cap=(7,18),blend=12)
    options['_plume']=True
    return parts,['Separated a raised tail from the head using a profile gap and both elevations. Check ear and paw depth.']
