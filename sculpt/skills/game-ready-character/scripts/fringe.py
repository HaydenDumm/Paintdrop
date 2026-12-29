"""Recover a raised forelock and flared clumps from a traced hair shell."""
import numpy as np
from autotrace import runs, smooth


def _ink(canvas,height,width):
    cols=np.rint((np.arange(-width,width+1)-canvas.x0)*canvas.Q).astype(int)
    rows=np.rint((np.arange(height)-canvas.y0)*canvas.Q).astype(int)
    valid=(cols>=0)&(cols<canvas.mask.shape[1])
    rows=np.clip(rows,0,len(canvas.mask)-1)
    img=canvas.img[rows]
    backdrop=np.median(np.concatenate((img[:,:4],img[:,-4:]),axis=1),axis=1)
    cols=cols.clip(0,canvas.mask.shape[1]-1)
    return ((np.linalg.norm(img[:,cols]-backdrop[:,None],axis=2)>.125)&
            canvas.mask[np.ix_(rows,cols)]&valid[None,:])


def shape(parts,front,notes,face=None):
    by={p['name']:p for p in parts}
    if not {'head','hair','scalp_cut'}<=by.keys():return
    hair=by['hair']
    if not all(by[n].get('rings') and by[n].get('cap') for n in ('head','hair','scalp_cut')):return
    h=int(hair['rings'][-1][0])
    w=int(max(r[2] for r in hair['rings']))
    if not 105<h<235 or not 38<w<125:return
    span=int(1.6*w)
    ink=_ink(front,h,span)
    # A clear arch at the top, separated from the continuous crown below.
    gap=[]
    for i,row in enumerate(ink[:int(.26*h)]):
        lines=[(a-span,b-span) for a,b in runs(row) if b-a>=3]
        if len(lines)!=2:continue
        (a,b),(c,d)=lines
        if -.9*w<a<d<.9*w and .15*w<c-b<w and d-a<w:
            gap.append((i,a,b,c,d))
    if len(gap)<.034*h:return
    y,a,b,c,d=np.median(gap,axis=0)
    if not .055*h<y<.20*h:return
    # Use the thicker side as the root. Preserve a fine tapered end.
    sign=1 if d-c>=b-a else -1
    l,r=((a+b)/2,(c+d)/2) if sign==1 else ((-d-c)/2,(-a-b)/2)
    rise=float(min(y*1.38,h*.18))
    depth=np.mean(hair['rings'][0][3:5])
    for name in ('head','hair','scalp_cut'):
        q=by[name]
        rings=np.array(q['rings'],float)
        t=rings[:,0]/h
        rings[:,0]+=rise*np.clip(1.-t/.56,0.,1.)
        scale=1.-.19*np.clip((1.-t)*1.6,0.,1.)
        rings[:,1:3]*=scale[:,None]
        if name!='hair':
            # A high lock biases the width estimate towards the surrounding
            # hair. Preserve the eyes while tapering the jaw toward the chin.
            rings[:,1:3]*=np.interp(t,[.49,.7,.86,1.],[1.,.87,.78,.81])[:,None]
        rings[:,3:5]=depth+(rings[:,3:5]-depth)*scale[:,None]
        q['rings']=rings.round(2).tolist()
        q['cap'][0]=round(q['cap'][0]*.77,2)
    def lock(name,dots,pair):
        # Thin only the face-normal axis. Hold roots inside the hair cap and
        # retain the traced widths, endpoint positions and raised arch.
        dots=np.array(dots,float)
        if name!='hair.arch':
            t=np.linspace(0.,1.,len(dots))
            dots[:,4]*=np.interp(t,[0.,.35,.78,1.],[.96,.69,.7,.88])
            if name=='hair.forelock':
                dots[:,3]+=w*.038*np.sin(np.pi*t)
        # Join at the root in the same signed field as the shell.
        parts.append(dict(name=name,kind='tube',group='hair',snap=False,fit=False,
                          dots=np.round(dots,2).tolist(),mirror=pair,blend=3.))
    if face and 'eye' in face:
        eye=face['eye'][1]
        if .53*h<eye<.80*h:
            # Follow the visible hairline. A pronounced forelock obscures
            # the brow and biases a spherical cap toward the top of the skull.
            yy=np.arange(int(.42*h),int(eye)+1)
            sample=front.at(front.img, np.zeros_like(yy), yy)
            cheek=front.at(front.img,.23*w,min(eye+.092*h,h-1))
            contrast=np.linalg.norm(sample-cheek,axis=1)
            dark=yy[contrast>.39]
            if len(dark)>.62*len(yy) and np.mean(contrast[-6:])>.36:
                # End the main shell above the eyes. The center lock can
                # continue past it while leaving both corners unobstructed.
                rings=np.array(hair['rings'],float)
                v=rings[:,0]
                lip=rings[np.argmin(rings[:,3]),0]
                shift=np.clip(eye-lip-.115*h,0.,.069*h)
                rings[:,0]+=shift*np.interp(v,[.15*h,lip,.87*h],[0.,1.,0.])
                hair['rings']=rings.round(2).tolist()
                fore=min(rings[:,3])
                end=eye+.049*h
                lock('hair.forelock',[
                    [-.04*w,.325*h,.174*w,fore+.215*w,.10*w],
                    [-.055*w,.447*h,.174*w,fore+.128*w,.111*w],
                    [-.076*w,.54*h,.143*w,fore+.048*w,.083*w],
                    [-.105*w,eye-.045*h,.091*w,fore+.057*w,.064*w],
                    [-.006*w,end,.015*w,fore+.068*w,.014*w]],False)
    center=(r+l)*.5
    half=(r-l)*.5
    curve=[]
    for t in np.linspace(-.85,3.37,11):
        radius=np.interp(t,[-.85,.3,2.7,3.37],[.13,.087,.046,.018])*w
        curve.append([sign*(center+half*np.cos(t)),y-(y-.065*w)*np.sin(t),radius,
                      depth+np.interp(t,[-.85,3.37],[.16*w,-.33*w]),radius])
    lock('hair.arch',curve,False)
    # Repeated sharp expansions on either side indicate flared silhouette
    # locks. A smooth bob or bare ears alone must never produce a fan.
    width=smooth(np.max(np.where(ink,np.abs(np.arange(-span,span+1)),0),axis=1),2)
    peaks=[]
    for i in range(int(.39*h),int(.8*h)):
        start=max(0,i-int(.08*h))
        reach=width[i]
        if reach<.8*w or reach!=max(width[i-5:i+6]):continue
        if reach-min(width[start:i])<.095*w:continue
        if peaks and i-peaks[-1]<.095*h:continue
        peaks.append(i)
    if len(peaks)>=2:
        for n,i in enumerate(peaks[:5]):
            x=width[i]
            lock('hair.fan'+str(n),[
                [.48*w,i-.072*h,.151*w,depth-.18*w,.24*w],
                [.736*w,i+.025*h,.127*w,depth-.105*w,.20*w],
                [.91*x,i+.047*h,.079*w,depth-.06*w,.145*w],
                [x,i,.017*w,depth,.026*w]],True)
        lock('hair.temple',[
            [.51*w,.50*h,.13*w,depth-.43*w,.15*w],
            [.58*w,.64*h,.13*w,depth-.53*w,.145*w],
            [.62*w,.79*h,.10*w,depth-.46*w,.12*w],
            [.53*w,.90*h,.027*w,depth-.52*w,.05*w]],True)
    notes.append('Traced a raised hair arch. Check depth and clump roots in profile.')
