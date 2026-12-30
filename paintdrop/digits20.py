"""Single-shell quad extremities with shared finger webs, UVs and rest weights.

The cage uses a distal axis (T), thumb/big-toe axis (U), and a dorsal
axis (H). Only the last step places this normalized construction on a rig.
"""
import math
import bpy
import numpy as np

from . import clothing as cf, forms, motion, anatomy20 as a
from .tailor import number

# Across the hand/foot from lateral to medial. Each distal branch is one
# eight-edge opening. Adjacent branches share their two web edges.
FINGERS = ('little', 'ring', 'middle', 'index')
TOES = ('little toe', 'fourth toe', 'third toe', 'second toe', 'big toe')


class Shell:
    def __init__(self):
        self.v = []
        self.faces = []
        self.uv = []
        self.nails = []
        self.labels = {}
        self.weights = {}

    def point(self, xyz, label, skin):
        idx = len(self.v)
        self.v.append(xyz)
        self.labels.setdefault(label,[]).append(idx)
        for name, weight in skin.items():
            if name and weight>0:
                self.weights.setdefault(name,[]).append((idx,weight))
        return idx

    def face(self, corners, rect, nail=False):
        left,bottom,right,top = rect
        self.faces.append(corners)
        self.uv.append(((left,bottom),(right,bottom),(right,top),(left,top)))
        if nail: self.nails.append(len(self.faces)-1)

    def bridge(self, near, far, box, omit=(), nail=False):
        x,y,w,h = box
        count = len(near)
        for i in range(count):
            if i in omit: continue
            j=(i+1)%count
            self.face((near[i],near[j],far[j],far[i]),
                      (x+i*w/count,y,x+(i+1)*w/count,y+h),nail and i in (0,1))

    def cap(self, ring, center, x, y):
        # Four quads, no fan or high-valence pole at the tip.
        for i in range(4):
            k=2*i
            self.face((ring[k],ring[k+1],ring[(k+2)%8],center),
                      (x+i*.021,y,x+i*.021+.018,y+.018))

    def grid_cap(self, rows, x, y, w, h):
        cols = len(rows[0])-1
        n = len(rows)-1
        for j,(one,two) in enumerate(zip(rows,rows[1:])):
            for i in range(cols):
                self.face((one[i],one[i+1],two[i+1],two[i]),
                          (x+w*i/cols,y+h*j/n,x+w*(i+1)/cols,y+h*(j+1)/n))

    def check(self):
        # Consistent winding by shared edges, with explicit closed-shell tests.
        edges = {}
        for i,poly in enumerate(self.faces):
            for u,v in zip(poly,poly[1:]+poly[:1]):
                edges.setdefault((min(u,v),max(u,v)),[]).append((i,u<v))
        if any(len(x)!=2 for x in edges.values()) or len(self.v)-len(edges)+len(self.faces)!=2:
            raise ValueError('Extremity has an invalid branching ring')
        neighbors = [[] for f in self.faces]
        for (i,s),(j,t) in edges.values():
            neighbors[i].append((j,s==t))
            neighbors[j].append((i,s==t))
        todo=[0]
        flip={0:False}
        while todo:
            i=todo.pop()
            for j,relation in neighbors[i]:
                sense=flip[i]^relation
                if j not in flip:
                    flip[j]=sense
                    todo.append(j)
                elif flip[j]!=sense:
                    raise ValueError('Check extremity winding')
        if len(flip)!=len(self.faces):
            raise ValueError('Extremity has disconnected patches')
        q = np.array(self.v,float)
        f = np.array(self.faces)
        a,b,c,d = q[f].transpose(1,0,2)
        volume = np.einsum('ij,ij->i',a,np.cross(b,c)+np.cross(c,d))
        inward = np.dot(volume,1-2*np.array([flip[i] for i in range(len(f))],int))<0.
        for i in range(len(f)):
            if flip[i]!=inward:
                self.faces[i]=self.faces[i][::-1]
                self.uv[i]=self.uv[i][::-1]
        triangles = np.vstack((f[:,[0,1,2]],f[:,[0,2,3]]))
        tree = forms.tree(q,triangles)
        if any(i<j and not set(triangles[i]).intersection(triangles[j])
               for i,j in tree.overlap(tree)):
            raise ValueError('Digits overlap at these dimensions. Use a smaller width or default curl.')


def _blend(a,b,t):
    if a==b: return {a:1.}
    return {a:1.-t,b:t}


def _skin(plan, key, t):
    root=plan['root']
    chain=plan['chains'].get(key,())
    if not chain: return {root:1.}
    p=(.04,.43,.76) if len(chain)==3 else (.055,.58)
    a=root
    for k,b in enumerate(chain):
        if t<p[k]+.09:
            return _blend(a,b,float(np.clip((t-p[k]+.09)/.18,0.,1.)))
        a=b
    return {a:1.}


def _branch(s, plan, label, base, path, size, chart, foot=False):
    """Two support loops at each knuckle plus a dorsal nail bed and pulp."""
    # Along digit, relative width, dorsal height, palmar height.
    steps = ((.13,1.,.90,1.),(.22,.89,.81,.92),(.354,.90,.86,.93),
             (.42,1.02,1.035,.808),(.49,.93,.86,.91),(.62,.828,.80,.90),
             (.715,.83,.83,.88),(.762,.91,.92,.81),(.813,.81,.82,.888),
             (.88,.804,.80,.89),(.94,.74,.74,.758),(.982,.49,.56,.51))
    if foot:
        steps = ((.205,1.,.90,1.),(.33,.89,.81,.92),(.47,.92,.86,.93),
                 (.55,.97,.97,.94),(.625,.914,.85,.87),(.74,.88,.83,.92),
                 (.84,.85,.81,.93),(.93,.748,.74,.77),(.979,.46,.51,.49))
    prev=base
    x=.009+.197*chart
    corners=np.arange(8)*(-math.pi/4)+3*math.pi/4
    for row,(t,r,top,low) in enumerate(steps):
        center,across,dorsal=path(t)
        ring=[]
        for j,angle in enumerate(corners):
            h=math.sin(angle)
            outward = h*(top if h>=0 else low)
            if h>.5 and t>(.62 if foot else .755):
                # A flatter dorsal distal phalanx, at full density on the cage.
                outward = top*(.92 if j in (0,2) else 1.055)
            ring.append(s.point(center+size*(r*math.cos(angle)*across+outward*dorsal),
                                label,_skin(plan,label,t)))
        y=.005+.43*row/len(steps)
        s.bridge(prev,ring,(x,y,.188,.43/len(steps)),nail=(t>.73 if foot else t>.86))
        prev=ring
    center,_,_=path(1.)
    s.cap(prev,s.point(center,label,_skin(plan,label,1.)),x,.44)


def _last_loop(s, ring, n, skin, label):
    top,bot,mid=ring
    for i in range(2,2*n,2):
        mid[i] = s.point(.5*(np.asarray(s.v[top[i]])+s.v[bot[i]]),label,skin)
    for i in range(0,2*n,2):
        yield [top[i],top[i+1],top[i+2],mid[i+2],bot[i+2],bot[i+1],bot[i],mid[i]]


def _wrist(s, ring, skin, label):
    top,bot,mid=ring
    for i in range(1,len(top)-1):
        mid[i] = s.point(.5*(np.asarray(s.v[top[i]])+s.v[bot[i]]),label,skin)
    s.grid_cap([top,mid,bot],.005,.91,.34,.082)


def _ring(s, top, bot, skin, label, hidden=None, thumb=False):
    upper=[]
    lower=[]
    for i,(a,b) in enumerate(zip(top,bot)):
        upper.append(None if hidden and hidden(i) else s.point(a,label,skin))
        lower.append(s.point(b,label,skin))
    mid=[None]*len(top)
    for i in ((0,) if thumb else (0,-1)):
        mid[i] = s.point(.5*(np.array(top[i])+bot[i]),label,skin)
    return (upper,lower,mid),upper+[mid[-1]]+lower[::-1]+[mid[0]]


def _hand(s,plan):
    w = plan['ratio']
    # t, half width, half thickness, thenar fullness, shift
    rows = [(-.045,.335,.189,0.,.005),
            (-.012,.342,.191,0.,.005),
            (.049,.361,.190,.024,.008),
            (.131,.398,.201,.046,.008),
            (.211,.438,.199,.063,.012),
            (.29,.458,.192,.061,.016),
            (.367,.49,.182,.033,.013),
            (.438,.503,.166,.012,.004),
            (.482,.500,.141,.003,0.),
            (.53,.487,.116,0.,0.)]
    label='palm'
    rings=[]
    prev=None
    for j,(t,r,h,mass,offset) in enumerate(rows):
        skin=_blend(plan['parent'],plan['root'],[.28,.52,.9,1.][min(j,3)])
        top=[]
        bot=[]
        for i,u in enumerate(np.linspace(-1,1,9)):
            c = max(0.,1.-u*u)
            y = t + min(1.,max(0.,(t-.28)*4))*(.009-.034*(u-.27)**2)
            x = w*(offset+u*r)
            z = w*(.02-.036*u*u-.034*max(-u,0.))
            shape = .66+.34*c**.5
            # Low dorsal ridges lead into the knuckles. Keep the center of
            # the palm shallower between the thenar and hypothenar pads.
            dorsal = (.018 if i%2 else -.003)*math.exp(-((t-.448)/.132)**2)
            tissue = (.86*math.exp(-((u-.65)/.43)**2)+.59*math.exp(-((u+.75)/.36)**2)
                      -.295*math.exp(-(u/.35)**2))
            top.append([x,y,z+w*(h*shape+dorsal)])
            bot.append([x,y,z-w*(h*shape+mass*tissue)])
        ring,loop=_ring(s,top,bot,skin,label,thumb=j==4)
        rings.append(ring)
        if prev is None:
            _wrist(s,ring,skin,label)
        else:
            s.bridge(prev,loop,(.005,.47+.423*(j-1)/9,.99,.423/9),omit=(8,9) if j in (4,5) else ())
        prev=loop
    # A radial branch from the thenar pad, not a floating fifth cylinder.
    left,center,right = rings[3:6]
    thumb=[left[0][-1],center[0][-1],right[0][-1],right[2][-1],
           right[1][-1],center[1][-1],left[1][-1],left[2][-1]]
    def thumb_path(t):
        radial = math.exp(-4.6*t)
        c = np.array([w*(.451+.242*(1.-radial)+.093*t-.056*t*t),
                      .21+.385*t**1.43,-w*(.057+.425*t)])
        # Rotate the nail toward the thumb side as the shaft comes forward.
        theta = min(1.,1.95*t)*math.pi*.52
        u = np.array([-math.sin(theta),math.cos(theta),0.])
        normal = np.array([0.,0.,1.])
        roll = .85*t
        return c,u*math.cos(roll)+normal*math.sin(roll),normal*math.cos(roll)-u*math.sin(roll)
    _branch(s,plan,'thumb',thumb,thumb_path,w*.136,4)
    for i,base in enumerate(_last_loop(s,ring,4,skin,label)):
        pts=np.array([s.v[b] for b in base])
        origin=pts.mean(0)
        length=(.335,.427,.471,.436)[i]
        if plan['style']=='stylized':
            length*=.94
        fan=(-.037,-.009,.009,.037)[i]
        angle=plan['bend']+(.19,.09,0.,-.024)[i]
        def path(t):
            theta=angle*(.32+.68*t)
            axis=np.array([0.,math.cos(theta),-math.sin(theta)])
            c=origin+axis*length*t+[w*fan*t,0.,0.]
            dorsal=np.array([0.,math.sin(theta),math.cos(theta)])
            return c,np.array([1.,0.,0.]),dorsal
        _branch(s,plan,FINGERS[i],base,path,w*(.098,.108,.113,.111)[i],i)

def _foot(s,plan):
    """Ankle opening above a rounded heel, arch, ball and five toe roots."""
    w=plan['ratio']
    # Width profile, dorsal height, sole center, medial arch, lateral shift.
    rows=[(.002,.117,.164,.062,.0,.0),
          (.028,.246,.233,.019,.0,.0),
          (.085,.308,.261,.003,.0,.0),
          (.154,.331,.278,0.,.003,.0),
          (.23,.332,.286,0.,.014,-.003),
          (.301,.330,.279,.012,.041,-.012),
          (.371,.328,.249,.017,.056,-.024),
          (.445,.342,.215,.019,.062,-.033),
          (.533,.405,.18,.011,.048,-.035),
          (.615,.467,.155,.004,.019,-.026),
          (.687,.495,.143,.0,.004,-.006),
          (.76,.492,.122,.0,.0,.0),
          (.827,.474,.10,.006,.0,.0)]
    edges=np.array([-.5,-.418,-.336,-.253,-.17,-.079,.012,.117,.222,.361,.50])*2
    skin={plan['root']:1.}
    label='foot'
    rings=[]
    prev=None
    for j,(t,r,h,base,arch,shift) in enumerate(rows):
        top=[]
        bot=[]
        for i,u in enumerate(np.linspace(-1.,1.,11)):
            v=u+(edges[i]-u)*max(0.,min(1.,(t-.475)/.25))
            x=w*(r*v+shift)
            y=t - (.06*max(0.,-u)+.012*u*u)*max(0.,min(1.,(t-.45)/.25))
            dome=max(0.,1.-u*u)**.5
            ridge=arch*(.5+.5*u)
            top.append([x,y,h*(.684+.316*dome)+ridge*.4])
            bot.append([x,y,base+.024*(1.-dome)+ridge])
        drop=(lambda i: 2<i<8) if 2<j<6 else None
        ring,loop=_ring(s,top,bot,skin,label,drop)
        rings.append(ring)
        if prev is None:
            _wrist(s,ring,skin,label)
        else:
            s.bridge(prev,loop,(.005,.47+.423*(j-1)/12,.99,.423/12),
                     omit=range(2,8) if 2<j<=6 else ())
        prev=loop
    # Raise an elliptical, asymmetric malleolus instead of capping the instep.
    ankle=(rings[2][0][2:8]+[r[0][8] for r in rings[2:6]]+
           rings[6][0][8:2:-1]+[r[0][2] for r in rings[6:2:-1]])
    prev=ankle
    theta=(np.arange(20)-3)*math.pi/10
    for j,(height,r,depth) in enumerate(((.334,.275,.139),(.399,.314,.138),
                                         (.455,.302,.13),(.514,.274,.124),
                                         (.55,.28,.121))):
        loop=[]
        weight=_blend(plan['root'],plan['parent'],[.06,.29,.56,.89,1.][j])
        for ang in theta:
            x=math.sin(ang)
            # Lateral ankle peak sits slightly lower.
            bump=.047*(max(0.,-x)**6 if j==1 else max(0.,x)**6 if j==2 else 0.)
            p=[w*(r+bump)*x,.219-depth*math.cos(ang),height+.022*x]
            loop.append(s.point(p,'ankle',weight))
        s.bridge(prev,loop,(.355,.914+j*.016,.432,.016))
        prev=loop
    rows=[prev[:7]]
    for y in range(1,4):
        row=[prev[20-y]]
        for i in range(1,6):
            u=i/3.-1
            p=[w*.246*u,.219+.083*(y/2-1),.55+.022*u]
            row.append(s.point(p,'ankle',weight))
        rows.append(row+[prev[6+y]])
    rows.append(prev[16:9:-1])
    s.grid_cap(rows,.8,.91,.19,.08)
    for i,base in enumerate(_last_loop(s,ring,5,skin,label)):
        pts=np.array([s.v[b] for b in base])
        origin=pts.mean(0)
        length=(.102,.129,.145,.162,.178)[i]
        size=w*(.073,.076,.082,.095,.125)[i]
        def path(t):
            z=origin[2]*(1.-t)+.945*size*t-.005*math.sin(math.pi*t)
            y=origin[1]+length*t
            x=origin[0]+w*(i-2)*.009*t
            return np.array([x,y,z]),np.array([1.,0.,0.]),np.array([0.,0.,1.])
        _branch(s,plan,TOES[i],base,path,size,i,True)

def _chains(rig,spec,side,kind):
    """Paintdrop, common Mixamo names, and explicit mapping via design.bones."""
    if not rig: return {}
    import re
    aliases=spec.get('bones',{})
    table={re.sub('[._ -]','',b.name.lower().split(':')[-1].removeprefix('def-')):b.name
           for b in rig.data.bones if b.use_deform}
    long='left' if side=='L' else 'right'
    def resolve(key,names):
        if key in aliases:
            b=rig.data.bones[aliases[key]]
            if not b.use_deform: raise ValueError('Use deforming digits')
            return b.name
        return next((table[n] for n in names if n in table),None)
    if kind=='foot':
        key='toe'+side
        bone=resolve(key,[key.lower(),long+'toebase','toe'+side.lower()+'01'])
        return {word:[bone] for word in TOES} if bone else {}
    result={}
    for i,word in enumerate(a.DIGITS):
        names=[]
        for j in range(3):
            key='f%s%d_%d'%(side,i,j)
            options=['f%s%d%d'%(side.lower(),i,j)]
            for k in (word,'pinky' if word=='little' else word):
                options.extend([long+'hand'+k+str(j+1),k+'0'+str(j+1)+side.lower(),
                                'f'+k+'0'+str(j+1)+side.lower()])
            bone=resolve(key,options)
            if not bone: break
            names.append(bone)
        if names: result[word]=names
    return result


def _plan(obj, spec, side, kind, cache):
    style=spec.get('style','natural')
    if style not in ('natural','stylized'):
        raise ValueError('Use natural or stylized extremities')
    rig=cf._rig(obj)
    bones=motion.mapped(rig,spec) if rig else {}
    root=bones.get(kind+side)
    joint=bones.get(('farm' if kind=='hand' else 'shin')+side)
    if rig and (not root or not root.use_deform):
        raise ValueError('Map a deforming '+kind+side+' bone in design.bones')
    chains=_chains(rig,spec,side,kind)
    reference=rig or obj
    mm=1000.*cf._scale(reference)
    sign=a._direction(bones,spec)
    lr=sign*(-1 if side=='L' else 1)
    src='rig' if root else 'origin'
    if root:
        anchor=np.array(root.head_local)
    elif 'origin' in spec:
        if spec.get('side','both')=='both':
            raise ValueError('Supply a single side for a local origin')
        anchor=np.asarray(spec['origin'],float)
        if anchor.shape!=(3,) or not np.isfinite(anchor).all():
            raise ValueError('Enter a local XYZ wrist or ankle position')
    elif kind in obj.vertex_groups:
        src='region'
        if 'region' not in cache:
            cache['region']=forms.coords(obj)[forms.weights(obj,kind)>.5]
        region=cache['region']
        cloud=region[lr*region[:,0]>0]
        if len(cloud)<10: raise ValueError('Missing '+kind+' on '+side)
        anchor=np.median(cloud[cloud[:,2]>=np.percentile(cloud[:,2],85)],0)
    else:
        raise ValueError('Choose a rig or reconstruction, or set design.origin and a side')
    bend=.16
    width_ratio=.445 if kind=='hand' else .401
    if kind=='hand':
        length=joint.length*.735 if joint else .18/mm*1000.
        along=a._unit(np.array(joint.tail_local-joint.head_local)) if joint else np.array([0.,0.,-1.])
        across=np.array([0.,float(sign),0.])
        if src=='region':
            length=float(np.ptp(cloud[:,2]))*1.06
            along=a._unit(np.median(cloud[cloud[:,2]<=np.percentile(cloud[:,2],8)],0)-anchor)
        joints=[rig.data.bones[chains[k][0]] for k in FINGERS if k in chains]
        if len(joints)==4:
            start=np.array([b.head_local for b in joints],float)
            distal=start.mean(0)-anchor
            spread=start[-1]-start[0]
            if .12*length<np.linalg.norm(distal)<length and np.linalg.norm(spread)>.1*length:
                along=a._unit(distal)
                across=spread
                length=np.linalg.norm(distal)/.513
                width_ratio=np.clip(np.linalg.norm(spread)/(.73*length),.35,.52)
            else:
                joints=[]
        if np.linalg.norm(np.cross(across,along))<.000001:
            across=np.eye(3)[np.argmin(abs(along))]
        across=a._unit(across-along*(along@across))
        dorsal=np.cross(across,along)*(1. if side=='L' else -1.)
        if len(joints)==4:
            terminal=np.mean([rig.data.bones[chains[k][-1]].tail_local[:] for k in FINGERS],0)
            axis=terminal-start.mean(0)
            bend=np.clip(math.atan2(-axis@dorsal,axis@along),0.,.91)
        bend=math.radians(number(spec,'curl_degrees',math.degrees(bend),0.,55.))
        origin=anchor
    else:
        across=np.array([-lr,0.,0.])
        along=np.array([0.,sign,0.])
        dorsal=np.array([0.,0.,1.])
        length=joint.length*.536 if joint else .245/mm*1000.
        drop=.407*length
        if src=='region':
            length=float(np.ptp(cloud[:,1]))
            drop=anchor[2]-np.min(cloud[:,2])
        elif root and root.name in obj.vertex_groups:
            if 'q' not in cache:
                cache['q'],_=motion.local(obj,rig)
                cache['groups']=a._groups(obj,{bones[k].name for k in ('footL','footR') if k in bones})
            cloud=cache['q'][cache['groups'][root.name]>.35]
            if len(cloud)>=12:
                # Foot bones can point up the shin. Measure the sole instead.
                span=float(np.ptp(cloud[:,1]))*1.07
                length=np.clip(span,.77*length,1.2*length)
                drop=np.clip(anchor[2]-np.percentile(cloud[:,2],1),.26*length,.55*length)
    inferred=length
    length=number(spec,'length_mm',length*mm,1.,5000.)/mm
    ratio=number(spec,'width_mm',length*mm*width_ratio*(1.055 if style=='stylized' else 1.),
                 length*mm*.30,length*mm*.585)/(length*mm)
    if kind=='foot':
        if chains:
            toe=np.array(rig.data.bones[chains['big toe'][0]].head_local)-anchor
            if np.linalg.norm(toe[:2])>.1*inferred:
                along=a._unit(np.array([toe[0],toe[1],0.]))
                across=np.cross(along,dorsal)*(1 if side=='L' else -1)
            if root.name not in obj.vertex_groups and -toe[2]>.05*inferred:
                drop=np.clip(-toe[2]+.092*inferred,.26*inferred,.55*inferred)
        origin=anchor-.219*along*length-drop*dorsal*(length/inferred)
    axes=np.vstack((across,along,dorsal))
    paths={}
    if kind=='hand' and not set(spec).intersection(('curl_degrees','length_mm','width_mm')):
        for key,names in chains.items():
            if len(names)==3:
                chain=[rig.data.bones[k] for k in names]
                joints=np.array([b.head_local[:] for b in chain]+[chain[-1].tail_local[:]])
                paths[key]=((joints-origin) @ axes.T)/length
    return dict(side=side,kind=kind,sign=sign,style=style,mm=mm,length=length,ratio=ratio,paths=paths,
                origin=origin,axes=axes,bend=bend,root=root.name if root else None,
                parent=joint.name if joint and joint.use_deform else root.name if root else None,
                chains=chains,source=src)


def _align(shell,plan):
    """Follow measured phalanges. Back off if observed chains collide."""
    v=np.array(shell.v)
    delta=np.zeros_like(v)
    # Bind each distal support loop to an interpolated point on the chain.
    ts=np.array([.13,.22,.354,.42,.49,.62,.715,.762,.813,.88,.94,.982])
    for key,chain in plan['paths'].items():
        ids=np.array(shell.labels[key])
        centers=v[ids[:-1]].reshape(len(ts),8,3).mean(1)
        target=np.array([np.interp(ts,[0.,.42,.762,1.],col) for col in chain.T]).T
        d=target-centers
        # Preserve the web and rounded tip silhouette. Correct shaky tips less.
        d *= (np.minimum(.113/np.maximum(np.linalg.norm(d,axis=1),.0001),1.)*
              a.ramp(.041,.47,ts))[:,None]
        delta[ids[:-1]]=np.repeat(d,8,axis=0)
        delta[ids[-1]]=d[-1]
    f=np.array(shell.faces)
    triangles=np.vstack((f[:,[0,1,2]],f[:,[0,2,3]]))
    def normals(q):
        x,y,z=q[triangles].transpose(1,0,2)
        return np.cross(y-x,z-x)
    before=normals(v)
    for strength in (.76,.5,.3,.14):
        q=v+strength*delta
        if (np.einsum('ij,ij->i',before,normals(q))<.24*np.einsum('ij,ij->i',before,before)).any():
            continue
        tree=forms.tree(q,triangles)
        if any(i<j and not set(triangles[i]).intersection(triangles[j]) for i,j in tree.overlap(tree)):
            continue
        shell.v=q
        return strength
    return 0.


def _create(source, plan, shell, meshes, created):
    side=plan['side']
    rig=cf._rig(source)
    name='PD | '+plan['kind'].title()+'.'+side
    me=bpy.data.meshes.new(name)
    meshes.append(me)
    me.from_pydata(shell.v,[],shell.faces)
    me.update()
    me.shade_smooth()
    uv=me.uv_layers.new(name='UVMap')
    uv.data.foreach_set('uv',np.asarray(shell.uv,'f').ravel())
    obj=bpy.data.objects.new(name,me)
    created.append(obj)
    bpy.context.collection.objects.link(obj)
    obj['pd_extremity']=plan['kind']
    obj['pd_side']=side
    obj['pd_source']=source.name
    obj['pd_forward']='+Y' if plan['sign']>0 else '-Y'
    obj['pd_axes']=plan['axes'].ravel().tolist()
    obj.parent=rig or source
    obj.matrix_world=(rig or source).matrix_world.copy()
    for name,ids in shell.labels.items():
        obj.vertex_groups.new(name='PD region | '+name+'.'+side).add(ids,1.,'REPLACE')
    if plan['kind']=='foot':
        ids=[k for name in TOES for k in shell.labels[name]]
        obj.vertex_groups.new(name='PD region | toes.'+side).add(ids,1.,'REPLACE')
    for name,values in shell.weights.items():
        group=obj.vertex_groups.new(name=name)
        # Weight ramps are shared by each support loop. Keep the original
        # complementary values and use one Blender write per distinct ramp.
        levels={}
        for i,w in values:
            levels.setdefault(w,[]).append(i)
        for w,ids in levels.items():
            group.add(ids,float(w),'REPLACE')
    if rig:
        deform=obj.modifiers.new('PD | Joint weights','ARMATURE')
        deform.object=rig
        deform.use_deform_preserve_volume=True
    mod=obj.modifiers.new('PD | Editable loops','SUBSURF')
    mod.levels=1
    mod.render_levels=1
    return obj


def blueprints(obj,spec):
    """Measure both sides in a single pass, without holding Blender references."""
    kind=spec.get('kind','hand')
    if kind not in ('hand','foot'):
        raise ValueError('Choose hand or foot')
    side=a._side(spec)
    cache={}
    return [_plan(obj,spec,s,kind,cache) for s in ('LR' if side=='both' else side)]


def build(obj,spec,apply,measured=None):
    """No cut or hide on the original. Review joints before replacing the old part."""
    plans=[]
    report=[]
    for plan in measured or blueprints(obj,spec):
        s,kind=plan['side'],plan['kind']
        shell=Shell()
        (_hand if kind=='hand' else _foot)(shell,plan)
        if plan['paths']: _align(shell,plan)
        shell.v=(np.asarray(shell.v)@plan['axes']*plan['length']+plan['origin']).tolist()
        shell.check()
        plans.append((plan,shell))
        report.append(dict(side=s,source=plan['source'],quads=len(shell.faces),
                           length_mm=round(float(plan['length']*plan['mm']),2),
                           width_mm=round(float(plan['length']*plan['mm']*plan['ratio']),2),
                           bones=len(shell.weights),digits=5))
    if apply:
        created,meshes,mats=[],[],[]
        try:
            for name,color in (('Skin',(.46,.25,.18)),('Nails',(.62,.37,.32))):
                mat=bpy.data.materials.new('PD | '+kind.title()+' '+name)
                mats.append(mat)
                mat.diffuse_color=(*color,1.)
                mat.use_nodes=True
                bsdf=mat.node_tree.nodes.get('Principled BSDF')
                bsdf.inputs['Base Color'].default_value=(*color,1.)
                bsdf.inputs['Roughness'].default_value=.52 if name=='Skin' else .36
            for item,(plan,shell) in zip(report,plans):
                part=_create(obj,plan,shell,meshes,created)
                for mat in mats:
                    part.data.materials.append(mat)
                for i in shell.nails:
                    part.data.polygons[i].material_index=1
                item['object']=part.name
            bpy.context.view_layer.update()
        except Exception:
            for part in created: bpy.data.objects.remove(part,do_unlink=True)
            for me in meshes:
                if not me.users: bpy.data.meshes.remove(me)
            for mat in mats:
                if not mat.users: bpy.data.materials.remove(mat)
            raise
    return dict(kind=kind,parts=report,note='Separate parts. Check joint motion and fit the seam before replacing the originals.')
