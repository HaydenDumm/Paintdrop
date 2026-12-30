"""Measured faults of a head with hair, and one small contact sheet. Reads the scene, changes nothing.

Everything is measured in world space on the stored mesh (basis plus shape keys, no modifiers),
so the character has to stand in its rest pose. Limits are mm on a head of 240 mm, chin to crown."""
import math
import struct
import zlib
from pathlib import Path
import tempfile

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

FIX={'fringe_gap':('hair_fit',{'mode':'fringe'}),'floating_root':('hair_fit',{'mode':'roots'}),
     'hair_in_face':('hair_fit',{'mode':'clear'}),'hair_cross':('hair_fit',{'mode':'clear'}),
     'mouth_membrane':('mouth',{'parts':['membrane']}),'mouth_see_through':('mouth',{'parts':['bag']}),
     'no_teeth':('mouth',{'parts':['teeth','bag','tongue']}),'landmark':('face_match',{})}


# ---------- reading ----------
def mesh_object(name,what):
    obj=bpy.data.objects.get(name) if name else None
    if obj is None or obj.type!='MESH':
        raise ValueError('Name the '+what+' mesh' if not name else f'No {what} mesh called {name}')
    return obj


def names(value):
    return [value] if isinstance(value,str) else list(value or [])


class Geo:
    """World-space arrays of one mesh object."""
    def __init__(self,obj):
        m=obj.data
        self.obj,self.name=obj,obj.name
        M=np.array(obj.matrix_world)
        self.R,self.t=M[:3,:3],M[:3,3]
        keys=m.shape_keys.key_blocks if m.shape_keys else None
        self.P=self.read(keys[0].data if keys else m.vertices)
        self.keys={k.name:k for k in keys[1:]} if keys else {}
        m.calc_loop_triangles()
        self.T=self.ints(m.loop_triangles,'vertices',3)
        self.corner=self.ints(m.loop_triangles,'loops',3)
        self.mat=self.ints(m.loop_triangles,'material_index',1)[:,0]
        if np.linalg.det(self.R)<0:
            self.T,self.corner=self.T[:,::-1],self.corner[:,::-1]
        self.E=self.ints(m.edges,'vertices',2)
        use=np.zeros(len(self.E),int)
        np.add.at(use,self.ints(m.loops,'edge_index',1)[:,0],1)
        self.border=self.E[use==1]
        self._lab=self.shown=None

    def read(self,data):
        a=np.empty(len(data)*3,'f')
        data.foreach_get('co',a)
        return a.reshape(-1,3).astype(float)@self.R.T+self.t

    @staticmethod
    def ints(data,attr,n):
        a=np.empty(len(data)*n,'i')
        data.foreach_get(attr,a)
        return a.reshape(-1,n).astype(int)

    def delta(self,name):
        return self.read(self.keys[name].data)-self.P if name else np.zeros_like(self.P)

    def find(self,label,design):
        want=str((design.get('keys') or {}).get(label,label)).lower()
        return next((k for k in self.keys if k.lower()==want),None)

    @property
    def lab(self):
        if self._lab is None:
            self._lab=components(len(self.P),self.E)
        return self._lab


def components(n,E):
    lab=np.arange(n)
    a,b=E.T if len(E) else (np.zeros(0,int),)*2
    while True:
        low=np.minimum(lab[a],lab[b])
        new=lab.copy()
        for i in (a,b,lab[a],lab[b]):
            np.minimum.at(new,i,low)
        new=new[new]
        if (new==lab).all():
            return np.unique(lab,return_inverse=True)[1]
        lab=new


def tree(*parts):
    """BVH over (points, triangles) pairs."""
    P,T,n=[],[],0
    for p,t in parts:
        P.append(p)
        T.append(t+n)
        n+=len(p)
    return BVHTree.FromPolygons(np.vstack(P).tolist(),np.vstack(T).tolist())


def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)


def normals(P,T):
    n=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]])
    out=np.zeros_like(P)
    for i in T.T:
        np.add.at(out,i,n)
    return unit(out)


def border_loops(E):
    if not len(E):
        return []
    ids,inv=np.unique(E,return_inverse=True)
    lab=components(len(ids),inv.reshape(-1,2))
    edge=lab[inv.reshape(-1,2)[:,0]]
    return [(ids[lab==k],E[edge==k]) for k in range(lab.max()+1)]


def sphere(n):
    i=np.arange(n)+.5
    z=1-2*i/n
    a=math.pi*(1+5**.5)*i
    r=np.sqrt(1-z*z)
    return np.c_[r*np.cos(a),r*np.sin(a),z]


class Face:
    """The head, its neighbours and where eyes and mouth are."""
    def __init__(self,design):
        self.design=design
        self.head=h=Geo(mesh_object(design.get('head'),'head'))
        if not len(h.T):
            raise ValueError('The head mesh has no faces')
        fwd=design.get('forward') or bpy.context.scene.get('pd21_forward') or '-Y'
        if fwd not in ('+Y','-Y'):
            raise ValueError('forward is +Y or -Y')
        self.f=f=1. if fwd=='+Y' else -1.
        self.fwd=np.array([0,f,0])
        P=h.P
        self.y=P[:,1]*f
        lo,hi=P.min(0),P.max(0)
        # chin: lowest place on the middle line that is nearly as far forward as the face
        main=np.bincount(h.lab).argmax()
        mid=np.median(P[h.lab==main],0)
        self.cx=float((lo[0]+hi[0])/2)
        line=abs(P[:,0]-self.cx)<.12*(hi[0]-lo[0])
        depth=self.y.max()-self.y.min()
        front=line&(self.y>self.y.max()-.32*depth)
        self.chin=float(P[front,2].min()) if front.any() else float(lo[2])
        self.top=float(hi[2])
        self.height=max(self.top-self.chin,1e-6)
        self.mm=self.height/.24*.001
        self.width=float(hi[0]-lo[0])
        self.mid=np.array([self.cx,mid[1],(self.chin+self.top)/2])
        near=lambda o:np.linalg.norm(np.clip(self.mid,*bounds(o))-self.mid)<self.height
        meshes=[o for o in bpy.context.scene.objects if o.type=='MESH' and o!=h.obj and len(o.data.polygons)
                and not o.hide_get() and not o.hide_viewport]
        word=lambda o,*w:any(x in o.name.lower() for x in w)
        hair=[mesh_object(n,'hair') for n in names(design.get('hair'))] if 'hair' in design else \
            [o for o in meshes if word(o,'hair') and not word(o,'pin','clip','band','tie') and len(o.data.vertices)>150 and near(o)]
        eyes=[mesh_object(n,'eye') for n in names(design.get('eyes'))] if 'eyes' in design else \
            [o for o in meshes if word(o,'eye') and not word(o,'brow','lash','lid','glass') and near(o)]
        teeth=[mesh_object(n,'teeth') for n in names(design.get('teeth'))] if design.get('teeth') else \
            [o for o in meshes if word(o,'teeth','tooth') and near(o)]
        self.hair=[Geo(o) for o in hair]
        self.eyes=[Geo(o) for o in eyes]
        self.teeth=[Geo(o) for o in teeth]
        self.parts=[Geo(mesh_object(n,'part')) for n in names(design.get('parts'))]
        used={g.name for g in self.hair+self.eyes+self.teeth+self.parts}
        self.others=[Geo(o) for o in meshes if o.name not in used and near(o)]
        self.blink,self.open=h.find('blink',design),h.find('open',design)
        self.tree=tree((P,h.T))
        self.N=normals(P,h.T)
        self.eye_boxes()
        self.mouth()

    def eye_boxes(self):
        """List of (centre, half sizes) of the two eyes."""
        self.eye=[]
        for g in self.eyes:
            lab=g.lab if len(self.eyes)==1 else np.zeros(len(g.P),int)
            for k in np.unique(lab):
                p=g.P[lab==k]
                if len(p)>20:
                    self.eye.append((p.mean(0),np.ptp(p,0)/2))
        if not self.eye and self.blink:
            d=np.linalg.norm(self.head.delta(self.blink),axis=1)
            for side in (-1,1):
                p=self.head.P[(d>.25*d.max())&((self.head.P[:,0]-self.cx)*side>0)]
                if d.max()>self.mm and len(p)>3:
                    self.eye.append(((p.min(0)+p.max(0))/2,np.ptp(p,0)/2))
        self.brow=max((c[2]+s[2] for c,s in self.eye),default=self.chin+.52*self.height)

    def mouth(self):
        """Lip points: `up` stays and `low` leaves with the open key, though they touch at rest."""
        self.lips=None
        if not self.open:
            return
        h,mm=self.head,self.mm
        d=h.delta(self.open)
        drop=-d[:,2]
        big=drop.max()
        if big<2*mm:
            return
        zone=np.nonzero((self.y>self.y.max()-.33*np.ptp(self.y))&(self.N@self.fwd>-.6)&(h.P[:,2]>self.chin)&(abs(h.P[:,0]-self.cx)<.3*self.width))[0]
        up,low=zone[drop[zone]<.3*big],zone[drop[zone]>.55*big]
        if len(up)<3 or len(low)<3:
            return
        gap=h.P[low][:,None]-h.P[up][None]
        dist=np.linalg.norm(gap,axis=2)
        u,l=up[dist.min(0)<3*mm],low[dist.min(1)<3*mm]
        if len(u)<3 or len(l)<3:
            return
        p=h.P[np.r_[u,l]]
        # keep only the front lips, not lining or teeth behind them
        self.lips=u,l
        lo,hi=p.min(0),p.max(0)
        self.mouth_at=np.array([(lo[0]+hi[0])/2,np.median(p[:,1]),(lo[2]+hi[2])/2])
        self.mouth_half=max((hi[0]-lo[0])/2,4*mm)
        openP=h.P+d
        spots=[]
        for x in np.linspace(-.7,.7,9)*self.mouth_half+self.mouth_at[0]:
            a=u[abs(h.P[u,0]-x)<2.5*mm]
            b=l[abs(openP[l,0]-x)<2.5*mm]
            if len(a) and len(b):
                zt,zb=openP[a,2].min(),openP[b,2].max()
                y=max((openP[a,1]*self.f).max(),(openP[b,1]*self.f).max())
                if zt-zb>2.5*mm:
                    spots+=[(x,y*self.f,zb+(zt-zb)*s) for s in (.3,.5,.7)]
        self.spots=np.array(spots)
        self.openP=openP

    def near_eye(self,p,k=1.35,pad=3):
        out=np.zeros(len(p),bool)
        for c,s in self.eye:
            r=np.maximum(s*k,0)+pad*self.mm
            out|=(((p-c)[:,[0,2]]/r[[0,2]])**2).sum(1)<1
        return out&(p[:,1]*self.f>self.mid[1]*self.f)


def bounds(o):
    p=np.array(o.bound_box)@np.array(o.matrix_world)[:3,:3].T+np.array(o.matrix_world)[:3,3]
    return p.min(0),p.max(0)


# ---------- hair ----------
class Locks:
    """Every loose piece of the hair with a parameter 0 (root) to 1 (tip) along it."""
    def __init__(self,g):
        self.g,lab=g,g.lab
        self.n=lab.max()+1
        self.count=np.bincount(lab)
        first=np.full(self.n,len(lab))
        np.minimum.at(first,lab,np.arange(len(lab)))
        a=self.far(self.walk(first))
        d=self.walk(a)
        self.length=np.array([d[i] for i in self.far(d)])
        t=d/np.maximum(self.length[lab],1e-9)
        self.order=np.argsort(lab,kind='stable')
        self.start=np.r_[0,np.cumsum(self.count)]
        self.t=t

    def walk(self,seed):
        P,E=self.g.P,self.g.E
        L=np.linalg.norm(P[E[:,0]]-P[E[:,1]],axis=1)
        d=np.full(len(P),np.inf)
        d[seed]=0
        for _ in range(4000):
            new=d.copy()
            np.minimum.at(new,E[:,1],d[E[:,0]]+L)
            np.minimum.at(new,E[:,0],d[E[:,1]]+L)
            if np.array_equal(new,d):
                break
            d=new
        return np.where(np.isfinite(d),d,0)

    def far(self,d):
        i=np.lexsort((d,self.g.lab))
        return i[np.cumsum(self.count)-1]

    def ids(self,k):
        return self.order[self.start[k]:self.start[k+1]]


def nearest(bvh,points):
    """Signed distance (minus is inside), nearest point and normal per point."""
    d,at,nn=np.empty(len(points)),np.empty((len(points),3)),np.empty((len(points),3))
    for i,p in enumerate(points.tolist()):
        q,n,_,r=bvh.find_nearest(p)
        at[i],nn[i],d[i]=q,n,r
    return np.where(((points-at)*nn).sum(1)<0,-d,d),at,nn


def fringe(face,add,metrics):
    h,mm=face.head,face.mm
    if not face.hair:
        return
    c=h.P[h.T].mean(1)
    n=unit(np.cross(h.P[h.T[:,1]]-h.P[h.T[:,0]],h.P[h.T[:,2]]-h.P[h.T[:,0]]))
    ok=(c[:,2]>face.brow+4*mm)&(c[:,2]<face.brow+.75*(face.top-face.brow))&(n@face.fwd>.45)&(abs(c[:,0]-face.cx)<.36*face.width)
    ids=np.nonzero(ok)[0]
    ids=ids[::max(1,len(ids)//1500)]
    bvh=tree(*[(g.P,g.T) for g in face.hair])
    gap,at=[],[]
    for p,q in zip(c[ids],n[ids]):
        # between the skin normal and straight ahead: hair hangs in front, not above
        way=Vector(unit(q+face.fwd))
        r=bvh.ray_cast(Vector(p)+way*(.02*mm),way,70*mm)
        if r[0]:
            gap.append(r[3]/mm)
            at.append(r[0][:])
    metrics['fringe_cover']=round(len(gap)/max(len(ids),1),3)
    if len(gap)<12 or len(gap)<.04*len(ids):
        return
    gap=np.array(gap)
    med,p90=np.percentile(gap,[50,90])
    metrics.update(fringe_median_mm=round(float(med),1),fringe_p90_mm=round(float(p90),1))
    if med>8 or p90>14:
        over=max(med/8,p90/14)
        i=np.argsort(gap)[int(.9*(len(gap)-1))]
        add('fringe_gap',.35+.45*min(1,over-1),med if med/8>=p90/14 else p90,8 if med/8>=p90/14 else 14,'mm',at[i],
            f'Front hair hangs {med:.0f} mm (median) and {p90:.0f} mm (p90) off the forehead')


def roots(face,add,metrics):
    """Also finds hair under the facial skin, because both need to know which end is the root."""
    h,mm=face.head,face.mm
    bad,deep=[],[]
    eye_bvh=[tree((g.P,g.T)) for g in face.eyes]
    pierced=0
    count=0
    everything=[(g.P,g.T) for g in [h]+face.hair+face.parts+face.others]
    block=tree(*everything)
    owner=[np.full(len(h.T),-1)]
    for i,g in enumerate(face.hair):
        owner.append(g.lab[g.T[:,0]]+1000000*i)
    owner=np.concatenate(owner)
    rays=[Vector(v) for v in sphere(40)]
    for number,g in enumerate(face.hair):
        L=Locks(g)
        count+=L.n
        bvhs,info={},[]
        tl=g.lab[g.T[:,0]]
        order=np.argsort(tl,kind='stable')
        cut=np.r_[0,np.cumsum(np.bincount(tl,minlength=L.n))]
        for k in range(L.n):
            ids=L.ids(k)
            p,t=g.P[ids],L.t[ids]
            size=np.ptp(p,0)
            # a cap over the skull is scalp for everything that stands on it
            cap=size[0]>.6*face.width and size[1]>.55*np.ptp(h.P[:,1]) and np.percentile(np.linalg.norm(p-p.mean(0),axis=1),10)>.25*face.width
            ends=[ids[t<=max(.06,np.partition(t,min(3,len(t)-1))[min(3,len(t)-1)])],
                  ids[t>=min(.94,-np.partition(-t,min(3,len(t)-1))[min(3,len(t)-1)])]]
            wide=[]
            for e,q in ((ids[t<.15],ids[(t>.15)&(t<.35)]),(ids[t>.85],ids[(t<.85)&(t>.65)])):
                # thickness across the strand, not along it
                o=g.P[e]-g.P[e].mean(0)
                axis=unit(g.P[q].mean(0)-g.P[e].mean(0)) if len(q) else np.zeros(3)
                wide.append(np.linalg.norm(o-np.outer(o@axis,axis),axis=1).mean())
            near=[]
            for e in ends:
                d,_,_=nearest(face.tree,g.P[e[:24]])
                near.append(max(0,d.min()))
            touch=[n<10*mm and (g.P[e,1].mean()*face.f<face.mid[1]*face.f+.2*np.ptp(face.y) or g.P[e,2].mean()>face.brow+.6*(face.top-face.brow))
                   for n,e in zip(near,ends)]
            rise=g.P[ends[1],2].mean()-g.P[ends[0],2].mean()
            if touch[0]!=touch[1] and max(near)>2.5*min(near):
                # one end stands on the scalp; a tip that lies on the forehead does not count
                r=int(touch[1])
            elif max(wide)>1.35*min(wide):
                r=int(wide[1]>wide[0])
            elif abs(rise)>.4*L.length[k] and max(near)<2.5*min(near):
                r=int(rise>0)
            else:
                r=int(near[1]<near[0])
            if r:
                L.t[ids]=1-t
            info.append([cap,ends[r],near[r]/mm])
            bvhs[k]=tree((g.P,g.T[order[cut[k]:cut[k+1]]])) if cut[k+1]>cut[k] else None
        # a lock is rooted on the scalp, on a cap, or on the root part of a rooted lock
        good={k for k,(cap,_,d) in enumerate(info) if d<4 or cap}
        todo=[k for k in range(L.n) if k not in good and L.count[k]>=4]
        while todo:
            hit=[]
            for k in todo:
                pts=g.P[info[k][1][:12]]
                for j in good:
                    if bvhs[j] is None:
                        continue
                    for p in pts.tolist():
                        q,_,i,far=bvhs[j].find_nearest(p,4*mm)
                        # near the root of the other lock, or stuck into its side
                        if q and (info[j][0] or L.t[g.T[order[cut[j]+i]]].mean()<(.45 if far>2*mm else .85)):
                            hit.append(k)
                            break
                    if hit and hit[-1]==k:
                        break
            if not hit:
                break
            good|=set(hit)
            todo=[k for k in todo if k not in good]
        for k in todo:
            pts=g.P[info[k][1]]
            c=pts.mean(0)
            # a root nobody can see is no fault
            free=0
            for v in rays:
                q=Vector(c)
                for _ in range(8):
                    q,_,i,_=block.ray_cast(q,v)
                    if q is None or i>=len(owner) or owner[i]!=1000000*number+k:
                        break
                    q=q+v*(.02*mm)
                free+=q is None
            if free>=6:
                bad.append((info[k][2],c.tolist()))
        # hair under the visible facial skin
        y=g.P[:,1]*face.f
        caps=np.array([i[0] for i in info])[g.lab]
        zone=np.nonzero((y>face.y.max()-.6*np.ptp(face.y))&(g.P[:,2]>face.chin)&(g.P[:,2]<face.brow+.6*(face.top-face.brow))&
                        (abs(g.P[:,0]-face.cx)<.45*face.width)&(L.t>.25)&~caps)[0]
        if len(zone):
            d,at,nn=nearest(face.tree,g.P[zone])
            s=(d<-1*mm)&(d>-15*mm)&(nn@face.fwd>.35)&(at[:,1]*face.f>face.mid[1]*face.f)
            deep+=[(-a/mm,p) for a,p in zip(d[s],at[s].tolist())]
        for g2,b in zip(face.eyes,eye_bvh):
            o=tree((g.P,g.T)).overlap(b)
            if o:
                pierced+=len({a for a,_ in o})
                deep.append((3,g2.P[g2.T[o[0][1]]].mean(0).tolist()))
    metrics.update(locks=count,floating_roots=len(bad),hair_under_skin=len(deep),hair_in_eye=pierced)
    if bad:
        d,p=max(bad)
        add('floating_root',.1+.4*min(1,len(bad)/8)+.35*min(1,max(0,d-4)/20),d,4,'mm',p,f'{len(bad)} of {count} locks start in the air')
    if len(deep)>2 or pierced:
        d,p=max(deep)
        add('hair_in_face',(.35 if pierced else .1)+.4*min(1,len(deep)/60),d,1,'mm',p,
            f'{len(deep)} hair points under the facial skin'+(f', {pierced} hair faces through an eye' if pierced else ''))


def crossing(face,add,metrics):
    total,where,who=0,None,[]
    worn=[]
    locks=tree(*[(g.P,g.T) for g in face.hair]) if face.hair else None
    for part in face.parts:
        # A pin or a clip sits in the hair. It has to touch it, and it follows when the hair moves.
        if locks and np.ptp(part.P,0).max()<90*face.mm and np.median(nearest(locks,part.P)[0])<9*face.mm:
            worn.append(part.name)
            continue
        b=tree((part.P,part.T))
        n=0
        for g in face.hair:
            o=tree((g.P,g.T)).overlap(b)
            n+=len({a for a,_ in o})
            if o and where is None:
                where=g.P[g.T[o[0][0]]].mean(0).tolist()
        total+=n
        if n:
            who.append(part.name)
    if face.parts:
        metrics['hair_cross']=total
        metrics['worn_in_hair']=worn
    if total:
        add('hair_cross',.15+.5*min(1,total/200),total,0,'faces',where,'Hair cuts through '+', '.join(who[:3]))


# ---------- mouth ----------
def light(g,tri):
    """True when these triangles are painted tooth-white."""
    c=colours(g,(.9,.72,.62))[tri]
    if not len(c):
        return False
    c=c.reshape(-1,3).mean(0)
    return c.min()>.6 and np.ptp(c)<.22


def mouth(face,add,metrics):
    if face.lips is None:
        metrics['mouth']='no opening found' if face.open else 'no open key'
        if not face.open:
            return
    if face.lips is None:
        # A closed skin that is only pulled down is not an opening, so nothing can be seen through it.
        return
    h,mm=face.head,face.mm
    m,half=face.mouth_at,face.mouth_half
    inside=lambda p:(abs(p[:,0]-m[0])<1.1*half)&(abs(p[:,2]-m[2])<16*mm)&(p[:,1]*face.f<m[1]*face.f+3*mm)&(p[:,1]*face.f>m[1]*face.f-60*mm)
    have=any(inside(g.P).sum()>12 for g in face.teeth)
    if not have and not face.design.get('teeth'):
        for k in np.unique(h.lab):
            v=h.lab==k
            if 12<v.sum()<.3*len(v) and inside(h.P[v]).mean()>.9 and light(h,v[h.T[:,0]]):
                have=True
    metrics['teeth']=bool(have)
    if not have:
        add('no_teeth',.6,0,1,'rows',m.tolist(),'The mouth has no teeth')
    if not len(face.spots):
        return
    skin=tree((face.openP,h.T))
    drop=(h.P-face.openP)[:,2]
    main=np.bincount(h.lab).argmax()
    rest=[]
    for g in face.teeth+face.eyes+face.others:
        k=g.find('open',face.design)
        rest.append((g.P+g.delta(k),g.T))
    others=tree(*rest) if rest else None
    span,holes,total=[],[],0
    stretch=lambda q,tri:max(np.linalg.norm(q[tri[i]]-q[tri[i-1]]) for i in range(3))
    for p in face.spots:
        for a in (0,-60,-40,40,60):
            s,c=math.sin(math.radians(a)),math.cos(math.radians(a))
            way=Vector((s,-c*face.f,0))
            # through the opening itself, not through a cheek or a lip in front of it
            start=Vector(p)-way*(.5*mm)
            hit=skin.ray_cast(start,way)
            other=others.ray_cast(start,way) if others else (None,)*4
            d=hit[3] if hit[0] else 1e9
            if other[0] and other[3]<d:
                total+=1
                continue
            if hit[0] is None:
                # out again through the other corner of the mouth, or really through the head?
                q=np.array(p)+np.array(way)*40*mm
                front=skin.ray_cast(Vector(q)+Vector(face.fwd)*face.height,-Vector(face.fwd))[0]
                if front is None or (front[1]-q[1])*face.f<5*mm:
                    continue
            else:
                q=(np.array(hit[0])-m)*[1,face.f,1]
                if a and abs(q[0])<half+4*mm and q[1]>-14*mm:
                    # the inner side of the lip itself
                    total+=1
                    continue
            total+=1
            tri=h.T[hit[2]] if hit[0] else None
            if a==0 and hit[0] and d<32*mm and (np.ptp(drop[tri])>.55*drop.max() or d<8*mm and stretch(face.openP,tri)>max(2*stretch(h.P,tri),2*mm)):
                # one face held by both lips is a membrane; the back wall of a lining gives way little by little
                span.append(hit[0][:])
            elif hit[0] is None or (hit[1].dot(way)>0 and h.lab[tri[0]]==main):
                holes.append((hit[0] or start)[:])
    n=len(face.spots)
    metrics.update(membrane=round(len(span)/n,3),see_through=round(len(holes)/max(total,1),3))
    if len(span)>.12*n:
        add('mouth_membrane',.45+.4*len(span)/n,100*len(span)/n,12,'%',span[len(span)//2],'Skin spans the open mouth')
    if len(holes)>.06*total:
        add('mouth_see_through',.35+.5*len(holes)/total,100*len(holes)/total,6,'%',m.tolist(),
            'The open mouth shows the inside of the head')


# ---------- skin ----------
def holes(face,add,metrics):
    h,mm=face.head,face.mm
    loops=border_loops(h.border)
    blink=np.linalg.norm(h.delta(face.blink),axis=1) if face.blink else np.zeros(len(h.P))
    fill,test,tiny=[],[],0
    low=min((h.P[v,2].mean() for v,_ in loops if np.ptp(h.P[v],0).max()>25*mm),default=None)
    P=[h.P]
    base=len(h.P)
    for v,e in loops:
        p=h.P[v]
        size=np.ptp(p,0)
        c=p.mean(0)
        fan=np.c_[e,np.full(len(e),base+len(P)-1)]
        area=np.linalg.norm(np.cross(h.P[e[:,0]]-c,h.P[e[:,1]]-c),axis=1).sum()/2
        neck=low is not None and p[:,2].mean()<=low+1e-9 and p[:,2].mean()<face.chin+.15*face.height
        eye=face.near_eye(c[None],1.1,2)[0] or blink[v].max()>2*mm
        lip=False
        if face.lips is not None:
            m=face.mouth_at
            q=p-m
            # the slit itself and rims of lining, gums or bags within the mouth
            lip=(abs(q[:,2]).max()<9*mm and abs(q[:,0]).max()<face.mouth_half+4*mm and (q[:,1]*face.f).min()>-45*mm)
        eyez=face.eye[0][0][2] if face.eye else face.chin+.5*face.height
        nose=size.max()<13*mm and abs(c[0]-face.cx)<14*mm and c[2]<eyez-5*mm and c[1]*face.f>face.y.max()-28*mm and \
            c[2]>(face.mouth_at[2]+5*mm if face.lips is not None else face.chin+.2*face.height)
        if np.linalg.norm(p-c,axis=1).mean()<1.5*mm or area<1.8*mm*mm:
            tiny+=1
        elif not (neck or eye or lip or nose):
            test.append((c,p,area))
            continue
        P.append(c[None])
        fill.append(fan)
    skin=(np.vstack(P),np.vstack([h.T]+fill))
    block=tree(skin,*[(g.P,g.T) for g in face.hair+face.eyes+face.teeth+face.parts+face.others])
    rays=[Vector(v) for v in sphere(160)]
    seen=[]
    for c,p,area in test:
        pts=np.vstack([c[None],c+(p[::max(1,len(p)//8)]-c)*.6])
        open_=[sum(block.ray_cast(Vector(q)+v*(.05*mm),v)[0] is None for v in rays) for q in pts]
        free=sum(open_)/(len(pts)*len(rays))
        if free>.02:
            seen.append((area/mm**2,pts[int(np.argmax(open_))].tolist(),free))
    metrics.update(open_borders=len(loops),tiny_holes=tiny,holes=len(seen))
    if seen:
        a,c,_=max(seen)
        add('hole',.6+.35*min(1,a/200),a,0,'mm2',c,f'{len(seen)} open place(s) in the skin can be seen from outside')


def lids(face,add,metrics):
    if not face.eyes or not face.blink:
        return
    h=face.head
    worst=(0,None)
    trees=[face.tree,tree((h.P+h.delta(face.blink),h.T))]
    ways=[Vector(unit(np.array([x,face.f,z]))) for x,z in ((0,0),(.5,0),(-.5,0),(0,-.3))]
    for g in face.eyes:
        n=normals(g.P,g.T)
        c=g.P[g.T].mean(1)
        out=unit(c-g.P.mean(0))
        ids=np.nonzero(out@face.fwd>.25)[0]
        ids=ids[::max(1,len(ids)//500)]
        seen=[0,0]
        spot=None
        for i in ids:
            p=Vector(c[i])
            for w in ways:
                if w.dot(Vector(out[i]))<.1:
                    continue
                s=p+w*(.05*face.mm)
                for j in (0,1):
                    if trees[j].ray_cast(s,w)[0] is None:
                        seen[j]+=1
                        spot=c[i].tolist() if j else spot
        part=seen[1]/max(seen[0],1)
        if part>=worst[0]:
            worst=(part,spot)
    metrics['blink_gap']=round(worst[0],3)
    if worst[0]>.03:
        add('blink_gap',.2+.6*min(1,worst[0]*2),100*worst[0],3,'%',worst[1],'The eye shows through the closed lids')


def spikes(face,add,metrics):
    h,mm=face.head,face.mm
    a,b=h.E.T
    L=np.linalg.norm(h.P[a]-h.P[b],axis=1)
    skip=face.near_eye(h.P,1.5,5)
    if face.lips is not None:
        q=(h.P-face.mouth_at)*[1,face.f,1]
        skip|=(abs(q[:,0])<1.35*face.mouth_half)&(abs(q[:,2])<14*mm)&(q[:,1]>-60*mm)
    found=[]
    for name in h.keys:
        p=h.P+h.delta(name)
        l=np.linalg.norm(p[a]-p[b],axis=1)
        s=np.nonzero((l>4*L)&(l>3*mm)&~skip[a]&~skip[b])[0]
        if len(s):
            i=s[l[s].argmax()]
            found.append((l[i]/mm,len(s),name,((p[a[i]]+p[b[i]])/2).tolist()))
    metrics['key_spikes']=sum(f[1] for f in found)
    if found:
        d,_,name,p=max(found)
        add('key_spike',.3+.4*min(1,d/20),d,3,'mm',p,'Torn edges in '+', '.join(f'{f[2]} ({f[1]})' for f in found[:4]))


def landmarks(face,add,metrics):
    marks=face.design.get('landmarks')
    if not marks:
        return
    items=marks.items() if isinstance(marks,dict) else enumerate(marks)
    got=[]
    for name,p in items:
        if isinstance(p,dict):
            p=p.get('at') or p.get('co')
        if p is None or len(p)!=3:
            raise ValueError('Landmarks are world points [x,y,z] by name')
        got.append((face.tree.find_nearest(Vector(p))[3]/face.mm,str(name),[float(x) for x in p]))
    d,name,p=max(got)
    metrics['landmark_mm']=round(d,2)
    if d>2:
        add('landmark',.2+.5*min(1,(d-2)/8),d,2,'mm',p,f'The skin misses landmark {name}')


def face_check(design,face=None):
    face=face or Face(design)
    faults,metrics=[],{}

    def add(id,severity,value,limit,unit_,where,note):
        fix=FIX.get(id)
        faults.append(dict(id=id,severity=round(float(min(1,severity)),3),value=round(float(value),2),limit=limit,unit=unit_,
                           where=[round(float(x),5) for x in where],fix=dict(action=fix[0],design=dict(fix[1])) if fix else None,note=note))
    metrics.update(head_mm=round(face.height*1000,1),eyes=len(face.eyes),hair=[g.name for g in face.hair])
    for test in (fringe,roots,crossing,mouth,holes,lids,spikes,landmarks):
        test(face,add,metrics)
    metrics={k:v.item() if isinstance(v,np.generic) else v for k,v in metrics.items()}
    faults.sort(key=lambda f:-f['severity'])
    score=100.
    for f in faults:
        score-=30*f['severity']
    return dict(ok=not any(f['severity']>=.3 for f in faults),score=round(max(0,score),1),faults=faults,metrics=metrics)


# ---------- contact sheet ----------
def base_colour(mat):
    if mat and mat.node_tree:
        for n in mat.node_tree.nodes:
            if n.type=='BSDF_PRINCIPLED' and not n.inputs['Base Color'].is_linked:
                return np.array(n.inputs['Base Color'].default_value[:3])
    c=np.array(mat.diffuse_color[:3]) if mat else np.full(3,.8)
    return None if np.allclose(c,.8,atol=.01) else c


def srgb(c):
    c=np.clip(c,0,1)
    return np.where(c<.0031308,c*12.92,1.055*c**(1/2.4)-.055)


def texture(mat):
    """Small copy of the base colour picture of a material, or None."""
    if not mat or not mat.node_tree:
        return None
    pics=[n for n in mat.node_tree.nodes if n.type=='TEX_IMAGE' and n.image]
    start=[l.from_node for n in mat.node_tree.nodes if n.type in ('BSDF_PRINCIPLED','EMISSION','BSDF_DIFFUSE')
           for i in n.inputs if i.name in ('Base Color','Color') for l in i.links]
    seen=set()
    while start:
        n=start.pop(0)
        if n in pics:
            pics=[n]
            break
        if n not in seen:
            seen.add(n)
            start+=[l.from_node for i in n.inputs for l in i.links]
    else:
        return None
    im=pics[0].image.copy()
    try:
        if not im.has_data and not im.pixels:
            return None
        if max(im.size)>1024:
            im.scale(1024,1024)
        w,h=im.size
        a=np.empty(w*h*im.channels,'f')
        im.pixels.foreach_get(a)
        a=a.reshape(h,w,-1)
        return np.repeat(a[...,:1],3,2) if a.shape[2]<3 else a[...,:3]
    except RuntimeError:
        return None
    finally:
        bpy.data.images.remove(im)


def colours(g,plain):
    """Display colour per triangle corner: the picture, else vertex colours, else the material, else `plain`."""
    if g.shown is None:
        g.shown=find_colours(g,plain)
    return g.shown


def find_colours(g,plain):
    m=g.obj.data
    if m.uv_layers and len(m.uv_layers.active.data):
        pictures=[texture(x) for x in m.materials]
        if pictures and all(x is not None for x in pictures):
            uv=np.empty(len(m.loops)*2,'f')
            m.uv_layers.active.data.foreach_get('uv',uv)
            uv=uv.reshape(-1,2)[g.corner]%1
            out=np.empty((len(g.T),3,3))
            for i,a in enumerate(pictures):
                k=np.minimum(g.mat,len(pictures)-1)==i
                out[k]=a[(uv[k,:,1]*len(a)).astype(int).clip(0,len(a)-1),(uv[k,:,0]*a.shape[1]).astype(int).clip(0,a.shape[1]-1)]
            return out
    if m.color_attributes:
        a=m.color_attributes.get('Col') or m.color_attributes.get('Color') or m.color_attributes[m.color_attributes.render_color_index]
        if a.name.lower() in ('col','color','paint') and len(a.data):
            c=np.empty(len(a.data)*4,'f')
            a.data.foreach_get('color',c)
            c=srgb(c.reshape(-1,4)[:,:3].astype(float))
            mask=np.ptp(c,1).mean()>.55  # pure red, green, blue: a mask for a shader, no picture
            if c.mean()>.04 and not mask and (np.ptp(c,0).max()>.02 or c.mean()<.97):
                return c[g.T if a.domain=='POINT' else g.corner]
    out=np.empty((len(g.T),3,3))
    fallback=np.array(plain if plain is not None else (.5,.5,.5))
    for i in np.unique(g.mat):
        c=base_colour(m.materials[i]) if i<len(m.materials) else None
        out[g.mat==i]=srgb(c) if c is not None else fallback
    return out


def raster(X,col,N,size):
    """X: triangles x 3 x (pixel x, pixel y, depth; larger is nearer). Returns the shaded picture."""
    w,h=size
    X=X.astype('f')
    owner=np.full(h*w,-1)
    where=np.zeros((h*w,3),'f')
    z=np.full(h*w,-np.inf,'f')
    lo=np.floor(X[...,:2].min(1)).astype(int)
    hi=np.ceil(X[...,:2].max(1)).astype(int)
    a,b,c=X[:,0,:2],X[:,1,:2],X[:,2,:2]
    area=(b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0])
    ok=(hi[:,0]>=0)&(hi[:,1]>=0)&(lo[:,0]<w)&(lo[:,1]<h)&(abs(area)>1e-9)
    side=(hi-lo).max(1)+1
    done=0
    while done<max(w,h)*3 and ok.any():
        s=max(2,done+1,int(done*1.4))
        ids=np.nonzero(ok&(side>done)&(side<=s))[0]
        done=s
        gy,gx=[q.ravel().astype('f') for q in np.mgrid[:s,:s]]
        for part in np.array_split(ids,max(1,len(ids)*s*s//2000000+1)):
            if not len(part):
                continue
            px,py=[(lo[part,i,None]+o).astype('f') for i,o in ((0,gx),(1,gy))]
            def edge(p,q):
                e=(q[part]-p[part])/area[part,None]
                return e[:,:1]*(py+.5-p[part,1,None])-e[:,1:]*(px+.5-p[part,0,None])
            wa,wb=edge(b,c),edge(c,a)
            i,j=np.nonzero((wa>=0)&(wb>=0)&(wa+wb<=1)&(px>=0)&(py>=0)&(px<w)&(py<h))
            wa,wb=wa[i,j],wb[i,j]
            W=np.stack([wa,wb,1-wa-wb],1)
            t=part[i]
            d=(X[t,:,2]*W).sum(1)
            at=py[i,j].astype(int)*w+px[i,j].astype(int)
            np.maximum.at(z,at,d)
            win=d>=z[at]
            owner[at[win]],where[at[win]]=t[win],W[win]
    rgb=np.empty((h*w,3))
    rgb[:]=(.20,.21,.24)
    at=np.nonzero(owner>=0)[0]
    t,W=owner[at],where[at][...,None]
    n=unit((N[t]*W).sum(1))
    rgb[at]=(col[t]*W).sum(1)*(.60+.42*np.clip(n@[-.36,.48,.80],0,1))[:,None]
    return np.clip(rgb,0,1).reshape(h,w,3),z.reshape(h,w)


def write_png(path,rgb,step=4):
    a=(np.clip(rgb,0,1)*255/step).round().astype(int)*step
    a=np.minimum(a,255).astype(np.uint8)
    h,w=a.shape[:2]
    # "up" filter: smooth shading packs much smaller
    rows=np.diff(np.vstack([np.zeros((1,w*3),np.uint8),a.reshape(h,-1)]).astype(int),axis=0).astype(np.uint8)
    raw=np.c_[np.full(h,2,np.uint8),rows].tobytes()
    chunk=lambda k,d:struct.pack('>I',len(d))+k+d+struct.pack('>I',zlib.crc32(k+d))
    data=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(raw,8))+chunk(b'IEND',b'')
    Path(path).write_bytes(data)
    return len(data)


def contact(design):
    face=Face(design)
    faults=design.get('faults')
    report=None
    if faults is None:
        report=face_check(design,face)
        faults=report['faults']
    mm,w,h=face.mm,213,210
    draw=[(face.head,(.90,.72,.62))]+[(g,(.42,.28,.22)) for g in face.hair]+[(g,(.95,.94,.90)) for g in face.eyes]
    draw+=[(g,(.95,.93,.88)) for g in face.teeth]+[(g,(.45,.47,.55)) for g in face.parts+face.others]
    paint=[]
    for g,c in draw:
        col=colours(g,c).copy()
        if g in face.eyes and np.ptp(col.reshape(-1,3),0).max()<.02:
            # plain eyes get a drawn iris, so the look direction and the lids can be judged
            n=unit(g.P[g.T]-g.P.mean(0))@face.fwd
            col[:]=(.95,.94,.90)
            col[n>.80]=(.36,.24,.14)
            col[n>.95]=(.05,.04,.04)
        paint.append(col)
    c=np.array([face.cx,face.mid[1],face.chin+.50*face.height])
    m=np.array([face.cx,face.mid[1],face.mouth_at[2]-4*mm]) if face.lips is not None else c-[0,0,.25*face.height]
    eyes=np.array([face.cx,face.mid[1],np.mean([e[0][2] for e in face.eye])]) if face.eye else c
    views=[(None,0,c,1.62),(None,45,c,1.62),(None,90,c,1.62),('blink',0,eyes,.62),('open',0,m,.55),('open',40,m,.55)]
    tiles=[]
    k=2
    for key,angle,at,span in views:
        a=math.radians(angle)
        right=np.array([-math.cos(a)*face.f,math.sin(a),0])
        back=np.array([math.sin(a),math.cos(a)*face.f,0])
        cam=np.array([right,[0,0,1],back])
        X,N,C=[],[],[]
        scale=h*k/(span*face.height)
        for (g,_),col in zip(draw,paint):
            name=g.find(key,design) if key else None
            p=g.P+g.delta(name)
            q=(p-at)@cam.T
            n=normals(p,g.T)@cam.T
            q=np.c_[q[:,0]*scale+w*k/2,h*k/2-q[:,1]*scale,q[:,2]]
            t=q[g.T]
            keep=(t[...,0].max(1)>0)&(t[...,0].min(1)<w*k)&(t[...,1].max(1)>0)&(t[...,1].min(1)<h*k)
            nn=n[g.T][keep]
            # light both sides of cards, keep the inside of the head dark
            tk=t[keep]
            flip=np.cross(tk[:,1,:2]-tk[:,0,:2],tk[:,2,:2]-tk[:,0,:2])>0
            cc=col[keep].copy()
            if g is face.head:
                cc[flip]*=.45
            nn[flip]*=-1
            X.append(t[keep])
            N.append(nn)
            C.append(cc)
        big,_=raster(np.vstack(X),np.vstack(C),np.vstack(N),(w*k,h*k))
        img=big.reshape(h,k,w,k,3).mean((1,3))
        yy,xx=np.mgrid[:h,:w]
        for f in faults:
            mouthy=f['id'].startswith('mouth') or f['id']=='no_teeth'
            if (key=='open')!=mouthy and key=='open' or key=='blink' and f['id']!='blink_gap':
                continue
            q=(np.array(f['where'])-at)@cam.T
            if q[2]<-.25*face.height:
                continue
            r=np.hypot(xx+.5-(q[0]*scale/k+w/2),yy+.5-(h/2-q[1]*scale/k))
            line=np.clip(1.7-abs(r-8),0,1)[...,None]
            img=img*(1-line)+line*np.array([.92,.10,.10])
        img[:,-1]=img[-1]=.10
        tiles.append(img)
    sheet=np.vstack([np.hstack(tiles[:3]),np.hstack(tiles[3:])])
    out=design.get('out')
    folder=design.get('_folder')
    path=Path(out) if out else Path(folder)/'contact.png' if folder else Path(tempfile.gettempdir())/'paintdrop_contact.png'
    if path.suffix.lower()!='.png':
        path=path/'contact.png'
    path.parent.mkdir(parents=True,exist_ok=True)
    for step in (4,8,12,16,24):
        size=write_png(path,sheet,step)
        if size<118000:
            break
    result=dict(path=str(path),width=sheet.shape[1],height=sheet.shape[0],bytes=size,
                tiles=['front','three-quarter','side','blink','open','open three-quarter'],
                marked=[f['id'] for f in faults])
    if report:
        result.update(ok=report['ok'],score=report['score'])
    return result


def run(action,design):
    if action=='face_check':
        return face_check(design or {})
    if action=='contact':
        return contact(design or {})
    raise ValueError('check22 knows face_check and contact')
