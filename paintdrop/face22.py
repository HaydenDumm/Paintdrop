"""Mouth kit and landmark match for a finished head. Works in world space on the current scene.

mouth       finds the opening from the head's own open key, takes out only skin that
            nobody can see with the mouth closed, and adds a dark lining, teeth and tongue.
face_match  measures the head's landmarks, or moves its skin to approved ones.
"""
import math

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np

PARTS=('membrane','bag','teeth','tongue')
IVORY,IVORY_SIDE=(.86,.80,.70),(.83,.76,.65)
GUM,TONGUE,LINING=(.42,.13,.13),(.50,.16,.16),(.10,.018,.022)
UPPER=((.0050,1.),(.0039,.93),(.0042,1.02),(.0039,.90),(.0040,.84))
LOWER=((.0035,.96),(.0037,.96),(.0041,1.02),(.0040,.92),(.0040,.86))
RIM=.0050           # lip skin kept behind the front of the lips, on a 0.2 m head
ANGLES=(0,40,-40,60,-60)


# ---- the head in its own frame: x right, y forward, z up, midline at x=0 -------------------------

def mesh_named(name,what='head'):
    o=bpy.data.objects.get(name) if isinstance(name,str) else None
    if o is None or o.type!='MESH':
        raise ValueError('Name the %s mesh'%what)
    return o


def names(value):
    return [] if not value else [value] if isinstance(value,str) else list(value)


def coordinates(o,block=None):
    data=block.data if block else o.data.vertices
    a=np.empty(len(data)*3)
    data.foreach_get('co',a)
    m=np.array(o.matrix_world)
    return a.reshape(-1,3)@m[:3,:3].T+m[:3,3]


def shift(o,delta):
    """Add one world space delta to the mesh and to every shape key."""
    d=delta@np.linalg.inv(np.array(o.matrix_world)[:3,:3]).T
    keys=o.data.shape_keys
    for data in [o.data.vertices]+([k.data for k in keys.key_blocks] if keys else []):
        a=np.empty(len(data)*3)
        data.foreach_get('co',a)
        data.foreach_set('co',(a+d.ravel()).astype('f'))
    o.data.update()


class Head:
    def __init__(self,design):
        self.o=o=mesh_named(design.get('head'))
        forward=design.get('forward') or bpy.context.scene.get('pd21_forward') or '-Y'
        if forward not in ('+Y','-Y'):
            raise ValueError('forward is +Y or -Y')
        self.turn=1. if forward=='+Y' else -1.
        self.keys=design.get('keys') or {}
        w=coordinates(o,o.data.shape_keys.key_blocks[0] if o.data.shape_keys else None)
        self.world=w
        self.mid=float((w[:,0].min()+w[:,0].max())/2)
        self.a=self.local(w)
        self.faces=[tuple(p.vertices) for p in o.data.polygons]
        if not self.faces:
            raise ValueError('The head has no faces')
        centre=self.a[np.abs(self.a[:,0])<.12*np.ptp(self.a[:,0])]
        # The chin is the front lower corner of the profile. A neck runs lower but further back.
        self.chin=centre[(centre@np.array([0,.8,-.6])).argmax()]
        self.height=float(self.a[:,2].max()-self.chin[2])
        if self.height<=0:
            raise ValueError('Head up must be world +Z')
        self.s=self.height/.2

    def local(self,w):
        return (w-[self.mid,0,0])*[self.turn,self.turn,1]

    def to_world(self,p):
        return np.asarray(p,float)*[self.turn,self.turn,1]+[self.mid,0,0]

    def key(self,want,required=False):
        keys=self.o.data.shape_keys
        name=str(self.keys.get(want,want)).lower()
        for k in (keys.key_blocks if keys else []):
            if k.name.lower()==name:
                return k
        if required:
            raise ValueError('The head needs an %s expression'%want)

    def posed(self,key):
        base=self.o.data.shape_keys.key_blocks[0]
        return self.a+self.local(coordinates(self.o,key))-self.local(coordinates(self.o,base))


def boundary_loops(edges):
    near={}
    for a,b in edges:
        near.setdefault(a,[]).append(b)
        near.setdefault(b,[]).append(a)
    left={tuple(sorted(e)) for e in edges}
    loops=[]
    while left:
        a,b=next(iter(left))
        left.discard((a,b))
        loop=[a,b]
        while loop[-1]!=a:
            nxt=[c for c in near[loop[-1]] if tuple(sorted((loop[-1],c))) in left]
            if not nxt:
                break
            left.discard(tuple(sorted((loop[-1],nxt[0]))))
            loop.append(nxt[0])
        closed=loop[-1]==a and len(loop)>3
        loops.append((loop[:-1] if closed else loop,closed))
    return sorted(loops,key=lambda l:-len(l[0]))


def edge_use(faces):
    use={}
    for i,f in enumerate(faces):
        for a,b in zip(f,f[1:]+f[:1]):
            use.setdefault((a,b) if a<b else (b,a),[]).append(i)
    return use


def capped(points,faces,use):
    """The skin with lids on its open ends, so that nothing counts as seen through the neck."""
    v,f=points.tolist(),list(faces)
    for loop,closed in boundary_loops([e for e,n in use.items() if len(n)==1]):
        if closed:
            v.append(points[loop].mean(0).tolist())
            f+=[(a,b,len(v)-1) for a,b in zip(loop,loop[1:]+loop[:1])]
    return BVHTree.FromPolygons(v,f)


def sphere(n):
    i=np.arange(n)+.5
    z=1-2*i/n
    r=np.sqrt(1-z*z)
    t=math.pi*(1+5**.5)*i
    return np.c_[r*np.cos(t),r*np.sin(t),z]


def outer_faces(tree,centre,size,count,rays=49,directions=62):
    """Faces met first by parallel rays from all round, from below as much as from the front."""
    seen=set()
    for d in sphere(directions):
        u=np.cross(d,[0,0,1.] if abs(d[2])<.9 else [1.,0,0])
        u/=np.linalg.norm(u)
        w=np.cross(d,u)
        start=centre+d*10*size
        v=Vector(-d)
        for i in np.linspace(-size,size,rays):
            for p in (start+u*i+w*j for j in np.linspace(-size,size,rays)):
                hit=tree.ray_cast(p,v)[2]
                if hit is not None and hit<count:
                    seen.add(hit)
    return seen


def escapes(tree,points,face,s,directions):
    """True when any sample of a face has a free line to the outside, on either side of it."""
    c=points[list(face)]
    m=c.mean(0)
    n=np.cross(c[1]-c[0],c[2]-c[0])
    n/=np.linalg.norm(n)+1e-20
    order=directions[np.argsort(-np.abs(directions@n))]
    samples=[m]+[m+(p-m)*.85 for p in c]
    for d in order:
        side=n*(1 if n@d>=0 else -1)*2e-5*s
        v=Vector(d)
        for p in samples:
            if tree.ray_cast(Vector(p+side),v)[0] is None:
                return True
    return False


# ---- the mouth ---------------------------------------------------------------------------------

class Mouth:
    """Where the opening is, read from the movement of the open key alone."""
    def __init__(self,head):
        self.h=h=head
        s=h.s
        self.key=h.key('open',True)
        self.b=h.posed(self.key)
        self.d=self.b-h.a
        if np.abs(self.d[:,2]).max()<.002*s:
            raise ValueError('The open expression does not open the mouth')
        self.use=edge_use(h.faces)
        self.ta=BVHTree.FromPolygons(h.a.tolist(),h.faces)
        self.tb=BVHTree.FromPolygons(self.b.tolist(),h.faces)
        self.far=float(h.a[:,1].max()+.1*s)
        self.line()
        self.region()
        self.opening()

    def ray(self,tree,x,z):
        return tree.ray_cast(Vector((x,self.far,z)),Vector((0,-1,0)))

    def front(self,tree,x,z):
        """Depth of the skin's front, the median of a few rays so a crease does not decide."""
        q=.0025*self.h.s
        ys=[r[0].y for r in (self.ray(tree,x+i*q,z) for i in (-2,-1,0,1,2)) if r[0]]
        return float(np.median(ys)) if ys else None

    def line(self):
        h,s=self.h,self.h.s
        xs=np.arange(-45,46)*.001*s
        zs=np.arange(h.chin[2],h.chin[2]+.09*s,.0005*s)
        jump,height=np.zeros(len(xs)),np.zeros(len(xs))
        for i,x in enumerate(xs):
            move=np.full(len(zs),np.nan)
            for j,z in enumerate(zs):
                p,_,f,_=self.ray(self.ta,x,z)
                if p:
                    ids=list(h.faces[f])
                    near=((h.a[ids]-p)**2).sum(1)
                    w=1/(near+1e-9)
                    move[j]=(self.d[ids,2]*w).sum()/w.sum()
            step=move[4:]-move[:-4]
            if np.isfinite(step).any():
                k=int(np.nanargmax(step))
                jump[i],height[i]=step[k],zs[k+2]
        middle=len(xs)//2
        top=jump[middle-6:middle+7].max()
        if top<.0015*s:
            raise ValueError('No mouth opening found in the open expression')
        good=jump>.12*top
        a=b=middle-6+int(jump[middle-6:middle+7].argmax())
        while a>0 and good[a-1] and abs(height[a-1]-height[a])<.005*s:
            a-=1
        while b<len(xs)-1 and good[b+1] and abs(height[b+1]-height[b])<.005*s:
            b+=1
        self.xs,self.zs=xs[a:b+1],height[a:b+1]
        self.half=float((xs[b]-xs[a])/2)
        self.z=float(np.median(self.zs[len(self.zs)//3:len(self.zs)*2//3+1]))
        self.drop=self.d[np.linalg.norm(self.d,axis=1).argmax()]*.925

    def region(self):
        """Hidden faces behind the lips. Everything that can be seen stays, whatever its shape."""
        h,s=self.h,self.h.s
        cap=capped(h.a,h.faces,self.use)
        centre=np.array([0,self.front(self.ta,0,self.z) or h.chin[1],self.z])
        c=np.array([h.a[list(f)].mean(0) for f in h.faces])
        box=(np.abs(c[:,0])<self.half+.014*s)&(np.abs(c[:,2]-self.z)<.035*s)&(c[:,1]>centre[1]-.075*s)
        depth=np.full(len(h.a),-1.)
        for i in {i for f in np.flatnonzero(box) for i in h.faces[f]}:
            y=self.front(self.ta,h.a[i,0],h.a[i,2])
            depth[i]=-1 if y is None else y-h.a[i,1]
        self.depth=depth
        self.seen=outer_faces(cap,centre,.05*s,len(h.faces))
        unseen=[int(f) for f in np.flatnonzero(box) if f not in self.seen]
        directions=sphere(72)
        open_to=[f for f in unseen if escapes(cap,h.a,h.faces[f],s,directions)]
        self.seen.update(open_to)
        deep={f for f in unseen if depth[list(h.faces[f])].max()>RIM*s}
        self.behind=set(unseen)-set(open_to)
        self.hidden=deep-set(open_to)
        self.cap,self.centre=cap,centre

    def opening(self):
        """Upper and lower lip edge per column with the mouth open, and the faces seen through it."""
        h,s=self.h,self.h.s
        rows,through=[],set()
        low=self.z+min(0,self.d[:,2].min())-.012*s
        zs=np.arange(low,self.z+.02*s,.0004*s)
        for x in np.linspace(-1,1,41)*(self.half+.002*s):
            run,best=[],[]
            # Without a sock the rays go on to the back of the head: that is an opening too.
            wall=(self.front(self.ta,x,self.z) or self.centre[1])-.03*s
            for z in zs:
                p,_,f,_=self.ray(self.tb,x,z)
                if p is None or f in self.hidden or p.y<wall:
                    run.append(z)
                    if f in self.hidden:
                        through.add(f)
                elif run:
                    best,run=max(best,run,key=len),[]
            best=max(best,run,key=len)
            if len(best)>1:
                rows.append((x,best[0],best[-1]))
        if not rows:
            raise ValueError('The lips stay closed in the open expression, or skin that is visible with the mouth closed spans them')
        self.edges=np.array(rows)
        middle=self.edges[np.abs(self.edges[:,0]).argsort()[:7]]
        self.low,self.top=float(np.median(middle[:,1])),float(np.median(middle[:,2]))
        self.gap=self.top-self.low
        # Flood from what is seen through the lips, so other hidden places (nostrils) stay.
        links={}
        for f in self.hidden:
            for v in h.faces[f]:
                links.setdefault(v,[]).append(f)
        pocket,todo=set(),list(through)
        while todo:
            f=todo.pop()
            if f not in pocket:
                pocket.add(f)
                todo+=[g for v in h.faces[f] for g in links[v] if g not in pocket]
        # A mouth sock that is a shell of its own goes as a whole, or shreds of it stay at the lips.
        links={}
        for i,f in enumerate(h.faces):
            for v in f:
                links.setdefault(v,[]).append(i)
        done=set()
        for start in list(pocket):
            if start in done:
                continue
            shell,todo={start},[start]
            while todo:
                for v in h.faces[todo.pop()]:
                    for g in links[v]:
                        if g not in shell:
                            shell.add(g)
                            todo.append(g)
            done|=shell
            if shell<=self.behind:
                pocket|=shell
        self.pocket=pocket


def cut(head,faces):
    """Remove faces and the edges only they used. Vertices stay, so indices stay valid."""
    m=head.o.data
    bm=bmesh.new()
    bm.from_mesh(m)
    bm.faces.ensure_lookup_table()
    gone=[bm.faces[i] for i in faces]
    edges={e for f in gone for e in f.edges}
    bmesh.ops.delete(bm,geom=gone,context='FACES_ONLY')
    for e in edges:
        if e.is_valid and not e.link_faces:
            bm.edges.remove(e)
    bm.to_mesh(m)
    bm.free()
    m.update()


# ---- lining, teeth, tongue ---------------------------------------------------------------------

class Build:
    def __init__(self):
        self.a,self.b,self.f,self.c,self.part=[],[],[],[],[]

    def add(self,closed,opened,colour,part):
        n=len(self.a)
        closed=np.asarray(closed).reshape(-1,3)
        self.a+=closed.tolist()
        self.b+=np.asarray(opened).reshape(-1,3).tolist()
        self.c+=[colour]*len(closed)
        self.part+=[part]*len(closed)
        return n

    def tube(self,closed,opened,colour,part,end=False,start=False):
        rows,cols=closed.shape[:2]
        n=self.add(closed,opened,colour,part)
        for i in range(rows-1):
            for j in range(cols):
                k=(j+1)%cols
                self.f.append((n+i*cols+j,n+i*cols+k,n+(i+1)*cols+k,n+(i+1)*cols+j))
        if end:
            self.f.append(tuple(range(n+(rows-1)*cols,n+rows*cols)))
        if start:
            self.f.append(tuple(range(n+cols-1,n-1,-1)))


def arch_fit(mouth):
    """Tooth arch y=y0-k*x^2 a lip's thickness behind this mouth's own front."""
    s=mouth.h.s
    xy=[(x,y) for x,y in ((x,mouth.front(mouth.ta,x,mouth.z)) for x in np.linspace(-.85,.85,15)*mouth.half) if y is not None]
    x,y=np.array(xy).T
    k,y0=np.polyfit(x*x,y,1)
    k=float(np.clip(-k,34/s,60/s))
    # Every point of the arch stays behind the lips, not only the average.
    return float(min(np.median(y+k*x*x),(y+k*x*x).min()+.0015*s)-.0082*s),k


def tooth_rows(mouth,build,shape):
    s,drop=mouth.h.s,mouth.drop
    y0,k=shape['arch']
    size=s*shape['width']
    def arch(x,y):
        return np.array([x,y-k*x*x-18000*(abs(x)/s)**4*s])
    def tooth(side,a,w,h,y,gum,tip,colour,move,part):
        p0,p1=arch(side*a,y),arch(side*(a+w-.00012*s),y)
        t=(p1-p0)/np.linalg.norm(p1-p0)
        n=np.array([-t[1],t[0]])
        n*=np.sign(n[1])
        middle,half=(p0+p1)/2,np.linalg.norm(p1-p0)/2
        rings=[]
        for f,ws,ds in ((0,.80,.80),(.25,.93,1.),(.60,1.,.96),(.88,.97,.78),(.975,.86,.52),(1.,.62,.26)):
            ring=[]
            for u in np.arange(12)*math.pi/6:
                cx,cy=math.cos(u),math.sin(u)
                cx,cy=np.sign(cx)*abs(cx)**.55,np.sign(cy)*abs(cy)**.75
                xy=middle+t*cx*half*ws+n*(cy*.0019*ds-.0004*f)*s
                ring.append((*xy,gum+(tip-gum)*h*f))
            rings.append(ring)
        p=np.array(rings)
        build.tube(p,p+move,colour,part,end=True)
    for row,y,gum,tip,move,part in ((UPPER,y0,shape['gum_up'],shape['tip_up'],np.zeros(3),'upper'),
                                    (LOWER,y0-.0011*s,shape['gum_low'],shape['tip_low'],drop,'lower')):
        sign=1 if tip>gum else -1
        for side in (1,-1):
            a=.00006*s
            for i,(w,h) in enumerate(row):
                tooth(side,a,w*size,h,y,gum,tip,IVORY if i<2 else IVORY_SIDE,move,part)
                a+=w*size
        rings=[]
        for x in np.linspace(-.0205,.0205,25)*size:
            c=arch(x,y-.0006*s)
            rings.append([(c[0]*(1+.05*math.cos(u)),c[1]+.0026*s*math.cos(u),
                           gum+sign*s*(.0008-.0022*math.sin(u) if math.sin(u)>0 else -.0030)) for u in np.arange(8)*math.pi/4])
        p=np.array(rings)
        build.tube(p,p+move,GUM,'gum',end=True,start=True)


def tongue(mouth,build,shape):
    s=mouth.h.s
    y0=shape['arch'][0]
    rings=[]
    for f in np.linspace(0,1,9):
        w=.0125*s*shape['width']*math.sqrt(max(.02,1-(1-f)**2.6))
        ring=[]
        rise=.0040*math.sin(math.pi*min(1,f*1.15))
        for u in np.arange(14)*math.pi/7:
            up=math.sin(u)
            crease=.0009*math.exp(-(math.cos(u)/.18)**2) if up>0 else 0
            ring.append((w*math.cos(u),y0-(.0076+.030*f)*s,shape['tip_low']-.0017*s+(rise+.0032*up*(.5+.5*min(1,f*3))-crease)*s))
        rings.append(ring)
    p=np.array(rings)
    build.tube(p,p+mouth.drop,TONGUE,'tongue',end=True,start=True)


def rim_edges(mouth,removed):
    """Every open edge behind the lips. The lining grows from these very vertices, so no gap can open."""
    h,s=mouth.h,mouth.h.s
    a,b=h.a,mouth.b
    inside=(np.abs(a[:,0])<mouth.half+.009*s)&(b[:,2]>mouth.low-.007*s)&(b[:,2]<mouth.top+.0075*s)&(a[:,1]>mouth.centre[1]-.035*s)&(np.abs(a[:,2]-mouth.z)<.012*s)
    edges=[]
    for e,faces in mouth.use.items():
        left=sum(f not in removed for f in faces)
        if left==1 and (len(faces)>1 or inside[e[0]] and inside[e[1]]):
            edges.append(e)
    if not edges or np.ptp(b[list({v for e in edges for v in e})][:,0])<1.3*mouth.half:
        return []
    return edges


def ray_rim(mouth):
    """Without an open edge: a rim just behind the lips, found column by column."""
    s=mouth.h.s
    e=mouth.edges
    rows=[(x,z+.0012*s,1) for x,_,z in e]+[(x,z-.0012*s,0) for x,z,_ in e[::-1]]
    opened,closed=[],[]
    for x,z,up in rows:
        p=mouth.ray(mouth.tb,x,z)[0]
        y=(p.y if p else mouth.centre[1])-.0030*s
        opened.append((x,y,z))
        line=float(np.interp(x,mouth.xs,mouth.zs))
        front=mouth.front(mouth.ta,x,line)
        closed.append((x,(front or mouth.centre[1])-.0030*s,line+(.0006 if up else -.0006)*s))
    return np.array(closed),np.array(opened)


def lining(mouth,build,shape,removed):
    s=mouth.h.s
    edges=rim_edges(mouth,removed)
    if edges:
        used=sorted({v for e in edges for v in e})
        number={v:i for i,v in enumerate(used)}
        ca,cb=mouth.h.a[used],mouth.b[used]
        links=[(number[a],number[b]) for a,b in edges]
    else:
        ca,cb=ray_rim(mouth)
        links=[(i,(i+1)%len(ca)) for i in range(len(ca))]
    middle=(cb.min(0)+cb.max(0))/2
    size=np.ptp(cb,axis=0)/2+1e-9
    u=np.arctan2((cb[:,2]-middle[2])/size[2],(cb[:,0]-middle[0])/size[0])
    cu,su=np.cos(u),np.sin(u)
    wide=max(size[0]+.002*s,.0215*s*shape['width'])
    # The first steps go round gums and teeth, then the lining narrows to the throat.
    steps=((.35,.05,1.),(.8,.12,1.),(1.,.25,1.),(1.,.45,.96),(1.,.7,.80),(1.,.9,.50))
    rings=[]
    for rim,low,tree in ((ca,shape['gum_low'],mouth.ta),(cb,shape['gum_low']+mouth.drop[2],mouth.tb)):
        top,bottom=shape['gum_up']+.0035*s,low-.0035*s
        zc,zh=(top+bottom)/2,(top-bottom)/2
        back=rim[:,1].max()-.044*s
        out=[rim]
        for w,f,narrow in steps:
            goal=np.c_[wide*narrow*np.sign(cu)*np.abs(cu)**.7,np.zeros(len(u)),zc+zh*narrow*np.sign(su)*np.abs(su)**.7]
            p=rim*(1-w)+goal*w
            p[:,1]=rim[:,1]*(1-f)+back*f
            for i,(x,y,z) in enumerate(p):
                hits=[mouth.ray(tree,x+q*s,z) for q in (-.0025,0,.0025)]
                # Only outer skin holds the lining back, not what is seen through the open lips.
                ys=[r[0].y for r in hits if r[0] and r[2] in mouth.seen and r[0].y>back+.012*s]
                if ys:
                    p[i,1]=min(y,min(ys)-.003*s)
            out.append(p)
        rings.append((np.array(out),(0,back,zc)))
    count=len(ca)
    n=build.add(rings[0][0],rings[1][0],LINING,'bag')
    end=build.add(rings[0][1],rings[1][1],LINING,'bag')
    for r in range(len(steps)):
        build.f+=[(n+r*count+a,n+r*count+b,n+(r+1)*count+b,n+(r+1)*count+a) for a,b in links]
    last=n+len(steps)*count
    build.f+=[(last+a,last+b,end) for a,b in links]
    return 'open edge' if edges else 'rays'


def shape_of(mouth):
    s=mouth.h.s
    drop=mouth.drop[2]
    show_up,show_low=min(.0040*s,.26*mouth.gap),min(.0033*s,.20*mouth.gap)
    tip_up=mouth.top-show_up
    tip_low=mouth.low+show_low-drop
    # Crowns meet when closed; they never cross by more than a natural overbite.
    tip_low=min(tip_low,tip_up+.0050*s)
    return dict(arch=arch_fit(mouth),width=float(np.clip(mouth.half/(.0235*s),.82,1.2)),
                tip_up=tip_up,gum_up=tip_up+.0089*s,tip_low=tip_low,gum_low=tip_low-.0075*s)


def material(name):
    m=bpy.data.materials.get(name)
    if m:
        return m
    m=bpy.data.materials.new(name)
    m.use_nodes=True
    tree=m.node_tree
    shader=next(n for n in tree.nodes if n.type=='BSDF_PRINCIPLED')
    colour=tree.nodes.new('ShaderNodeVertexColor')
    colour.layer_name='Col'
    tree.links.new(colour.outputs[0],shader.inputs['Base Color'])
    shader.inputs['Roughness'].default_value=.42
    return m


def object_from(mouth,build,name,parts,old,driver=True):
    head=mouth.h
    H=head.o
    inverse=np.linalg.inv(np.array(H.matrix_world))
    def local(p):
        return head.to_world(p)@inverse[:3,:3].T+inverse[:3,3]
    me=bpy.data.meshes.new(name)
    me.from_pydata(local(build.a).tolist(),[],build.f)
    bm=bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm,faces=bm.faces)
    bag=[f for f in bm.faces if all(build.part[v.index]=='bag' for v in f.verts)]
    if bag:     # the lining is seen from inside
        middle=np.mean([f.calc_center_median() for f in bag],axis=0)
        if sum(f.normal.dot(f.calc_center_median()-Vector(middle))*f.calc_area() for f in bag)>0:
            bmesh.ops.reverse_faces(bm,faces=bag)
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    colour=me.color_attributes.new('Col','FLOAT_COLOR','POINT')
    colour.data.foreach_set('color',np.c_[np.array(build.c),np.ones(len(build.c))].astype('f').ravel())
    me.uv_layers.new(name='UVMap')
    me.materials.append(material(name))
    if old:
        old.shape_key_clear()
        old.data,o=me,old
        o.vertex_groups.clear()
    else:
        o=bpy.data.objects.new(name,me)
        for c in H.users_collection:
            c.objects.link(o)
        o.parent,o.parent_type,o.parent_bone=H.parent,H.parent_type,H.parent_bone
        o.matrix_parent_inverse=H.matrix_parent_inverse.copy()
        o.matrix_basis=H.matrix_basis.copy()
        for m in H.modifiers:
            if m.type=='ARMATURE':
                n=o.modifiers.new(m.name,'ARMATURE')
                n.object=m.object
                n.use_vertex_groups,n.use_deform_preserve_volume=m.use_vertex_groups,m.use_deform_preserve_volume
    o.shape_key_add(name='Basis')
    k=o.shape_key_add(name=mouth.key.name)
    k.data.foreach_set('co',local(build.b).astype('f').ravel())
    k.value=mouth.key.value
    if driver:
        curve=k.driver_add('value')
        curve.driver.type='AVERAGE'
        v=curve.driver.variables.new()
        v.targets[0].id_type='KEY'
        v.targets[0].id=H.data.shape_keys
        v.targets[0].data_path='key_blocks["%s"].value'%bpy.utils.escape_identifier(mouth.key.name)
    # The whole piece is rigid, so it takes the mean weights of the lips.
    near=np.argsort(((head.a-mouth.centre)**2).sum(1))[:40]
    total={}
    for i in near:
        for g in H.data.vertices[int(i)].groups:
            total[g.group]=total.get(g.group,0)+g.weight/len(near)
    for g,w in total.items():
        if w>.01:
            o.vertex_groups.new(name=H.vertex_groups[g].name).add(list(range(len(build.a))),w,'REPLACE')
    o['pd22_mouth']=','.join(parts)
    return o


def see_through(mouth,faces,removed,extra):
    """Rays through the open lips that meet the inside of the head, or nothing."""
    h=mouth.h
    stay=[i for i in range(len(faces)) if i not in removed]
    verts=mouth.b.tolist()
    polys=[faces[i] for i in stay]
    n=len(verts)
    for v,f in extra:
        verts+=np.asarray(v).tolist()
        polys+=[tuple(n+i for i in q) for q in f]
        n=len(verts)
    tree=BVHTree.FromPolygons(verts,polys)
    good=bad=0
    out={}
    for angle in ANGLES:
        a=math.radians(angle)
        d=Vector((math.sin(a),-math.cos(a),0))
        miss=0
        for x,low,top in mouth.edges[1:-1]:
            y=mouth.front(mouth.ta,x,mouth.z)
            if y is None:
                continue
            for z in np.linspace(low,top,14)[1:-1]:
                start=Vector((x,y,z))-d*.08*h.s
                _,normal,f,way=tree.ray_cast(start,d)
                if f is None:
                    # A ray that also misses the untouched head only passes in front of the lips.
                    miss+=mouth.tb.ray_cast(start,d)[0] is not None
                elif f<len(stay) and way>.10*h.s and normal.dot(d)>0:
                    miss+=1     # skin of the cheek or the back of the head, seen from inside
                elif f<len(stay) and stay[f] in mouth.pocket:
                    miss+=1
                elif f<len(stay) and stay[f] not in mouth.seen and mouth.depth[list(faces[stay[f]])].max()>1.6*RIM*h.s:
                    miss+=1
                else:
                    good+=1
        bad+=miss
        out[str(angle)]=miss
    return bad,good+bad,out


def shown_closed(mouth,removed,extra):
    """How many of the new faces can be met from outside with the mouth closed."""
    h=mouth.h
    polys=[f for i,f in enumerate(h.faces) if i not in removed]
    gone=[e for e,n in edge_use(h.faces).items() if len(n)==1]
    verts=h.a.tolist()
    n0=len(polys)
    for v,f in extra:
        n=len(verts)
        verts+=np.asarray(v).tolist()
        polys+=[tuple(n+i for i in q) for q in f]
    n1=len(polys)
    for loop,closed in boundary_loops(gone):       # the neck keeps its lid here too
        if closed:
            verts.append(h.a[loop].mean(0).tolist())
            polys+=[(a,b,len(verts)-1) for a,b in zip(loop,loop[1:]+loop[:1])]
    tree=BVHTree.FromPolygons(verts,polys)
    return len([f for f in outer_faces(tree,mouth.centre,.05*h.s,n1) if f>=n0]),tree,n0


def mouth(design):
    head=Head(design)
    parts=design.get('parts')
    # `parts` also means the meshes to avoid in other actions: here only the mouth's own words count.
    if parts is not None and (isinstance(parts,str) or not set(parts)<=set(PARTS)):
        raise ValueError('parts is a list of '+', '.join(PARTS))
    suffix=head.o.name.split(' | ',1)[1] if ' | ' in head.o.name else head.o.name
    name='Teeth | '+suffix
    theirs=[mesh_named(n,'teeth') for n in names(design.get('teeth'))]
    old=bpy.data.objects.get(name)
    if old and old.type=='MESH' and old not in theirs:
        theirs.append(old)
    ours=next((o for o in theirs if 'pd22_mouth' in o),None)
    theirs=[o for o in theirs if o is not ours]
    m=Mouth(head)
    others=[]
    for o in theirs:
        a=head.local(coordinates(o,o.data.shape_keys.key_blocks[0] if o.data.shape_keys else None))
        key=next((k for k in (o.data.shape_keys.key_blocks if o.data.shape_keys else []) if k.name.lower()==m.key.name.lower()),None)
        others.append((a,head.local(coordinates(o,key)) if key else a,[tuple(p.vertices) for p in o.data.polygons]))
    before=see_through(m,head.faces,set(),[(b,f) for _,b,f in others])
    note=[]
    if parts is None:
        if theirs:
            parts=['membrane']+(['bag'] if see_through(m,head.faces,m.pocket,[(b,f) for _,b,f in others])[0] else [])
            note.append('Kept the existing teeth')
        else:
            parts=list(PARTS)
    parts=[p for p in PARTS if p in parts]
    removed=set(m.pocket) if 'membrane' in parts else set()
    solid=[p for p in parts if p!='membrane']
    if ours and solid:
        had=str(ours['pd22_mouth']).split(',')
        solid=[p for p in PARTS if p in solid or p in had]
    report={'head':head.o.name,'created':[],'changed':[],'removed_faces':len(removed),
            'mouth':{'width_mm':round(2000*m.half,1),'open_mm':round(1000*m.gap,1),
                     'centre':[round(float(q),4) for q in head.to_world(m.centre)]}}
    extra=[(a,b,f) for a,b,f in others]
    if solid:
        build=Build()
        shape=shape_of(m)
        if 'bag' in solid:
            report['rim']=lining(m,build,shape,removed)
        if 'teeth' in solid:
            tooth_rows(m,build,shape)
        if 'tongue' in solid:
            tongue(m,build,shape)
        extra.append((np.array(build.a),np.array(build.b),build.f))
    elif ours:
        o=ours
        base,key=o.data.shape_keys.key_blocks[:2]
        extra.append((head.local(coordinates(o,base)),head.local(coordinates(o,key)),[tuple(p.vertices) for p in o.data.polygons]))
    shown,tree,_=shown_closed(m,removed,[(a,f) for a,_,f in extra])
    after=see_through(m,head.faces,removed,[(b,f) for _,b,f in extra])
    # Nothing that could be seen before may be gone: the cut is refused, not repaired.
    lost=len(removed&m.seen)
    if lost:
        raise ValueError('The cut would remove visible skin; nothing was changed')
    if removed:
        cut(head,sorted(removed))
        report['changed'].append(head.o.name)
    if solid:
        o=object_from(m,build,name,solid,ours,design.get('driver',True))
        report['changed' if ours else 'created'].append(o.name)
        report['triangles']=sum(len(p.vertices)-2 for p in o.data.polygons)
        report['parts']=solid
    report['checks']={'outer_faces':len(m.seen),'outer_faces_lost':lost,'shown_when_closed':shown,
                      'see_through_before':before[0],'see_through':after[0],'rays':after[1],'by_angle':after[2]}
    if removed and 'bag' not in solid and after[0]:
        note.append('The mouth now needs a lining: run mouth with parts bag')
    if shown:
        note.append('Some mouth faces can be seen with the mouth closed')
    report['ok']=not lost and not shown and not after[0]
    report['notes']=note
    return report


# ---- landmarks ---------------------------------------------------------------------------------

LANDMARKS=('eye_in_l','eye_in_r','eye_out_l','eye_out_r','nose_tip','mouth_l','mouth_r','lip_centre','chin','jaw_l','jaw_r')


def measured(head,eyes=()):
    """The head's own landmarks in its local frame. `_l` and `_r` are the character's own sides.

    Missing ones are left out: eye corners need a blink key or eye objects, mouth needs an open key.
    """
    a,s=head.a,head.s
    out={'chin':head.chin}
    middle=np.abs(a[:,0])<.012*s
    band=a[middle&(a[:,2]>head.chin[2]+.035*s)&(a[:,2]<head.chin[2]+.11*s)]
    if len(band):
        out['nose_tip']=band[band[:,1].argmax()]
    try:
        m=Mouth.__new__(Mouth)
        m.h,m.key=head,head.key('open',True)
        m.b=head.posed(m.key)
        m.d=m.b-a
        m.ta=BVHTree.FromPolygons(a.tolist(),head.faces)
        m.far=float(a[:,1].max()+.1*s)
        m.line()
        rows=((m.xs[0],m.zs[0],'mouth_l'),(m.xs[-1],m.zs[-1],'mouth_r'),(0.,m.z,'lip_centre'))
        for x,z,n in rows:
            y=m.front(m.ta,x,z)
            if y is not None:
                out[n]=np.array([x,y,z])
    except ValueError:
        pass
    blink=head.key('blink')
    front=a[:,1]>head.chin[1]-.07*s
    if blink:
        move=np.linalg.norm(head.posed(blink)-a,axis=1)
        lids=front&(move>.10*move.max())&(move>1e-5)
        for side,sign in (('l',-1),('r',1)):
            p=a[lids&(a[:,0]*sign>.004*s)]
            if len(p)>8:
                x=np.abs(p[:,0])
                out['eye_in_'+side]=p[x.argsort()[:3]].mean(0)
                out['eye_out_'+side]=p[x.argsort()[-3:]].mean(0)
    else:
        for o in eyes:
            p=head.local(coordinates(o))
            side='l' if p[:,0].mean()<0 else 'r'
            p=p[p[:,1]>np.median(p[:,1])]
            x=np.abs(p[:,0])
            out['eye_in_'+side],out['eye_out_'+side]=p[x.argmin()],p[x.argmax()]
    # Jaw corner: the widest skin a little under the mouth. A neck there is narrower than the jaw.
    level=out['lip_centre'][2] if 'lip_centre' in out else head.chin[2]+.04*s
    level=head.chin[2]+.65*(level-head.chin[2])
    low=a[(np.abs(a[:,2]-level)<.004*s)&(a[:,1]<head.chin[1]-.02*s)]
    for side,sign in (('l',-1),('r',1)):
        p=low[low[:,0]*sign>.02*s]
        if len(p):
            out['jaw_'+side]=p[(p[:,0]*sign).argmax()]
    return out


def picture_target(head,entry,scale,now):
    """World target from front and side picture points. A missing direction keeps its present place."""
    goal=head.to_world(now)
    for view in ('front','side'):
        if view not in entry:
            continue
        c=(scale or {}).get(view)
        if not c or not {'at','world','mm_per_px'}<=set(c):
            raise ValueError("Give design.scale.%s: {'at':[u,v],'world':[x,y,z],'mm_per_px':n}"%view)
        mm=float(c['mm_per_px'])
        if not mm>0:
            raise ValueError('mm_per_px must be above 0')
        du,dv=(np.array(entry[view],float)[:2]-np.array(c['at'],float)[:2])*mm/1000
        world=np.array(c['world'],float)
        goal[2]=world[2]-dv
        if view=='front':       # looking at the face: right in the picture is +X for a -Y head
            goal[0]=world[0]+du*(1 if head.turn<0 else -1)
        else:
            facing=c.get('facing','left')
            if facing not in ('left','right'):
                raise ValueError('scale.side.facing is left or right')
            goal[1]=world[1]+du*head.turn*(1 if facing=='right' else -1)
    return goal


def smooth(x):
    x=np.clip(x,0,1)
    return x*x*(3-2*x)


def freedom(head):
    """1 on the face, 0 on ears, back of the head and neck seam, with a soft change between."""
    a,s=head.a,head.s
    width=np.abs(a[:,0]).max()
    back=smooth((a[:,1]-(head.chin[1]-.105*s))/(.04*s))
    ears=1-smooth((np.abs(a[:,0])/width-.84)/(.10))
    rim=[v for e,f in edge_use(head.faces).items() if len(f)==1 for v in e]
    seam=np.array([v for v in set(rim) if a[v,2]<head.chin[2]+.02*s],int)
    neck=np.ones(len(a))
    if len(seam):
        near=np.full(len(a),np.inf)
        for v in seam:
            near=np.minimum(near,((a-a[v])**2).sum(1))
        neck=smooth((np.sqrt(near)-.002*s)/(.016*s))
    return back*ears*neck


def kernel(p,q,radius):
    r=np.linalg.norm(p[:,None]-q[None],axis=2)/radius
    return np.maximum(0,1-r)**4*(1+4*r)


def face_match(design):
    head=Head(design)
    eyes=[mesh_named(n,'eye') for n in names(design.get('eyes'))]
    now=measured(head,eyes)
    for n,p in (design.get('current') or {}).items():
        now[n]=head.local(np.array(p,float))
    asked=design.get('landmarks')
    shown={n:[round(float(q),5) for q in head.to_world(p)] for n,p in sorted(now.items())}
    if not asked:
        return {'ok':True,'head':head.o.name,'created':[],'changed':[],'landmarks':shown,
                'missing':[n for n in LANDMARKS if n not in now]}
    goal={}
    for n,p in asked.items():
        if n not in now:
            raise ValueError('Landmark %s is not found on this head; give its present place in design.current'%n)
        if isinstance(p,dict):
            p=picture_target(head,p,design.get('scale'),now[n])
        p=np.array(p,float)
        if p.shape!=(3,) or not np.isfinite(p).all():
            raise ValueError('Landmark %s needs [x,y,z]'%n)
        goal[n]=head.local(p)
    order=list(goal)
    here=np.array([now[n] for n in order])
    delta=np.array([goal[n] for n in order])-here
    before=np.linalg.norm(delta,axis=1)
    if design.get('symmetric',True):
        want={n:d.copy() for n,d in zip(order,delta)}
        for i,n in enumerate(list(order)):
            other=n[:-2]+{'_l':'_r','_r':'_l'}.get(n[-2:],'')
            if n[-2:] in ('_l','_r'):
                if other in want:
                    delta[i]=(want[n]+want[other]*[-1,1,1])/2
                elif other in now:      # one side given: the other follows in the mirror
                    order.append(other)
                    here=np.vstack([here,now[other]])
                    delta=np.vstack([delta,want[n]*[-1,1,1]])
            else:
                delta[i,0]=0
    limit=float(design.get('max_mm',8))/1000*head.height/.24
    length=np.linalg.norm(delta,axis=1)
    delta*=np.minimum(1,limit/np.maximum(length,1e-12))[:,None]
    free=freedom(head)
    at=np.array([((head.a-p)**2).sum(1).argmin() for p in here])
    held=free[at]
    radius=float(design.get('radius_mm',60))/1000*head.height/.24
    k=kernel(here,here,radius)
    weights=np.linalg.solve(k+np.eye(len(here))*1e-6,delta/np.maximum(held,.25)[:,None])
    def field(p):
        d=kernel(p,here,radius)@weights
        size=np.linalg.norm(d,axis=1)
        return d*np.minimum(1,limit/np.maximum(size,1e-12))[:,None]
    move=field(head.a)*free[:,None]
    reached=here+move[at]
    shift(head.o,move*[head.turn,head.turn,1])
    changed=[head.o.name]
    # Eyes and teeth are hard: each moves as one piece with the skin round it.
    followers=[(o,None) for o in eyes]+[(mesh_named(n,'teeth'),'mouth') for n in names(design.get('teeth'))]
    if not design.get('teeth'):
        suffix=head.o.name.split(' | ',1)[1] if ' | ' in head.o.name else head.o.name
        o=bpy.data.objects.get('Teeth | '+suffix)
        if o and o.type=='MESH':
            followers.append((o,'mouth'))
    for o,kind in followers:
        p=head.local(coordinates(o))
        if kind and 'lip_centre' in now:
            spots=np.array([now[n] for n in ('mouth_l','mouth_r','lip_centre') if n in now])
        else:
            spots=p[p[:,1]>=np.percentile(p[:,1],70)]
        near=np.array([((head.a-q)**2).sum(1).argmin() for q in spots[::max(1,len(spots)//60)]])
        d=move[near].mean(0)
        if np.linalg.norm(d)>1e-7:
            shift(o,np.tile(d*[head.turn,head.turn,1],(len(p),1)))
            changed.append(o.name)
    final={n:goal[n] for n in goal}
    distances={}
    for i,n in enumerate(order):
        if n in final:
            distances[n]={'before_mm':round(1000*float(before[i]),2),'after_mm':round(1000*float(np.linalg.norm(final[n]-reached[i])),2)}
    after=[d['after_mm'] for d in distances.values()]
    return {'ok':max(after)<=2,'head':head.o.name,'created':[],'changed':changed,'distances':distances,
            'max_move_mm':round(1000*float(np.linalg.norm(move,axis=1).max()),2),'limit_mm':round(1000*limit,2),
            'limited':[n for n,l in zip(order,length) if l>limit],
            'fixed_vertices':int((free==0).sum()),'landmarks':shown}


ACTIONS={'mouth':mouth,'face_match':face_match}


def run(action,design):
    if action not in ACTIONS:
        raise ValueError('Unknown face action '+str(action))
    if not isinstance(design,dict):
        raise ValueError('design is a dictionary')
    return ACTIONS[action](design)
