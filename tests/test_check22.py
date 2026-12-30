"""Synthetic heads for check22. blender -b --factory-startup --python-exit-code 1 --python tests/test_check22.py"""
import importlib
import json
import math
from pathlib import Path
import sys
import tempfile
import time
import types

import bpy
import numpy as np

pkg=types.ModuleType('pd22test')
pkg.__path__=[str(Path(__file__).resolve().parents[1]/'paintdrop')]
sys.modules[pkg.__name__]=pkg
check=importlib.import_module('pd22test.check22')
R=np.array([.080,.100,.120])
MOUTH=np.array([0,-.088,-.057])


def mesh(name,P,F,colour=None):
    m=bpy.data.meshes.new(name)
    m.from_pydata([tuple(p) for p in P],[],[tuple(int(i) for i in f) for f in F])
    m.update()
    o=bpy.data.objects.new(name,m)
    bpy.context.scene.collection.objects.link(o)
    if colour:
        mat=bpy.data.materials.new(name)
        mat.diffuse_color=(*colour,1)
        m.materials.append(mat)
    return o


def ball(n,m,r,at=(0,0,0)):
    """Closed ball with its pole on -Y, so eyes and mouth lie in an even grid."""
    P=[[0,-1,0]]
    for i in range(1,n):
        a=math.pi*i/n
        P+=[[math.sin(a)*math.cos(2*math.pi*j/m),-math.cos(a),math.sin(a)*math.sin(2*math.pi*j/m)] for j in range(m)]
    P.append([0,1,0])
    ring=lambda i,j:1+(i-1)*m+j%m
    F=[[0,ring(1,j),ring(1,j+1)] for j in range(m)]
    F+=[[ring(i,j),ring(i+1,j),ring(i+1,j+1),ring(i,j+1)] for i in range(1,n-1) for j in range(m)]
    F+=[[ring(n-1,j),len(P)-1,ring(n-1,j+1)] for j in range(m)]
    return np.array(P)*r+at,F


def head(membrane=False,hole=False,bag=True,spike=False,blink=1.):
    """An egg made of a front grid (with slit mouth and eye openings) and a back."""
    xs=np.linspace(-1,1,81)
    zs=np.linspace(-1,1,121)
    P,F,index=[],[],{}

    def point(side,i,j,extra=0):
        # square grid on an ellipse; both halves share the rim
        a,b=xs[i],zs[j]
        x,z=a*math.sqrt(1-b*b/2),b*math.sqrt(1-a*a/2)
        rim=i in (0,80) or j in (0,120)
        key=(0 if rim else side,i,j,0 if rim else extra)
        if key not in index:
            index[key]=len(P)
            P.append([x*R[0],side*math.sqrt(max(0,1-x*x-z*z))*R[1],z*R[2]])
        return index[key]
    slit=min(range(121),key=lambda j:abs(zs[j]*R[2]-MOUTH[2]))
    lips=range(31,50)
    low=[]
    for i in range(80):
        for j in range(120):
            for side in (-1,1):
                x,z=(xs[i]+xs[i+1])/2*R[0],(zs[j]+zs[j+1])/2*R[2]
                if side<0 and any(((x-e)/.014)**2+((z-.005)/.009)**2<1 for e in (-.03,.03)):
                    continue
                if hole and side<0 and abs(x-.045)<.008 and abs(z+.045)<.007:
                    continue
                q=[]
                for k,l in ((i,j),(i+1,j),(i+1,j+1),(i,j+1)):
                    split=side<0 and l==slit and k in lips and j<slit
                    q.append(point(side,k,l,1 if split else 0))
                    if split:
                        low.append(q[-1])
                F.append(q if side<0 else q[::-1])
    # both rims start and end in the shared corner of the mouth
    up=[index[-1,k,slit,0] for k in range(lips[0]-1,lips[-1]+2)]
    down=[index.get((-1,k,slit,1),index[-1,k,slit,0]) for k in range(lips[0]-1,lips[-1]+2)]
    if membrane:
        F+=[[down[k],down[k+1],up[k+1],up[k]] for k in range(1,len(up)-2)]
    P=np.array(P)
    if bag:
        # upper and lower rim run back to one wall 45 mm deep
        start=len(P)
        rows=[]
        for rim in (up,down):
            old=rim
            for s in range(1,7):
                new=[start+k for k in range(len(rim))]
                start+=len(rim)
                q=P[rim]*[.95,1,1]+[0,.0075*s,(1 if rim is up else -1)*.004*min(s,3)]
                P=np.vstack([P,q])
                # the lining faces the viewer: roof down, floor up
                F+=[[old[k],old[k+1],new[k+1],new[k]][::-1 if rim is up else 1] for k in range(len(rim)-1)]
                rows.append((old,new))
                old=new
        F+=[[old[k],old[k+1],rows[5][1][k+1],rows[5][1][k]] for k in range(len(rim)-1)]
        for (a,b),(c,d) in zip(rows[:6],rows[6:]):
            F+=[list(dict.fromkeys((a[k],b[k],d[k],c[k])))[::1 if k else -1] for k in (0,-1)]
    o=mesh('Head',P,F,(.75,.5,.4))
    o.shape_key_add(name='Basis')
    key=o.shape_key_add(name='open')
    lower=set(down)-set(up)
    under={v for (side,i,j,_),v in index.items() if side<0 and j<slit}
    if bag:
        for old,new in rows[6:]:
            lower|=set(new)
    Q=P.copy()
    for i,p in enumerate(P):
        w=max(0,1-(p[0]/.026)**2)*.018
        if i in lower:
            Q[i,2]-=w
        elif i in under:
            Q[i,2]-=w*np.clip(1-(MOUTH[2]-p[2])/.05,0,1)
    key.data.foreach_set('co',Q.ravel())
    key=o.shape_key_add(name='blink')
    Q=P.copy()
    for e in (-.03,.03):
        for i in np.nonzero((((P[:,0]-e)/.0175)**2+((P[:,2]-.005)/.0125)**2<1)&(P[:,1]<0))[0]:
            Q[i,2]+=(.005-P[i,2])*blink
            Q[i,1]-=.003
    key.data.foreach_set('co',Q.ravel())
    if spike:
        key=o.shape_key_add(name='smile')
        Q=P.copy()
        Q[np.argmin(np.linalg.norm(P-[.05,-.06,-.03],axis=1))]+=[.02,-.02,0]
        key.data.foreach_set('co',Q.ravel())
    return o


def eyes():
    out=[]
    for e in (-.03,.03):
        y=-R[1]*math.sqrt(1-(e/R[0])**2-(.005/R[2])**2)
        P,F=ball(16,20,.018,(e,y+.0205,.005))
        out.append(mesh('Eye.'+('R' if e<0 else 'L'),P,F))
    return out


def surface(x,z,out=0):
    """Point on the front of the head at x, z, moved `out` metres along the normal."""
    p=np.array([x,-R[1]*math.sqrt(max(0,1-(x/R[0])**2-(z/R[2])**2)),z])
    n=p/R**2
    return p+n/np.linalg.norm(n)*out


def lock(points,width=.012,thick=.003):
    c=np.array(points,float)
    d=np.gradient(c,axis=0)
    d/=np.linalg.norm(d,axis=1)[:,None]
    n=c/R**2
    n-=(n*d).sum(1)[:,None]*d
    n/=np.linalg.norm(n,axis=1)[:,None]
    s=np.cross(d,n)
    P=[]
    for i in range(len(c)):
        w=max(.08,1-(i/(len(c)-1))**2.5)
        P+=[c[i]+s[i]*math.cos(a)*width*w+n[i]*math.sin(a)*thick*w for a in np.arange(6)*math.pi/3]
    F=[[6*i+k,6*i+(k+1)%6,6*i+6+(k+1)%6,6*i+6+k] for i in range(len(c)-1) for k in range(6)]
    return np.array(P),F+[[5,4,3,2,1,0],[len(P)-6+k for k in range(6)]]


def hair(gap=.0035,floating=False,buried=False):
    locks=[]
    for x in np.linspace(-.042,.042,8):
        out=lambda t:.001+(gap-.001)*min(1,t*4)
        locks.append(lock([surface(x*(1+.1*t),.108-.078*t-.3*x*x/.04,out(t)) for t in np.linspace(0,1,14)]))
    if floating:
        locks.append(lock([[.10+.03*t,.02,.10-.10*t] for t in np.linspace(0,1,12)]))
    if buried:
        locks.append(lock([surface(.052,.09-.10*t,.002 if t<.35 else -.004) for t in np.linspace(0,1,14)]))
    # a loose curl on the crown stands on its root and is no fault
    locks.append(lock([[.02*math.sin(3*t),.01+.02*t,.119+.05*math.sin(2.6*t)] for t in np.linspace(0,1,14)],.004,.004))
    P,F,n=[],[],0
    for p,f in locks:
        P.append(p)
        F+=[[i+n for i in q] for q in f]
        n+=len(p)
    return mesh('Hair',np.vstack(P),F,(.2,.1,.08))


def teeth():
    P,F=[],[]
    for z in (MOUTH[2]+.001,):
        for k in range(13):
            x=(k-6)*.0026
            y=surface(x,z)[1]+.006
            P+=[[x,y,z+.003],[x,y,z-.005]]
        F+=[[2*k,2*k+1,2*k+3,2*k+2] for k in range(12)]
    return mesh('Teeth',P,F,(.9,.9,.85))


def scene(with_teeth=True,h=None,**skin):
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    head(**skin)
    e=eyes()
    hair(**(h or {}))
    d=dict(head='Head',hair='Hair',eyes=[o.name for o in e],forward='-Y')
    if with_teeth:
        teeth()
        d['teeth']='Teeth'
    # a parent that is offset must not matter
    rig=bpy.data.objects.new('Rig',None)
    bpy.context.scene.collection.objects.link(rig)
    for o in list(bpy.data.objects):
        if o!=rig:
            o.parent=rig
    rig.location=(2.4,.3,1.5)
    bpy.context.view_layer.update()
    return d


CASES={'clean':({},{},set()),
       'fringe':({},dict(h=dict(gap=.024)),{'fringe_gap'}),
       'floating':({},dict(h=dict(floating=True)),{'floating_root'}),
       'buried':({},dict(h=dict(buried=True)),{'hair_in_face'}),
       'membrane':({},dict(membrane=True),{'mouth_membrane'}),
       'no bag':({},dict(bag=False),{'mouth_see_through'}),
       'toothless':({},dict(with_teeth=False),{'no_teeth'}),
       'hole':({},dict(hole=True),{'hole'}),
       'lids':({},dict(blink=.4),{'blink_gap'}),
       'spike':({},dict(spike=True),{'key_spike'}),
       'landmark':(dict(landmarks={'nose':[2.4,.18,1.49]}),{},{'landmark'}),
       'band':((.07,.004,.004),{},{'hair_cross'}),
       'worn clip':((.008,.008,.008),{},set())}
failed=[]
for name,(extra,build,want) in CASES.items():
    d=scene(**build)
    if isinstance(extra,tuple):
        P,F=ball(8,10,np.array(extra),surface(0,.07,.004)+[2.4,.3,1.5])
        mesh('Part',P,F)
        extra=dict(parts=['Part'])
    d.update(extra)
    before={o.name for o in bpy.data.objects}
    t=time.time()
    r=check.run('face_check',d)
    t=time.time()-t
    json.dumps(r)
    got=[f['id'] for f in r['faults']]
    good=set(got)==want and len(got)==len(set(got)) and r['ok']==(not any(f['severity']>=.3 for f in r['faults'])) \
        and before=={o.name for o in bpy.data.objects} and t<6
    print('CASE','ok  ' if good else 'FAIL',name,got,'%.2fs'%t,r['score'])
    if not good:
        failed.append(name)
        print('    ',json.dumps(r)[:900])
d=scene(h=dict(gap=.024))
with tempfile.TemporaryDirectory() as folder:
    r=check.run('contact',dict(d,_folder=folder))
    data=Path(r['path']).read_bytes()
    assert data[:4]==b'\x89PNG' and len(data)<120000 and r['marked']==['fringe_gap'],r
    im=bpy.data.images.load(r['path'])
    assert tuple(im.size)==(r['width'],r['height'])
    if '--keep' in sys.argv:
        Path(sys.argv[-1]).write_bytes(data)
for bad in ({},{'head':'nobody'},{'head':'Head','forward':'up'}):
    try:
        check.run('face_check',bad)
    except ValueError:
        continue
    raise AssertionError('Accepted '+str(bad))
assert not failed,failed
print('check22: all cases passed')
