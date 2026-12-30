"""blender -b --factory-startup --python tests/test_face22.py : mouth and landmark match on a made-up head."""
import importlib
import math
from pathlib import Path
import sys
import time
import types

import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
import numpy as np

pkg=types.ModuleType('pdtest')
pkg.__path__=[str(Path(__file__).resolve().parents[1]/'paintdrop')]
sys.modules['pdtest']=pkg
face=importlib.import_module('pdtest.face22')
FAILED=[]


def check(name,ok,value=''):
    print('ok  ' if ok else 'FAIL',name,value)
    if not ok:
        FAILED.append(name)


def head(name,turned=False):
    """An egg with a nose, a neck hole, a mouth slit with a sock behind it, open and blink keys."""
    rows,cols,slit,half=88,160,33,7
    zs=np.linspace(-.104,.119,rows)
    v,f=[],[]
    for z in zs:
        r=math.sqrt(1-(z/.12)**2)
        for c in range(cols):
            u=2*math.pi*c/cols-math.pi/2
            x,y=.08*r*math.cos(u),.1*r*math.sin(u)
            if y<0:
                y-=.016*math.exp(-(x/.008)**2-((z-.004)/.012)**2)
            v.append((x,y,z))
    z=zs[slit]
    lower={c:slit*cols+c%cols for c in range(-half-1,half+2)}
    upper={}
    for c in range(-half,half+1):
        upper[c]=len(v)
        v.append(v[lower[c]])
    upper[-half-1],upper[half+1]=lower[-half-1],lower[half+1]
    top={i%cols:n for i,n in upper.items()}
    for r in range(rows-1):
        for c in range(cols):
            d=(c+1)%cols
            a,b=r*cols+c,r*cols+d
            if r==slit:
                a,b=top.get(c,a),top.get(d,b)
            f.append((a,b,(r+1)*cols+d,(r+1)*cols+c))
    f.append(tuple((rows-1)*cols+c for c in range(cols)))
    low_sheet=set()
    old_up,old_low=upper,lower
    for step in range(1,8):
        new_up,new_low={},{}
        for c in range(-half-1,half+2):
            x,y,_=v[lower[c]]
            end=abs(c)==half+1
            puff=0 if end or step==7 else .0012*math.sin(step/7*math.pi)
            new_up[c]=len(v)
            v.append((x*.98,y+.004*step,z+puff))
            if end or step==7:
                new_low[c]=new_up[c]
            else:
                new_low[c]=len(v)
                low_sheet.add(len(v))
                v.append((x*.98,y+.004*step,z-puff))
        for c in range(-half-1,half+1):
            f.append((old_up[c],old_up[c+1],new_up[c+1],new_up[c]))
            f.append((old_low[c+1],old_low[c],new_low[c],new_low[c+1]))
        old_up,old_low=new_up,new_low
    me=bpy.data.meshes.new(name)
    me.from_pydata(v,[],f)
    me.uv_layers.new(name='UVMap')
    o=bpy.data.objects.new(name,me)
    bpy.context.scene.collection.objects.link(o)
    o.matrix_world=Matrix.Translation((1.3,.2,1.5))@Matrix.Rotation(math.pi if turned else 0,4,'Z')
    a=np.array(v)
    o.shape_key_add(name='Basis')
    k=o.shape_key_add(name='Open')
    b=a.copy()
    jaw=(a[:,2]<z-1e-6)&(a[:,1]<0)
    jaw[list(lower.values())]=True
    jaw[[lower[-half-1],lower[half+1]]]=False
    jaw[list(low_sheet)]=True
    wide=abs(v[lower[half+1]][0])
    b[:,2]-=jaw*.017*np.clip(1-(np.abs(a[:,0])/wide)**2,0,1)
    k.data.foreach_set('co',b.astype('f').ravel())
    k=o.shape_key_add(name='blink')
    b=a.copy()
    lid=(np.hypot(np.abs(a[:,0])-.03,(a[:,2]-.03)*1.6)<.014)&(a[:,1]<0)&(a[:,2]>.03)
    b[lid,2]-=.006
    k.data.foreach_set('co',b.astype('f').ravel())
    g=o.vertex_groups.new(name='head')
    g.add(list(range(len(v))),1,'REPLACE')
    rig=bpy.data.objects.new(name+' rig',bpy.data.armatures.new(name+' rig'))
    bpy.context.scene.collection.objects.link(rig)
    o.modifiers.new('Armature','ARMATURE').object=rig
    bpy.context.view_layer.update()
    return o


def skin_from(o,directions):
    """Distances to the skin along independent rays, below and behind included."""
    a=face.coordinates(o,o.data.shape_keys.key_blocks[0])
    tree=BVHTree.FromPolygons(a.tolist(),[tuple(p.vertices) for p in o.data.polygons])
    c=np.array(o.matrix_world.translation)
    out=[]
    for d in directions:
        for q in ((0,0,0),(.013,.004,-.03),(-.013,.004,-.03),(0,-.004,-.05)):
            hit=tree.ray_cast(Vector(c+q+d*.5),Vector(-d))
            out.append(-1 if hit[0] is None else hit[3])
    return np.array(out)


for turned in (False,True):
    tag='+Y ' if turned else '-Y '
    o=head('Test head | '+tag.strip(),turned)
    d=np.random.default_rng(2).normal(size=(700,3))
    d/=np.linalg.norm(d,axis=1)[:,None]
    d=d[d[:,2]>-.8]          # straight up the neck hole one sees the inside, that is no skin
    before=skin_from(o,d)
    count=len(o.data.vertices)
    t=time.time()
    r=face.run('mouth',{'head':o.name,'forward':tag.strip()})
    check(tag+'mouth is ok',r['ok'],(round(time.time()-t,2),r['checks'],r['removed_faces'],r['notes']))
    check(tag+'took out the sock',r['removed_faces']>40)
    check(tag+'skin unchanged from outside',np.allclose(before,skin_from(o,d),atol=1e-6),float(np.abs(before-skin_from(o,d)).max()))
    check(tag+'vertices and keys kept',len(o.data.vertices)==count and len(o.data.shape_keys.key_blocks)==3)
    t=bpy.data.objects[r['created'][0]]
    check(tag+'one teeth object',t.name=='Teeth | '+tag.strip() and [k.name for k in t.data.shape_keys.key_blocks]==['Basis','Open'])
    check(tag+'colours, material, rig, weights','Col' in t.data.color_attributes and len(t.data.materials)==1 and t.modifiers[0].object==o.modifiers[0].object and [g.name for g in t.vertex_groups]==['head'])
    o.data.shape_keys.key_blocks['Open'].value=1
    bpy.context.view_layer.update()
    check(tag+'follows the open key',abs(t.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.shape_keys.key_blocks['Open'].value-1)<1e-6)
    o.data.shape_keys.key_blocks['Open'].value=0
    r=face.run('mouth',{'head':o.name,'forward':tag.strip(),'parts':['bag','teeth','tongue']})
    check(tag+'second run replaces its own piece',r['ok'] and not r['created'] and r['changed']==[t.name],r['checks'])

    marks=face.run('face_match',{'head':o.name,'forward':tag.strip()})
    check(tag+'all landmarks measured',not marks['missing'],marks['missing'])
    now=marks['landmarks']
    target={n:list(now[n]) for n in ('nose_tip','chin','mouth_l','mouth_r','eye_out_l','eye_out_r')}
    ahead=1 if turned else -1
    target['nose_tip'][1]+=.004*ahead
    target['chin'][2]-=.003
    for n in ('mouth_l','mouth_r'):
        target[n][2]+=.002
    a=[face.coordinates(o,k) for k in o.data.shape_keys.key_blocks]
    r=face.run('face_match',{'head':o.name,'forward':tag.strip(),'landmarks':target,'teeth':t.name})
    b=[face.coordinates(o,k) for k in o.data.shape_keys.key_blocks]
    check(tag+'landmarks reached',r['ok'] and max(x['after_mm'] for x in r['distances'].values())<.5,r['distances'])
    check(tag+'same change in every key',all(np.allclose(b[i]-a[i],b[0]-a[0],atol=1e-6) for i in range(3)))
    moved=np.linalg.norm(b[0]-a[0],axis=1)
    rim=a[0][:,2]<a[0][:,2].min()+1e-5
    ears=np.abs(a[0][:,0]-1.3)>.0785
    check(tag+'neck seam and ears fixed',moved[rim].max()<1e-6 and moved[ears].max()<1e-6)
    check(tag+'teeth follow',t.name in r['changed'])
    target['nose_tip'][1]+=.03*ahead
    r=face.run('face_match',{'head':o.name,'forward':tag.strip(),'landmarks':target})
    check(tag+'limit holds',r['max_move_mm']<=r['limit_mm']+.01 and 'nose_tip' in r['limited'],(r['max_move_mm'],r['limit_mm']))

o=head('Picture head')
now=face.run('face_match',{'head':o.name})['landmarks']
w=now['nose_tip']
r=face.run('face_match',{'head':o.name,'landmarks':{'nose_tip':{'front':[500,380],'side':[185,380]}},
    'scale':{'front':{'at':[500,400],'world':w,'mm_per_px':.1},'side':{'at':[200,400],'world':w,'mm_per_px':.1,'facing':'left'}}})
new=face.run('face_match',{'head':o.name})['landmarks']['nose_tip']
check('picture coordinates',r['ok'] and abs(new[2]-w[2]-.002)<.0006 and abs(new[1]-w[1]+.0015)<.0006,(w,new))
for bad,text in (({'head':'nobody'},'head mesh'),({'head':o.name,'parts':['lips']},'parts')):
    try:
        face.run('mouth',bad)
        check('plain error '+text,False)
    except ValueError as e:
        check('plain error '+text,text in str(e),e)
print('FACE22',('FAILED '+', '.join(FAILED)) if FAILED else 'PASSED')
if FAILED:
    sys.exit(1)
