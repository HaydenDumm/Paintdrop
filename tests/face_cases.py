"""Procedural fixture. Coordinates in mm, image origin upper left."""
import json
import time
import bpy
import numpy as np
from importlib import import_module


def test_face(pkg):
    live = import_module(pkg+'.live')
    face = import_module(pkg+'.face')
    D = live.bridge.INFO_FILE.parent
    D.mkdir(exist_ok=True)
    def run(action,**kw):
        r = live.dispatch(dict(action=action,object=o.name,**kw))
        for i in range(500):
            if r.get('state') not in ('running','rebasing'):
                assert r.get('state')!='failed',r
                return r
            time.sleep(.04)
            r = live.status(r['job'])
        raise TimeoutError
    x,z = np.meshgrid(np.arange(-70,71,2),np.arange(-10,161,2))
    y = -65*np.sqrt(np.clip(1-(x/85)**2-((z-77)/120)**2,.02,1))
    v = np.array([x.ravel(),y.ravel(),z.ravel()]).T
    ids = np.arange(x.size).reshape(x.shape)
    a = ids[:-1,:-1].ravel()
    f = np.stack([a,a+1,a+x.shape[1]+1,a+x.shape[1]],1)
    me = bpy.data.meshes.new('Grid head')
    me.from_pydata((v/1000).tolist(),[],f.tolist())
    o = bpy.data.objects.new('Grid head',me)
    bpy.context.collection.objects.link(o)
    me.materials.append(bpy.data.materials.new('Fixture'))
    me.uv_layers.new()
    o.vertex_groups.new(name='Jaw').add([0],1,'REPLACE')
    bindings = {}
    def bind(k,p):
        bindings[k]=[int(ids[(b+10)//2,(a+70)//2]) for a,b in p]
    for s,sign in [('L',-1),('R',1)]:
        for name,d in [('upper',1),('lower',-1)]:
            bind(name+'.'+s,[(sign*(30+t),100+d*round(3*(1-(t/14)**2))*2) for t in range(-14,15,2)])
        bind('jaw.'+s,[(sign*(36+t),t+10) for t in range(0,30,6)])
        bind('brow.'+s,[(sign*t,118) for t in range(18,45,4)])
    bind('mouth',[(-20,42),(0,44),(20,42)])
    bind('side/profile',[(0,t) for t in range(0,150,6)])
    views = {}
    for name,axis in [('front',0),('side',1)]:
        view = views[name] = dict(chin=[180,330],line=[180,130],check=[[40,130],[320,130],140],box=[0,0,360,360],points={})
        rgb = np.ones((360,360,4),'f')
        for k,idx in bindings.items():
            if k.startswith('side/')!=(axis==1):
                continue
            points = v[idx][:,[axis,2]]*[2,-2]+view['chin']
            view['points'][k.split('/')[-1]] = points.tolist()
            for p,q in zip(points,points[1:]):
                col,row = np.linspace(p,q,100).astype(int).T
                rgb[359-row,col,:3]=0
        im=bpy.data.images.new(name,360,360)
        im.pixels.foreach_set(rgb.ravel())
        im.filepath_raw=view['image']=str(D/(name+'.png'))
        im.file_format='PNG'
        im.save()
    doc=dict(**views,origin_mm=[0,0,0],height_mm=100,bindings=bindings)
    w=[]
    tilted=json.loads(json.dumps(views['front']))
    c,s=np.cos(np.radians(5)),np.sin(np.radians(5))
    def turn(p):
        return (np.asarray(p)@[[c,s],[-s,c]]).tolist()
    tilted.update(chin=turn([180,330]),line=turn([180,130]),level=turn([[0,0],[1,0]]))
    tilted['points']={k:turn(p) for k,p in tilted['points'].items()}
    assert np.allclose(face.trace(tilted,100,w)[0]['upper.L'],face.trace(views['front'],100,[])[0]['upper.L'])
    hidden=json.loads(json.dumps(doc))
    hidden.pop('side')
    for p in hidden['front']['points']['upper.L']:
        p.append('hidden')
    assert 'upper.L' not in face.curves(hidden,w)[0] and any('depth' in e for e in w)
    alt=json.loads(json.dumps(views['front']))
    alt['points']['mouth'][0][1]+=20
    assert face.curves(dict(doc,costume=alt),w)[1]['conflicts']
    print('PASS tilt, covered eye, sheet conflict and missing depth')
    def set_mesh(p):
        me.vertices.foreach_set('co',(p/1000).astype('f').ravel())
        me.update()
    damaged=v.copy()
    damaged[:,0]+=3*np.sign(v[:,0])*np.clip((22-abs(v[:,2]-100))/12,0,1)*np.clip(abs(v[:,0])/14,0,1)
    set_mesh(damaged)
    grid=run('face_grid',face=doc,trace=str(D/'test.json'))
    assert len(grid['crops'])>=14
    check=run('face_measure',trace=str(D/'test.json'))
    assert check['table'][0][:4]==['eye spacing',60,66,6],check
    print('PASS independent scale catches +6 mm spacing')
    pose=run('face_fit',face=doc,expression=dict(description='sleepy',lid_height=-.8,brow_angle=2))
    movement=np.load(live._jobs[pose['job']]['path']/'delta.npy')
    assert not movement[:,:2].any() and movement[:,2].min()<-.0007
    assert not movement[bindings['jaw.R']].any()
    print('PASS expression preserves spacing and jaw')
    for k,idx in bindings.items():
        if k.startswith('upper'):
            damaged[idx[1:-1],2]-=1.2
        if k.startswith('jaw'):
            damaged[idx,0]*=.94
        if k=='mouth':
            damaged[idx,2]+=3
    set_mesh(damaged)
    before=live.geometry(me)['v']
    job=live.dispatch(dict(action='face_fit',object=o.name,face=doc))['job']
    chin=int(ids[5,35])
    me.vertices[chin].co.y-=.001
    expected=me.vertices[chin].co.copy()
    result=run('status',job=job)
    assert max(abs(r[3]) for r in result['table'])<.5,result
    assert all(avg<.15 and peak<.5 for avg,peak in result['lids_mean_max_mm'].values())
    applied=run('apply',job=job)
    if applied['state']=='ready':  # review completed rebase before committing
        applied=run('apply',job=job)
    assert applied['state']=='applied',applied
    assert me.vertices[chin].co==expected and me.vertices[-1].co[:]==tuple(before[-1]),(me.vertices[chin].co[:],expected[:],me.vertices[-1].co[:],before[-1])
    assert me.uv_layers.active and me.materials[0] and o.vertex_groups['Jaw'].weight(0)==1
    print('PASS fit, unchanged remote mesh, UV material group, concurrent edit',result['lids_mean_max_mm'])
    assert run('rollback',job=job)['state']=='reverted'
    set_mesh(v)
    bpy.data.libraries.write(str(D/'swap.blend'),{o})
    swap=run('replace',reference=str(D/'swap.blend'),parts=[o.name])
    me.vertices[0].co.x+=.002
    try:
        run('apply',job=swap['job'])
        raise AssertionError('stale replacement')
    except ValueError as e:
        assert 'changed' in str(e)
    swap=run('replace',reference=str(D/'swap.blend'),parts=[o.name])
    assert run('apply',job=swap['job'])['state']=='applied'
    assert o.data!=me and o.data.materials[0]
    assert run('rollback',job=swap['job'])['state']=='reverted' and o.data==me
    print('PASS guarded replacement and rollback')
    assert run('face_eyes',face=doc)['state']=='confirmation'
    job=run('face_eyes',face=doc,confirmed=True)['job']
    assert run('apply',job=job)['state']=='applied'
    assert bpy.context.scene.objects['Eyeball.L'].data.color_attributes['Emission Color']
    assert bpy.context.scene.objects['Lashes.R'].data.polygons
    assert len(o.data.vertices)!=len(me.vertices)
    assert run('rollback',job=job)['state']=='reverted' and o.data==me
    print('PASS eye opening, globe and lash staging, rollback')
    assert 'candidates' in run('audit',detail=True)
    for angle in ('three','left','right'):
        task=run('polish',proof=angle,zoom=1.2)
        assert (live._jobs[task['job']]['path']/'proof.png').exists()
    print('PASS detail audit and directional zoom proofs')
