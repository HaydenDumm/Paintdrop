"""Anatomical profile, volume, fold, symmetry and feedback tests in Blender."""
import importlib
import json
import numpy as np


def _sphere(levels=3):
    v = np.vstack((np.eye(3),-np.eye(3)))
    f = np.array([[0,1,2],[1,3,2],[3,4,2],[4,0,2],
                  [1,0,5],[3,1,5],[4,3,5],[0,4,5]])
    for _ in range(levels):
        n = len(v)
        edges = np.sort(f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)
        e, ids = np.unique(edges,axis=0,return_inverse=True)
        mid = v[e].mean(1)
        v = np.vstack((v,mid/np.linalg.norm(mid,axis=1)[:,None]))
        a,b,c = f.T
        i,j,k = ids.reshape(-1,3).T+n
        f = np.vstack([np.column_stack(t) for t in ((a,i,k),(i,b,j),(k,j,c),(i,j,k))])
    return v,f


def test_anatomy(pkg):
    a = importlib.import_module(pkg+'.anatomy')
    v,f = _sphere()
    g = {'DEF-wing.L':np.flatnonzero(v[:,0]>.45).tolist(),
         'h_thighR':np.flatnonzero(v[:,0]<-.45),
         'mixamorig:LeftUpLeg':np.flatnonzero(v[:,0]>.45),
         'tail.002':np.flatnonzero(v[:,1]>.65),
         'invalid':[], 'foot':[9999,-1]}
    hints = a.classify(v,f,'Body',g)
    names = {hint['region'] for hint in hints}
    assert {'wing.L','thigh.R','thigh.L','tail'}<=names and 'foot' not in names, hints
    assert a.classify(v,f,'Sphere',{})==[]
    assert a.classify(v,f,'Antler_R',{})[0]['region']=='antler.R'
    json.dumps(hints,allow_nan=False)
    print('PASS labelled limbs, appendages and unknown shape abstention')

    ones = np.ones(len(v))
    # Contraction of a convex region is the broad component that should be removed.
    x = v*.98
    rounded, info = a.refine(v,f,x,ones,dict(region='seat'))
    volume = lambda p: np.einsum('ij,ij->',p[f[:,0]],np.cross(p[f[:,1]],p[f[:,2]]))/6.
    error = abs(volume(rounded)-volume(v))/abs(volume(x)-volume(v))
    assert error<.16 and info['profile']=='rounded', (error,info)
    # A planar strip folded 90 degrees along its centerline.
    strip = np.array([[i,y,-abs(i)] for y in range(4) for i in (-1,0,1)],float)
    tris = np.array([[a,b,c] for t in (0,1,3,4,6,7)
                     for a,b,c in [(t,t+1,t+4),(t,t+4,t+3)]])
    flat = strip.copy()
    flat[1::3,2] -= .1
    kept, stats = a.refine(strip,tris,flat,np.ones(len(strip)),dict(region='jeans'))
    assert stats['protected']>=4 and stats['profile']=='fabric'
    assert abs(kept[1::3,2]).max()<.02
    print('PASS coherent volume recovery and fold retention')

    off = x.copy()
    off[v[:,0]>.1,2] += .012
    opts = dict(symmetry=True,symmetry_plane=.2)
    shift = np.array([.2,0.,0.])
    sym, stats = a.refine(v+shift,f,off+shift,ones,opts)
    assert stats['pairs']>50
    reflected = (sym-shift)*[-1,1,1]
    for i in np.flatnonzero(v[:,0]>.1)[::7]:
        j = np.linalg.norm(v-v[i]*[-1,1,1],axis=1).argmin()
        assert np.linalg.norm(reflected[i]-(sym[j]-shift))<1.e-6
    mask = np.clip(v[:,0],0,1)
    half, _ = a.refine(v,f,off,mask,dict(symmetry=True))
    assert np.array_equal(half[mask==0],v[mask==0])
    print('PASS optional bilateral displacement with mask and shifted plane')

    # Learn from approved coordinates, preserve unrelated vertices and serialize only numbers.
    prefs = a.learn(v,f,rounded,rounded+v*.01,{})
    assert 0.<prefs['fullness']<=1. and prefs['folds']==0.
    updated,_ = a.refine(v,f,x,ones,dict(region='seat', learned=prefs))
    assert volume(updated)>volume(rounded)
    base = v.copy()
    base[v[:,2]>.7] *= .98
    edited = base.copy()
    edited[v[:,2]<-.7] += .03
    other = a.learn(v,f,base,edited,{})
    assert not any(other.values())
    saved = a.learn(strip,tris,kept,strip,{})
    assert saved['folds']>0.
    json.dumps(prefs,allow_nan=False)
    print('PASS local shape preferences, fold correction and unrelated edit exclusion')

    local = dict(center=[0,0,0],radius=1.15,region='seat')
    shaped = rounded + v*(v[:,2:3]*.006)
    learned = a.learn(v,f,rounded,shaped,local)
    assert learned['vertical']>.1 and abs(learned['fullness'])<.01,learned
    taller, _ = a.refine(v,f,x,ones,dict(local,learned=learned))
    assert np.linalg.norm(taller-shaped)<np.linalg.norm(rounded-shaped)
    assert not any(a.learn(v,f,rounded,rounded+[.01,0.,0.],local).values())
    print('PASS spatial contour preference and translation rejection')

    # A lateral brush artifact should not slide a painted outline sideways.
    sideways = np.cross(v,[0.,0.,1.])*.01
    smooth, _ = a.refine(v,f,v+sideways,ones,dict(region='jacket'))
    assert np.linalg.norm(smooth-v)<.22*np.linalg.norm(sideways)

    # Compare polishing against the same unfiltered Taubin pass on a noisy
    # sphere with no bone labels, and require equal behavior at another scale.
    noise = np.random.default_rng(812).uniform(-.018,.018,len(v))
    raised = v*(1.+noise[:,None])
    edges = np.vstack((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]))
    i,j = np.unique(np.sort(edges,axis=1),axis=0).T
    count = np.bincount(i,minlength=len(v))+np.bincount(j,minlength=len(v))
    candidate = raised.copy()
    for k in (.48,-.39)*3:
        acc = np.zeros_like(raised)
        np.add.at(acc,i,candidate[j])
        np.add.at(acc,j,candidate[i])
        candidate += k*(acc/count[:,None]-candidate)
    options = dict(strength=.65)
    refined, _ = a.refine(raised,f,candidate,ones,options)
    rescaled, _ = a.refine(raised*1000,f,candidate*1000,ones,options)
    assert np.allclose(refined,rescaled/1000.,atol=1.e-8)
    def residual(p):
        y = raised+.65*(p-raised)
        return np.linalg.norm(np.linalg.norm(y,axis=1)-1.)
    assert residual(refined)<residual(candidate), (residual(refined),residual(candidate))
    print('PASS painted landmark preservation and scale-independent denoising')
