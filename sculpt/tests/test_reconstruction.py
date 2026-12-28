"""Offline regression checks, using Blender's bundled Python + NumPy."""
from collections import deque
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'skills'/'game-ready-character'/'scripts'))
import forms
import recognition as sem


def reachable(mask,seeds):
    active = seeds & mask
    q = deque(np.argwhere(active))
    while q:
        j,i = q.popleft()
        for y,x in ((j+1,i),(j-1,i),(j,i-1),(j,i+1)):
            if 0<=y<len(mask) and 0<=x<mask.shape[1] and mask[y,x] and not active[y,x]:
                active[y,x] = True
                q.append((y,x))
    return active


class RecognitionTests(unittest.TestCase):
    def test_occluded_flank(self):
        def span(x):
            return 210, 860 if x<185 or x>555 else 610-(x-185)*.29
        profile=forms.belly_profile(0,1000,span)
        self.assertIsNotNone(profile)
        self.assertAlmostEqual(np.interp(480,*profile),span(480)[1],delta=3)
        self.assertLess(np.interp(700,*profile),550)
        self.assertIsNone(forms.belly_profile(0,1000,lambda d: (200,870)))

    def test_orthogonal_resample(self):
        from matte import sample_canvas
        r=np.random.default_rng(827)
        rgb=r.random((110,85,3),dtype=np.float32)
        m=rgb[:,:,1]>.5
        u,v=np.arange(-2,88,.5),np.arange(-1,112,.5)
        img,mask=sample_canvas(rgb,m,u,v)
        np.testing.assert_allclose(img[2:222:2,4:174:2],rgb,atol=.0011)
        np.testing.assert_array_equal(mask[2:222:2,4:174:2],m)
        self.assertFalse(mask[:,0].any())
        np.testing.assert_allclose(img[3,5],rgb[:2,:2].mean((0,1)),atol=1e-6)
        self.assertEqual(mask[3,5],m[:2,:2].sum()>2)

    def test_components(self):
        rng = np.random.default_rng(3791)
        for shape in ((1,1),(40,1),(1,80),(34,33),(65,80),(2,950)):
            for density in (0,.05,.3,.5,.67,.89,1):
                m = rng.random(shape)<density
                seed = rng.random(shape)<.04
                np.testing.assert_array_equal(forms.flood_runs(m,seed),reachable(m,seed))

    def test_prior(self):
        for zone,classes in [('arm',['shoulder','upper_arm','forearm','hand']),
                             ('leg',['thigh','shin','foot'])]:
            p = sem.PRIOR[zone]
            np.testing.assert_allclose(np.array(p['table']).sum(axis=1),1.,atol=.0001)
            names,w = sem.posterior(zone,np.linspace(-.1,1.1,200))
            self.assertEqual(list(dict.fromkeys(names)),classes)
            self.assertTrue(((w>=0)&(w<=1)).all())

    def test_regions(self):
        P = np.array([[2,-5,20],[-2,-5,20],[2,8,20],[2,4,35]],float)
        N = np.array([[0,-1,0],[0,-1,0],[0,1,0],[1,0,0]],float)
        opts = dict(mode='parts', aliases={'body':'shell'},
                    regions=[dict(name='horn',front=[2,20,1,2],mirror=True),
                             dict(name='fin',side=[4,35,1,1],front=[2,35,1,1])])
        names,ids,_,_,_ = sem.classify(P,N,np.zeros(4,int),[dict(name='body')],opts)
        self.assertEqual(names[ids].tolist(),['horn','horn','shell','fin'])

    def test_unknown_is_not_last_owner(self):
        P = np.zeros((2,3))
        names,ids,trust,_,_ = sem.classify(P,P,np.array([-1,0]),[dict(name='wing')],dict(mode='parts'))
        self.assertEqual(names[ids].tolist(),['unknown','wing'])
        self.assertEqual(trust[0],0)

    def test_validation(self):
        with tempfile.TemporaryDirectory() as t:
            for sample in [[],dict(mode='foo'),dict(protect='horn'),dict(masks={'front':'a.png'}),
                           dict(regions=[dict(name='horn',front=[0,0,0,5])]),
                           dict(palette={'zzzzzz':'claw'},masks={'front':'a.png'})]:
                (Path(t)/'recognition.json').write_text(json.dumps(sample))
                self.assertRaises(ValueError,sem.config,t,{})

    def test_quad_pairs(self):
        X = np.array([[x+i*2,y,0.] for i in range(10) for x,y in ((0,0),(1,0),(1,1),(0,1))])
        cells = np.arange(40).reshape(-1,4)
        T = np.concatenate([cells[:,[0,1,2]],cells[:,[0,2,3]]])
        ids = np.zeros(40,int)
        ids[-1] = 1
        for source in (T,T[:,::-1]):
            q,t = sem.quad_faces(X,source,ids)
            self.assertEqual((len(q),len(t)),(9,2))
            self.assertTrue((np.ptp(ids[q],axis=1)==0).all())
            winding = np.cross(X[q[:,1]]-X[q[:,0]],X[q[:,2]]-X[q[:,0]])
            self.assertTrue(np.all(winding[:,2]==(1 if source is T else -1)))

    def test_labels_are_local(self):
        # The same shoulder-to-hand assignment must survive a shift and a
        # different arm length rather than using fixed global height bands.
        for length,top in [(300,110),(440,200)]:
            P = np.zeros((100,3))
            P[:,2] = top+np.linspace(0,length,100)
            names,ids,*_ = sem.classify(P,P,np.zeros(100,int),[dict(name='arm')],dict(mode='humanoid'))
            self.assertEqual(names[ids][[3,26,52,94]].tolist(),['shoulder','upper_arm','forearm','hand'])


if __name__=='__main__':
    unittest.main()
