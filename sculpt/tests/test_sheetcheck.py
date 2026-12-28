"""Deterministic silhouette, budget and separate portrait regressions."""
import json
import sys
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'skills'/'game-ready-character'/'scripts')]
import dotsculpt
import sheetcheck as sc
import delivery


def rectangle(a,b,y0,y1):
    return np.array([[a,0.,y0],[a,0.,y1],[b,0.,y1],[b,0.,y0]])


class TestWidths(unittest.TestCase):
    def setUp(self):
        self.mask=np.zeros((1001,420),bool)
        self.mask[0:1000,100:250]=True
        self.mask[200:480,295:395]=True
        self.view=SimpleNamespace(mask=self.mask,Q=1.,x0=-200.,y0=0.)
        self.tris=np.array([[0,1,2],[0,2,3],[4,5,6],[4,6,7]])
        self.labels=np.repeat(['torso','forearm'],4)
        self.P=np.vstack([rectangle(-100,50,0,1000),rectangle(95,195,200,480)])
        self.parts=[dict(name='forearm',kind='limb',dots=[[145,210,50],[145,470,50]])]

    def check(self):
        return sc.widths({'front':self.view},self.P,self.tris,labels=self.labels,parts=self.parts)

    def test_wider_arm(self):
        self.assertEqual(self.check()['views']['front']['places'],[])
        self.P[-2:,0]+=10
        r=self.check()
        self.assertEqual(json.dumps(r,allow_nan=False),json.dumps(self.check(),allow_nan=False))
        f=r['views']['front']
        self.assertEqual(len(f['places']),1)
        self.assertEqual(f['places'][0]['part'],'forearm')
        self.assertAlmostEqual(f['places'][0]['peak']['percent'],10.,delta=1.5)
        stations=f['limbs'][0]['stations']
        self.assertEqual(len(stations),12)
        self.assertTrue(all(abs(s['percent']-10.)<=1.5 for s in stations))

    def test_shadow_and_unstable(self):
        self.assertTrue(sc.trust(self.mask)['trusted'])
        self.assertFalse(sc.trust(self.mask,.08)['trusted'])
        self.mask[750:975]=False
        self.mask[750:975,135:170]=True
        self.mask[978:990,:]=True
        result=self.check()['views']['front']
        self.assertFalse(result['trusted'])
        self.assertNotIn('summary',result)
        self.assertIn('shadow',result['reason'])

    def test_leg_width_and_gap(self):
        a=np.zeros((1001,300),bool)
        a[:,20:120]=a[:,180:280]=True
        b=a.copy()
        b[:,110:120]=False
        records=sc.leg_check(a,b,1.7,'front',480,930)
        self.assertEqual(len(records),12)
        self.assertTrue(all(r['runs'][0]['narrow'] for r in records))
        self.assertEqual(records[0]['gap']['delta_mm'],17)

    def test_depth_ownership(self):
        front=self.P.copy()
        behind=self.P.copy()
        behind[:,1]+=10
        p=np.vstack([front,behind])
        t=np.vstack([self.tris,self.tris+8])
        a,s=sc.render(p,t,'front',-200,420)
        b,u=sc.render(p,t,'back',-200,420)
        self.assertEqual(a[301,349],0)
        self.assertEqual(b[301,349],10)
        self.assertLess(s[301,349],4)
        self.assertGreaterEqual(u[301,349],4)

    def test_budget(self):
        args=delivery.settings({})
        self.assertEqual(args,(100000,120000,150000))
        for n,expected in [(100000,'preferred'),(120000,'within target'),(148003,'within limit'),(150001,'over limit')]:
            self.assertEqual(delivery.status(n,*args),expected)
        self.assertRaises(ValueError,delivery.settings,{'budget':160000})

    def test_head_cli(self):
        with TemporaryDirectory() as tmp:
            dst=Path(tmp)/'example'
            runner=dotsculpt.Runner(str(dst),say=lambda msg:None)
            runner.stage=lambda *args:None
            img=ROOT/'demo'/'front.png'
            with self.assertRaises(SystemExit):
                runner.new(img.as_posix(),'--head-cuts','21,55',reconstruct=True)
            self.assertFalse(dst.exists())
            runner.new(img.as_posix(),'--cuts','100,300','--head',img.as_posix(),
                       '--head-cuts','200,600',reconstruct=True)
            doc=json.loads((dst/'dots.json').read_bytes())
            self.assertEqual(doc['close_ups']['side']['box'],[200,0,600,None])
            self.assertEqual((dst/'head.png').read_bytes(),img.read_bytes())
            self.assertEqual(doc['pictures']['side']['box'],[100,0,300,None])


if __name__=='__main__':
    unittest.main()
