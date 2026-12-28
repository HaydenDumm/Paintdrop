"""Deterministic paint, fabric and visual checks. Run with Blender's Python."""
import sys
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'skills/game-ready-character/scripts'))
import brush
import style


def grid(side=170):
    y,x = np.mgrid[:side,:side].astype(np.float32)
    return x,y,np.stack([x.ravel(),np.zeros(x.size),-y.ravel()],axis=1)/600


def texture(a):
    return style.texture_array(np.repeat(a[...,None],3,axis=2),np.ones_like(a),1000,most=48)


class Painter(unittest.TestCase):
    def test_band_preserves_tone(self):
        rgb=np.tile(np.linspace(.07,.13,51)[:,None],(1,3))
        d=np.full(len(rgb),12.)
        mid=np.median(rgb,axis=0)
        legacy=mid*.69+np.clip(rgb,.52*mid,1.34*mid)*.31
        np.testing.assert_array_equal(brush.band_tone(rgb,d,0),legacy)
        interior=brush.band_tone(rgb,d,1)
        edge=brush.band_tone(rgb,d*0,1)
        self.assertGreater(np.ptp(interior),.8*np.ptp(rgb))
        self.assertLess(np.ptp(edge),.4*np.ptp(rgb))

    def test_clothing_agreement(self):
        class Page:
            Q = 1
            def __init__(self):
                self.img = np.full((1000,400,3),[.72,.46,.31],np.float32)
                self.mask = np.ones(self.img.shape[:2],bool)
                self.img[180:425,110:290] = [.42,.67,.93]
                self.img[180:325,15:385] = [.42,.67,.93]
                self.img[425:,110:290] = [.05,.15,.27]
            def uv(self,x,y):
                return x+200,y
        front,back = Page(),Page()
        # Sampled surface regions of a simple upright figure.
        rows = np.arange(1000)
        labels = np.select([rows<140,rows<190,rows<345,rows<500,rows<570],
                           ['head','neck','upper_arm','forearm','torso'],default='thigh')
        width = np.where(np.isin(labels,['forearm','upper_arm']),130.,54.)
        X = np.column_stack([width,rows*0.,1000-rows])
        args = X,1.,labels
        shirt,lower,measured = brush.garments(dict(front=front,back=back),*args)
        self.assertTrue(shirt[281] and not shirt[410] and lower[755])
        self.assertAlmostEqual(measured['waist'],425,delta=1.)
        self.assertIsNone(brush.garments(dict(front=front),*args))
        back.img[:] = .48
        self.assertIsNone(brush.garments(dict(front=front,back=back),*args))
        front.img[:] = .48
        self.assertIsNone(brush.garments(dict(front=front,back=back),*args))

    def test_projection_slit(self):
        class Page:
            Q = 1
            mask = np.zeros((300,300),bool)
            img = np.ones((300,300,3),np.float32)
            def uv(self,x,y):
                return x+150,y-400
        c = Page()
        c.mask[10:-10,90:210] = True
        c.img[10:-10,90:210] = [.2,.3,.4]
        c.img[100:,148:153] = 1.
        x = np.array([0.,20.,59.])
        y = np.full(3,580.)
        color = c.img[180,[150,170,209]]
        self.assertEqual(brush.projection_mask(c,x,y,color).tolist(),[False,True,False])
        c.img[100:,125:175] = 1.
        self.assertTrue(brush.projection_mask(c,x,y,color)[0])

    def test_artifacts(self):
        x,y,q = grid()
        rng = np.random.default_rng(52)
        nearest = np.full_like(x,1e6)
        for a,b in rng.uniform(0,len(x),size=(180,2)):
            nearest = np.minimum(nearest,np.hypot(x-a,y-b))
        examples = {'noise':rng.random(x.shape),'cells':np.minimum(nearest/7,1)}
        for mode in ('flow','dabs'):
            examples[mode] = .5+.35*brush.strokes(q,mode=mode).reshape(x.shape)
        for name,a in examples.items():
            with self.subTest(name=name):
                stats = texture(a)
                self.assertGreaterEqual(stats['marked'],8)
                self.assertEqual(stats['wild']>.42,name in ('noise','cells'),(name,stats))
        self.assertIsNone(texture(x[:8,:8]))

    def test_seam_continuity(self):
        _,_,q = grid(32)
        t = brush.unit(np.column_stack((q[:,0]*3+1,q[:,1],q[:,2]*19)))
        d = brush.tangent(t,np.broadcast_to([0.,1.,0.],t.shape))
        self.assertLess(abs(d[:,1]).max(),1.e-7)
        for mode in ('flow','dabs'):
            a = brush.strokes(q,d,mode=mode,seed=71)
            b = brush.strokes(q[::-1],d[::-1],mode=mode,seed=71)
            self.assertTrue(np.array_equal(a,b[::-1]))
            self.assertFalse(np.array_equal(a,brush.strokes(q,d,mode=mode,seed=72)))

    def test_painted_stitches(self):
        x,y,q = grid()
        a = np.repeat([[.35,.24,.18]],len(q),axis=0)
        hit = (((x%14)<8)&(y%15<2)).ravel()
        a[hit] += .22
        m = np.broadcast_to(a.mean(0),a.shape)
        new = brush.pigment(a,m,np.zeros(len(q)),brush.strokes(q))
        old_span = a[hit].mean()-a[~hit].mean()
        new_span = new[hit].mean()-new[~hit].mean()
        self.assertGreater(new_span/old_span,.70)
        self.assertLess(abs(new.mean(0)/a.mean(0)-1).max(),.03)

    def test_quiet_and_switch(self):
        _,_,q = grid(26)
        rgb = np.random.default_rng(0).uniform(.12,.63,(len(q),3)).astype(np.float32)
        eye = np.arange(len(q))<105
        labels = np.where(eye,'eye','trousers')
        T = np.arange(len(q))
        E = np.column_stack([T,np.roll(T,1)])
        n = np.broadcast_to([0.,-1.,0.],q.shape)
        X = q.copy()
        def run(settings):
            return brush.surface(q,n,E,lambda v:(np.roll(v,1,0)+np.roll(v,-1,0))/2,
                                 rgb,labels,T,[],np.zeros(len(T)),.0017,False,settings)[0]
        self.assertEqual(run({'strength':0}).tobytes(),rgb.tobytes())
        self.assertEqual(run({'quiet':['trousers']}).tobytes(),rgb.tobytes())
        p = run({})
        self.assertTrue(np.array_equal(q,X))
        self.assertTrue(np.array_equal(p[eye],rgb[eye]))
        self.assertFalse(np.array_equal(p[~eye],rgb[~eye]))
        self.assertEqual(p.tobytes(),run({}).tobytes())
        for k in ('metal','eyes','mouth','brows','print','face','belt buckle'):
            self.assertEqual(brush.kind(k),'quiet')
        for settings in ({'strength':-1},{'mode':'noise'},{'quiet':'arm'},{'seed':-1}):
            with self.assertRaises(ValueError):
                brush.config(settings)

    def test_skin_and_seam(self):
        rgb = np.repeat([[.38,.25,.15]],3,axis=0)
        f = np.zeros(3)
        warm = brush.pigment(rgb,rgb,f,f,material='skin',blush=np.array([0.,1.,0.]))
        self.assertGreater(warm[1,0],warm[0,0])
        self.assertLess(warm[1,1],warm[0,1])
        lip = brush.pigment(rgb,rgb,f,f,seam=np.array([1.,0.,0.]),lip=np.array([0.,1.,0.]))
        self.assertLess(lip[0].sum(),lip[2].sum())
        self.assertGreater(lip[1].sum(),lip[2].sum())

    def test_palette_and_lock(self):
        u = np.linspace(.05,.95,100)
        rgb = np.stack([u*.25,u*.4,u*.45],axis=1)
        target = brush.palette(rgb)
        recovered = brush.calibrate(rgb*1.5,target,brush.palette(rgb*1.5))
        self.assertTrue(np.allclose(rgb,recovered))
        self.assertLessEqual(brush.calibrate(rgb,target,target*.01).max(),1.6*rgb.max()+1.e-8)
        n = 50
        col = np.arange(22)*2*np.pi/22
        q = np.column_stack([np.tile(np.cos(col),n),np.tile(np.sin(col),n),np.repeat(np.arange(n),22)])
        axis,band = brush.sheet_axes(np.vstack([q,q[[0,-1]]]),{'kind':'lock'})
        self.assertEqual(len(axis),len(q)+2)
        self.assertGreater(np.min(axis[:,2]),.99)
        self.assertGreater(band.max(),.20)
        self.assertLess(band.min(),-.10)

    def test_orthographic_and_boxes(self):
        X = np.array([[x,d,1000-y] for d in [-2.,2.] for y in [0.,90.] for x in [0.,90.]])
        T = np.array([[0,1,2],[1,3,2],[4,5,6],[5,7,6]])
        labels = (X[:,1]>0).astype(int)
        rgb = np.full(X.shape,.4)
        for view,owner in (('front',0),('back',1)):
            pic,parts = style.raster(X,T,rgb,labels,1.,view,0,(125,99))
            self.assertEqual(parts[61,45],owner)
            self.assertEqual(parts[10,10],-1)
            boxes = style.suggest(parts,np.ones_like(parts,bool))
            self.assertEqual(list(boxes),[owner])
            self.assertGreaterEqual(boxes[owner][2]-boxes[owner][0],72)
            self.assertTrue(np.isfinite(pic).all())

    def test_acceptance(self):
        r = dict(span=20,mid=.31,share=.1,fine=1.1,shade=20,turn=0)
        self.assertEqual(style.judge(r,dict(r,span=12))[0],'weak')
        self.assertEqual(style.judge(r,dict(r,span=6))[0],'TOO FLAT')
        self.assertEqual(style.judge(r,dict(r,shade=4))[0],'GREY SHADE')
        self.assertEqual(style.judge(r,r)[0],'OK')

    def test_style_stage_reports_failure(self):
        x,y,_ = grid(64)
        paint = np.stack([.25+.01*x,.14+.006*x,.10+.005*x],axis=2)
        alpha = np.ones(x.shape)
        missing = np.full_like(paint,.5)
        box = [4,4,60,60]
        doc = dict(reference=dict(file='a.png',tall=1000,ground='#FFFFFF'),
                   render=dict(file='b.png',tall=1000,ground='#FFFFFF'),
                   materials=dict(coat=[box,box]))
        with TemporaryDirectory() as folder, patch.object(style,'save'), patch('builtins.print'):
            with patch.object(style,'picture',side_effect=[(paint,alpha),(missing,alpha)]):
                self.assertFalse(style.check(folder,folder,doc))
                self.assertIn('TOO FLAT',(Path(folder)/'style_report.json').read_text())
            with patch.object(style,'picture',return_value=(paint,alpha)):
                self.assertTrue(style.check(folder,folder,doc))
            with patch.object(style,'texture',return_value=dict(wild=.55,marked=12)):
                self.assertFalse(style.check(folder,folder,dict(textures=dict(vest=['coat.png',2000]))))


if __name__=='__main__':
    unittest.main()
