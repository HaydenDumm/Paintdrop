"""Offline anatomy checks. Use Blender's Python, no bpy or external assets.

    python tests/test_limbs.py --score .
    python tests/test_limbs.py --score path/to/older/source

Score the image-to-volume proposal in isolation before projection refinement
or cleanup. It is an approximate point-to-implicit-surface distance for a
synthetic character of height 1.8 m. It is not an exported mesh benchmark.
"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCORE = __name__ == '__main__' and sys.argv[1:2] == ['--score']
source = Path(sys.argv[2]) if SCORE and len(sys.argv)>2 else ROOT
sys.path.insert(0,str(source/'skills'/'game-ready-character'/'scripts'))
import autotrace
import dotkit as dk
import forms
import recognition

if not SCORE:
    import limbs


class Picture:
    """A calibrated orthographic image. The pixel origin is on the spine."""
    x0 = -260
    Q = 1.
    y0 = 0.

    def __init__(self, body, arm):
        self.mask = body | arm
        self.img = np.ones((*body.shape,3),dtype='f')
        self.img[body] = [.16,.28,.42]
        self.img[arm] = [.79,.46,.31]

    def at(self, a, x, y):
        i = np.rint(y).astype(int).clip(0,len(a)-1)
        j = np.rint(x-self.x0).astype(int).clip(0,a.shape[1]-1)
        return a[i,j]


def figure():
    """Build three views independently of the field code. The arm grows
    around the deltoid, narrows at the elbow and twists through the forearm.
    Two offset ovoids on a tapered rib cage give the torso its front profile."""
    y = np.arange(1001)
    X = np.arange(-260,261)[None,:]
    interp = lambda a,b: np.interp(y,a,b,left=0.,right=0.)
    bridge = [0,18,62,96,126,144,160,178,198,225,261,304,350,400,462,492,524]
    ax = interp(bridge,[9,38,49,45,31,21,22,55,81,88,86,79,61,74,95,94,67])
    ad = interp(bridge,[9,43,57,54,40,24,24,39,52,61,62,57,47,54,68,66,36])
    cx = interp([453,534,670,734,795,913,960,1000],[46,53,62,63,66,69,70,74])
    cr = interp([453,534,670,734,795,913,960,1000],[46,47,36,29,34,22,18,27])
    # A smooth top and a fuller lower part of the chest.
    v = (y-264)/40.
    fx = np.clip(1.-v*v,0.,1.)**.5
    px = (38.+4.*v)*fx
    pd = (39.+4.*v)*fx
    front = ((np.abs(X)<ax[:,None]) |
             (np.abs(np.abs(X)-cx[:,None])<cr[:,None]))
    side = ((np.abs(X)<ad[:,None]) | (np.abs(X)<cr[:,None]*1.2) |
            ((np.abs(X+56)<pd[:,None]) & (fx[:,None]>0.)))
    side |= (y[:,None]>948)&(X<25)&(X>-(y[:,None]-948)*1.86-18.)
    arm_y = [174,183,198,220,245,269,295,330,354,380,405,442,471,500,520,542,571,600]
    x = interp(arm_y,[77,89,96,102,108,119,133,149,158,165,175,189,199,208,212,218,220,219])
    d = interp(arm_y,[7,6,5,5,5,6,7,8,6,1,-2,-6,-10,-12,-13,-14,-15,-15])
    r = interp(arm_y,[5,20,33,39,36,32,27,23,20,25,26,21,17,14,19,22,16,5])
    rd = interp(arm_y,[5,19,35,41,38,34,29,24,21,28,29,22,18,15,21,24,19,6])
    views = dict(front=Picture(front,np.abs(np.abs(X)-x[:,None])<r[:,None]),
                 side=Picture(side,np.abs(X-d[:,None])<rd[:,None]),
                 back=Picture(front[:,::-1],np.abs(np.abs(X)-x[:,None])<r[:,None]))
    # Elliptical cross-sections sampled uniformly in height and angle.
    theta = np.linspace(0,2*np.pi,64,endpoint=False)[None,:]
    j = np.arange(178,501,3)[:,None]
    u = x[j]+r[j]*np.cos(theta)
    f = d[j]+rd[j]*np.sin(theta)
    inside = ((u/ax[j])**2+(f/ad[j])**2)<1.
    arm = np.stack(np.broadcast_arrays(u,f,j),axis=-1)[~inside]
    j = np.arange(225,304,2)[:,None]
    u = np.arange(0,76,2)[None,:]
    shell = -ad[j]*np.sqrt(np.maximum(0.,1.-(u/ax[j])**2))
    z = 1.-((u-37.)/px[j])**2
    f = np.where(z>0,np.minimum(shell,-56.-pd[j]*np.sqrt(z.clip(0.))),shell)
    chest = np.stack(np.broadcast_arrays(u,f,j),axis=-1).reshape(-1,3)
    return views, dict(arm=arm,chest=chest)


def score():
    views, truth = figure()
    proposals,_ = forms.describe(views,forms.flood_runs,{'mode':'humanoid'})
    parts = []
    for p in proposals:
        if p['name'] in ('torso','arm','chest'):
            parts.append(p)
            if p['name']=='chest':
                x,y,d = p['at']
                parts.append(dict(p,at=[-x,y,d],lean=-p.get('lean',0.)))
        if p['kind']=='hand':
            # Include the palm in case the estimated wrist begins above
            # the known wrist of the procedural character.
            for q in dk.hand(p):
                dk.raw_line(q)
                parts.append(q)
    result = {}
    for name,P in truth.items():
        # Trilinear interpolation in the field around the known boundary.
        b = dk.Box(P.min(0)-6.,P.max(0)+6.,2.)
        field,_ = dk.solid(range(len(parts)),parts,b)
        coords = P/b.h-b.lo
        cells = np.floor(coords).astype(int)
        delta = coords-cells
        distances = np.zeros(len(P))
        for corner in np.ndindex(2,2,2):
            weight = np.prod(np.where(corner,delta,1.-delta),axis=1)
            distances += weight*field[tuple((cells+corner).T)]
        result[name] = dict(samples=len(P),mean_mm=round(float(np.mean(np.abs(distances)))*1.8,4))
    return result


class LimbTests(unittest.TestCase):
    def test_geometry(self):
        for segment in ('arm','leg'):
            for form in ('soft','fit','strong'):
                p = dict(kind='limb',form=form,segment=segment,rows=True,
                         dots=[[22,0,12,0,10],[22,100,12,0,10]])
                U,V,E = limbs.sections(p,np.linspace(0,1,99))
                self.assertGreater(np.ptp(U),.08)
                self.assertGreater(np.ptp(V),.08)
                self.assertTrue(np.all(E>=2.))
                for value in (-1.,1.):
                    np.testing.assert_allclose(limbs.skew(value,U),value)
                    np.testing.assert_allclose(limbs.skew(value,V),value)
                grid = dk.Box([4,-13,0],[40,13,100],2.)
                field = dk.tube(p,grid)
                self.assertTrue(np.isfinite(field).all())
                self.assertTrue(np.all(field[9,6,3:-3]<0))
                opposite = dict(p,dots=[[-v[0],*v[1:]] for v in p['dots']])
                left = dk.tube(opposite,dk.Box([-40,-13,0],[-4,13,100],2.))
                np.testing.assert_allclose(field,left[::-1],atol=1.e-4)

    def test_bent_tube_zero_bulge_preserves_shape(self):
        p = dict(kind='tube',dots=[[0,0,10,2],[10,45,11,-3],[28,81,6,9]])
        grid = dk.Box([-18,-18,-10],[45,20,96],2.)
        baseline = dk.tube(p,grid)
        neutral = dk.tube(dict(p,kind='limb',bulge=0.),grid)
        self.assertTrue(np.isfinite(neutral).all())
        np.testing.assert_allclose(neutral,baseline,atol=1.e-4)
        fit = dk.tube(dict(p,kind='limb',form='strong'),grid)
        self.assertGreater(np.max(np.abs(fit-neutral)),.2)

    def test_procedural_body(self):
        measurements = score()
        # Reference values generated with --score on 0.3.2.
        for region,baseline in [('arm',3.2750),('chest',18.7623)]:
            self.assertGreater(measurements[region]['samples'],1000)
            self.assertLess(measurements[region]['mean_mm'],.75*baseline)

    def test_shallow_chest_uses_front_only(self):
        torso = dict(name='torso',group='body',kind='rings')
        parts = [torso]
        trunk = np.array([[180.,-80,80,-60,60],[400.,-70,70,-54,50],[515.,-90,90,-66,65]])
        near = -60.-5.*np.exp(-((np.arange(1001)-250)/60.)**2)
        forms.chest(parts,trunk,dict(neck=138),near,{},[])
        self.assertEqual(len(parts),1)
        self.assertIn('pectorals',torso)
        row = torso['pectorals'][0]
        x = np.array([-43.,0.,43.])
        front = limbs.pectorals(x,-60.,row,80.,60.,torso['pectorals'])
        self.assertAlmostEqual(front[0],front[2])
        self.assertGreater(front[0],front[1])
        np.testing.assert_allclose(limbs.pectorals(x,60.,row,80.,60.,torso['pectorals']),60.)
        P = np.array([[33.,-55.,row],[-33.,-55.,row],[33.,55.,row]])
        normals = np.array([[0.,-1.,0.],[0.,-1.,0.],[0.,1.,0.]])
        names,ids,*_ = recognition.classify(P,normals,np.zeros(3,int),parts,dict(mode='humanoid'))
        self.assertEqual(names[ids].tolist(),['chest','chest','torso'])

    def test_muscle_default_off_and_bounded(self):
        P = np.zeros((120,3))
        P[:,2] = np.linspace(200.,500.,len(P))
        N = np.broadcast_to([0.,-1.,0.],P.shape)
        args = (P,N,np.full(len(P),'torso'),{},lambda x:x,'humanoid',
                [dict(name='torso',rings=[[200.,-80,80,-60,60],[500.,-70,70,-54,50]])])
        np.testing.assert_allclose(recognition.sculpt(*args),0.)
        for height in (.9,1.65,2.1):
            relief = height*recognition.sculpt(*args,options=dict(muscle=1.,_height_m=height))
            self.assertGreater(np.max(relief),.5)
            self.assertLessEqual(np.max(np.abs(relief)),1.)

    def test_wrist_not_pulled_into_garment_hole(self):
        spans = [(0,29),(38,101),(175,191),(199,225)]
        self.assertEqual(autotrace.separate_arm(spans),[(0,101),(175,191),(199,225)])

    def test_leg_gap_low_contrast(self):
        y = np.arange(1001)[:,None]
        x = np.abs(np.arange(-260,261))
        body = (x<100) & (x>=(y-496)*.25)
        front = Picture(body,np.zeros_like(body))
        front.img[~body] = .53
        inner = np.zeros(1001)
        split = autotrace.recover_gap(front,555,inner)
        self.assertTrue(500<=split<=510)
        self.assertAlmostEqual(inner[595],25.,delta=1.)
        # No early split where the background is not consistent.
        front.img[::2,240:280] += .05
        self.assertEqual(autotrace.recover_gap(front,555,inner),555)

    def test_anatomy_controls(self):
        with tempfile.TemporaryDirectory() as folder:
            for args in [dict(form='bad'),dict(bulge=-.1),dict(muscle=1.1),
                         dict(chest='false'),dict(chest_gap=float('nan'))]:
                self.assertRaises(ValueError,recognition.config,folder,args)
        self.assertRaises(ValueError,limbs.loft,dict(dots=[[0,2,10],[0,1,8]]))
        self.assertRaises(ValueError,limbs.loft,dict(dots=[[0,0,10],[0,1,-8]]))

    def test_closed_pelvis(self):
        x = np.array([-46.,0.,46.])
        at_peak = limbs.seat(x,67.,425.,67.,[425.,520.,100.])
        self.assertAlmostEqual(at_peak[0],at_peak[2])
        self.assertGreater(at_peak[1],at_peak[0]+9.)
        np.testing.assert_allclose(limbs.seat(x,67.,520.,67.,[425.,520.,100.]),67.)
        np.testing.assert_allclose(limbs.seat(x,-67.,425.,67.,[425.,520.,100.]),-67.)

    def test_bend_rings_and_pelvis(self):
        joints = dict(hips=np.array([0.,0.,.9]))
        for side,sign in zip('LR',[1,-1]):
            for a,b,c,z,x in [('uarm','farm','hand',1.4,.3),('thigh','shin','foot',.9,.10)]:
                for i,name in enumerate((a,b,c)):
                    joints[name+side] = np.array([sign*x,0.,z-i*.35])
        index = {k:i for i,k in enumerate(joints)}
        P = np.array([[.3,0,1.05],[.1,0,.55],[0,.08,.9],[.19,.08,.9],[.3,0,1.35]])
        weights = np.zeros((len(P),len(index)))
        for i,k in enumerate(('uarmL','thighL','thighL','thighL','uarmL')):
            weights[i,index[k]] = 1.
        density = np.ones(len(P))
        limbs.bend_density(P,joints,density)
        limbs.bend_weights(P,joints,weights,index)
        self.assertTrue(np.all(weights>=0.))
        np.testing.assert_allclose(weights.sum(axis=1),1.)
        np.testing.assert_allclose(density[:2],.2)
        self.assertAlmostEqual(weights[0,index['farmL']],.5)
        self.assertAlmostEqual(weights[1,index['shinL']],.5)
        self.assertAlmostEqual(weights[2,index['hips']],.95)
        self.assertAlmostEqual(weights[3,index['hips']],.48)
        self.assertAlmostEqual(weights[4,index['uarmL']],1.)


if __name__=='__main__':
    if SCORE:
        print(json.dumps(score(),indent=2))
    else:
        unittest.main()
