"""Standalone numerical Sculpt Review checks. Run with Python and NumPy."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'paintdrop'))
import brush28
sys.path.pop(0)


def grid(n=21):
    x,y = np.indices((n,n)).reshape(2,-1) - n//2
    v = np.column_stack((x,y,np.zeros_like(x))).astype('f')
    ids = np.arange(n*n).reshape(n,n)
    edges = np.column_stack((np.r_[ids[:-1].ravel(), ids[:,:-1].ravel()],
                             np.r_[ids[1:].ravel(), ids[:,1:].ravel()]))
    return v,edges


move = dict(op='move', center=[0,0,0], radius=5, offset=[0,0,.5])


class BrushTests(unittest.TestCase):
    def test_batch(self):
        v,e = grid()
        saved = v.copy()
        steps = [dict(move, lock='xy', offset=[.25,.2,.5]),
                 dict(move, center=[0,0,.5], strength=.5)]
        v.flags.writeable = False
        after, report = brush28.solve(v, e, steps)
        np.testing.assert_array_equal(v, saved)
        np.testing.assert_array_equal(v[:,:2], after[:,:2])
        self.assertEqual(after.dtype, v.dtype)
        self.assertEqual(after[len(v)//2,2], .75)
        self.assertEqual(report['max_delta'], .75)
        self.assertEqual(report['changed'], 41)
        json.dumps([report, brush28.schema()], allow_nan=False)

    def test_disconnected_and_crease(self):
        v,e = grid()
        count = len(v)
        v = np.vstack((v, v + [0,0,.001]))
        # The two surfaces are joined only at the far end. A radius check
        # in 3D alone would move both sides of this folded sheet.
        edges = np.vstack((e, e+count, [0,count]))
        after, _ = brush28.solve(v, edges, [move])
        np.testing.assert_array_equal(v[count:], after[count:])
        self.assertGreater(np.max(after[:count,2]), .4)
        # Even an explicit sample on the other shell cannot paint both.
        stroke = dict(op='stroke', radius=5, points=[[0,0,0],[1,0,.001]],offset=[0,0,.5])
        with self.assertRaisesRegex(ValueError,'disconnected'):
            brush28.solve(v, edges, [stroke])
        # Same number of vertices and edges, changed adjacency.
        edges[-1] = [count//2, count+count//2]
        after, _ = brush28.solve(v, edges, [move])
        self.assertGreater(np.max(after[count:,2]), .4)

    def test_off_grid_radius(self):
        v,e = grid()
        center = [.4,0,0]
        after,_ = brush28.solve(v,e,[dict(move,center=center,radius=2.2)])
        outside = np.linalg.norm(v-center,axis=1) >= 2.2
        np.testing.assert_array_equal(v[outside],after[outside])

    def test_protection_is_barrier(self):
        v,e = grid()
        after, _ = brush28.solve(v, e, [move], v[:,0] == -1)
        np.testing.assert_array_equal(v[v[:,0]<0], after[v[:,0]<0])
        self.assertGreater(np.max(after[v[:,0]>0,2]), .1)
        with self.assertRaises(ValueError):
            brush28.solve(v, e, [move], v[:,0] == 0)

    def test_stroke_no_buildup(self):
        v,e = grid()
        stroke = dict(op='stroke', points=[[i,0,0] for i in (-1,0,0,1)],
                      radius=5, offset=[0,0,.5], falloff=[[0,1],[.2,.6],[1,0]])
        after, _ = brush28.solve(v, e, [stroke])
        self.assertEqual(after[v[:,1]==0,2].max(), .5)
        self.assertAlmostEqual(after[len(v)//2 + 1,2], .3)
        for style, expected in [('linear', .4), ('sharp', .32)]:
            after, _ = brush28.solve(v, e, [dict(stroke,falloff=style)])
            self.assertAlmostEqual(after[len(v)//2 + 1,2], expected)

    def test_contour_views_preserve_depth(self):
        v,e = grid()
        for view, axis, sign in [('front',0,1), ('back',0,-1), ('left',1,-1), ('right',1,1)]:
            step = dict(op='contour', radius=4, view=view, frame=[-1,-1,1,1],
                        anchors=[[0,0,0]], targets=[[.625,.375]])
            after,_ = brush28.solve(v,e,[step])
            self.assertEqual(after[len(v)//2,axis], .25*sign)
            self.assertEqual(after[len(v)//2,2], .25)
            np.testing.assert_array_equal(after[:,1-axis], v[:,1-axis])

    def test_two_pins(self):
        v,e = grid()
        step = dict(op='contour', radius=6, view='front', frame=[-5,-5,5,5],
                    anchors=[[-1,0,0],[1,0,0]], targets=[[.4,.48],[.6,.52]])
        after,_ = brush28.solve(v,e,[step])
        self.assertAlmostEqual(after[len(v)//2-21,2], .2)
        self.assertAlmostEqual(after[len(v)//2+21,2], -.2)
        self.assertAlmostEqual(after[len(v)//2,2], 0.)

    def test_profile_scale_and_origin(self):
        v,e = grid()
        step = dict(op='profile', center=[0,0,0], axis='y', radius=5,
                    profile=[[-1,1],[0,1.2],[1,1]], origin=[-3,0,0])
        after,_ = brush28.solve(v,e,[step])
        np.testing.assert_array_equal(v[:,1:], after[:,1:])
        self.assertAlmostEqual(after[len(v)//2,0], .6)
        self.assertAlmostEqual(after[len(v)//2+1,0], 3*.16*.896)

    def test_safety_limit_and_failure_atomicity(self):
        v,e = grid()
        saved = v.copy()
        step = dict(move,offset=[0,0,1],falloff=[[0,1],[.1,0],[1,0]])
        after, report = brush28.solve(v,e,[step,step])
        self.assertAlmostEqual(after[:,2].max(), .45)
        self.assertLess(report['safety_scale'], 1.)
        for bad in (dict(move,unknown=True), dict(move,strength=float('nan')),
                    dict(move,offset=[0,0,3]), dict(move,radius=0),
                    dict(move,falloff=[[0,1],[1,.6]]), dict(move,center=[25,30,0]),
                    dict(move,lock='q'), dict(move,op='profile')):
            with self.assertRaises(ValueError):
                brush28.solve(v,e,[move,bad])
            np.testing.assert_array_equal(v, saved)


if __name__ == '__main__':
    # Blender passes its own command line through to Python.
    outcome = unittest.main(argv=[__file__], exit=False)
    if not outcome.result.wasSuccessful():
        raise AssertionError('Sculpt brush checks failed')
