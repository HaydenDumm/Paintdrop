"""AI exchange, guide boundaries and geometric invariants. Run with Blender's Python."""
from pathlib import Path
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'skills/game-ready-character/scripts')]
import dotsculpt
import direction as bridge
import brush
import contours
import limbs
import matte
import recognition


class Exchange(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        env = patch.dict(os.environ,{'DOTSCULPT_STYLE_SKILL':'','DOTSCULPT_STYLE_PROFILE':''})
        env.start()
        self.addCleanup(env.stop)
        self.folder = Path(scratch.name)
        self.work = self.folder/'work'
        self.art = self.folder/'front.png'
        self.art.write_bytes(b'v1')
        self.doc = self.folder/'dots.json'
        bridge.save(self.doc,dict(height=1.8,pictures=dict(front='front.png'),parts=[]))
        self.style = self.folder/'style-skill.md'
        self.response = self.folder/'guide.json'
        self.saved = self.folder/'assistant.json'
        self.profile = dict(form='soft',painterly=dict(width_mm=31,seed=42,quiet=['logo']))

    def prepare(self):
        bridge.brief(self.folder,self.work)
        doc = bridge.read(self.work/'assistant-template.json')
        if not doc['profile']:
            doc['profile'] = self.profile
        doc.update(recognition=dict(mode='humanoid',feet='bare',landmarks=dict(eye=[20,70,9,4]),
                                    regions=[dict(name='rim',mirror=True,front=[56,350,28,6])]),
                   notes=['Check the cuff'])
        bridge.save(self.response,doc)
        return doc

    def test_prose_requires_interpretation_and_pins(self):
        self.assertEqual(bridge.resolve(self.folder),({},None))
        self.style.write_text('Private colour recipes')
        with self.assertRaisesRegex(ValueError,'Prose'):
            bridge.resolve(self.folder)
        old = self.doc.read_bytes()
        self.prepare()
        self.assertNotIn('Private colour recipes',(self.work/'assistant.md').read_text(encoding='utf-8'))
        bridge.accept(self.folder,self.response)
        opts,report = bridge.resolve(self.folder)
        self.assertEqual(report['source'],'assistant-live')
        self.assertEqual(opts['form'],'soft')
        self.assertEqual(self.doc.read_bytes(),old)
        self.style.unlink()
        self.assertEqual(bridge.resolve(self.folder)[1]['source'],'assistant-pinned')
        self.style.write_text('Changed.')
        with self.assertRaisesRegex(ValueError,'style changed'):
            bridge.resolve(self.folder)

    def test_export_only_style_and_reuse(self):
        self.style.write_text('Painterly')
        self.prepare()
        bridge.accept(self.folder,self.response)
        out = self.folder/'style-profile.json'
        bridge.export_profile(self.folder,out)
        self.assertEqual(set(bridge.read(out)),{'schema','style_sha256','profile'})
        with self.assertRaisesRegex(ValueError,'already exists'):
            bridge.export_profile(self.folder,out)
        self.saved.unlink()
        self.assertEqual(bridge.resolve(self.folder)[0],self.profile)
        self.style.write_text('New revision')
        with self.assertRaisesRegex(ValueError,'stale'):
            bridge.resolve(self.folder)
        bridge.brief(self.folder,self.work)
        self.assertEqual(bridge.read(self.work/'assistant-template.json')['profile'],{})

    def test_embedded_skill(self):
        src = self.folder/'fine skill'
        src.mkdir()
        doc = json.dumps(dict(schema=1,profile=self.profile))
        (src/'SKILL.md').write_text('Prose\n```dotsculpt\n'+doc+'\n```\n')
        os.environ['DOTSCULPT_STYLE_SKILL'] = str(src)
        self.assertEqual(bridge.resolve(self.folder)[0],self.profile)
        self.assertFalse(self.saved.exists())
        (src/'references').mkdir()
        art = src/'references/style.md'
        art.write_text('Separate guide')
        self.assertEqual(bridge.style(self.folder)[0],art.resolve())

    def test_stale_and_explicit_replacement(self):
        self.prepare()
        bridge.accept(self.folder,self.response)
        first = self.saved.read_bytes()
        self.prepare()
        with self.assertRaisesRegex(ValueError,'--replace'):
            bridge.accept(self.folder,self.response)
        parts = self.folder/'parts'
        parts.mkdir()
        bridge.save(parts/'wing.json',dict(parts=[]))
        with self.assertRaisesRegex(ValueError,'changed'):
            bridge.accept(self.folder,self.response,True)
        self.assertTrue(bridge.resolve(self.folder)[1]['project_edited_after_guide'])
        self.assertEqual(self.saved.read_bytes(),first)
        self.prepare()
        bridge.accept(self.folder,self.response,True)
        self.art.write_bytes(b'v2')
        with self.assertRaisesRegex(ValueError,'references changed'):
            bridge.resolve(self.folder)

    def test_custom_regions_and_anchors_are_authoritative(self):
        self.prepare()
        bridge.accept(self.folder,self.response)
        defaults,_ = bridge.resolve(self.folder)
        bridge.save(self.folder/'recognition.json',dict(painterly=dict(seed=4),mode='parts'))
        opts = recognition.config(self.folder,{'mode':'humanoid'},defaults)
        self.assertEqual(opts['painterly'],dict(seed=4,quiet=['logo'],width_mm=31))
        self.assertEqual(opts['mode'],'humanoid')
        self.assertEqual(opts['feet'],'bare')
        self.assertEqual(opts['landmarks']['eye'],[20,70,9,4])

    def test_reject_malformed_or_executable_responses(self):
        base = self.prepare()
        for diff in [dict(schema=True),dict(shell='paint.py'),dict(profile=dict(form='B')),
                     dict(profile=dict(painterly=dict(seed=True))),
                     dict(profile=dict(painterly=dict(steps=17))),
                     dict(profile=dict(painterly=dict(width_mm=0))),
                     dict(profile=dict(relief_mm=90)),dict(profile=dict(materials={'hem':'tin'})),
                     dict(recognition=dict(masks={'front':'../no.png'})),
                     dict(recognition=dict(landmarks=dict(eye=[1,2,3,-2]))),
                     dict(recognition=dict(regions=[dict(name='x',front=[0,2,1,3],file='a')])),
                     dict(recognition=dict(sculpt=[dict(center=[0,0,0],radii=[4,5,6],mm=7)])),
                     dict(recognition=dict(paw_digits=20))]:
            bridge.save(self.response,dict(base,**diff))
            with self.subTest(diff=diff),self.assertRaises(ValueError):
                bridge.accept(self.folder,self.response)
            self.assertFalse(self.saved.exists())

    def test_launcher_scopes_skill(self):
        runner = dotsculpt.Runner(self.folder)
        seen = []
        runner.tool = lambda *a,**kw:seen.append((a,runner.style_env.copy()))
        runner.stage('brief','--style-skill',str(self.style))
        runner.stage('guide')
        self.assertEqual(seen[0],(('direction','brief'),{'DOTSCULPT_STYLE_SKILL':str(self.style)}))
        self.assertEqual(seen[1],(('direction','guide'),{}))



class Geometry(unittest.TestCase):
    def test_depth_disk_matches_direct_dilation(self):
        z = np.random.default_rng(321).normal(size=(87,94))
        want = np.maximum.reduce([np.roll(z,(x,y),(0,1)) for x in range(-5,6)
                                  for y in range(-5,6) if x*x+y*y<30])
        np.testing.assert_array_equal(matte.depth_disk(z),want)

    def test_symmetric_strokes_and_limits(self):
        p = np.array([[20.,30.,450.],[-20.,30.,450.],[20.,30.,450.],[50.,30.,450.]])
        side = np.array([[1,0,0],[-1,0,0],[1,0,0],[1,0,0]])
        labels = np.array(['torso','torso','shirt','torso'])
        stroke = dict(on=['torso'],center=[20,30,450],radii=[30,40,50],mirror=True,mm=5)
        report = {}
        q = contours.corrections(p,side,labels,[stroke]*2,1.5,report)
        np.testing.assert_allclose(q[:,0],[4,-4,0,0])
        self.assertEqual(report['sculpt']['affected'],[2,2])

    def test_automatic_shape_does_not_pull_bad_masks(self):
        from types import SimpleNamespace
        c = SimpleNamespace(mask=np.ones((1001,30),bool),Q=1.,x0=-15,y0=0)
        p = np.zeros((10,3))
        status = {}
        contours.refine(p,None,None,None,dict(front=c),dict(front=.42),status)
        self.assertFalse(status['front']['applied'])
        self.assertFalse(p.any())

    def test_occluded_side_join_uses_blended_hip(self):
        from types import SimpleNamespace
        cv = SimpleNamespace(mask=np.ones((1001,64),bool),Q=1.,x0=-32,y0=0)
        # Equal residuals near a change of ownership on the upper thigh
        # and well below the joint.
        p = np.array([[32.,-25.,490.],[35.,-25.,790.]])
        evidence = np.array([[5.,1.],[5.,1.]])
        tri = np.zeros((1001,64),int)
        with (patch.object(contours.sheetcheck,'render',return_value=(None,tri)),
              patch.object(contours,'sample',return_value=evidence)):
            contours.refine(p,None,np.array(['thigh','shin']),lambda f:f,
                            dict(side=cv),{}, {},seat=[450,532,100])
        self.assertLess(abs(p[0,1]+25.),.12)
        self.assertGreater(p[1,1]+25.,1.8)

    def test_heel_splay_and_toe_mirror(self):
        q = np.linspace(-1,1,121)
        args = [q*72.,29.,72.,980.,920.,999.]
        left = limbs.sole(q*22.,*args,1,[5,.68,3.2,.05])
        right = limbs.sole(-q*22.,*args,-1,[5,.68,3.2,.05])
        np.testing.assert_allclose(left[0],-right[0])
        for i in [1,2,3]:
            np.testing.assert_allclose(left[i],right[i])
        self.assertGreater(left[3][-1],left[3][0])
        self.assertGreater(left[0][-1],abs(left[0][0]))

    def test_no_bleed_through_hem(self):
        ids = np.array([0,1,2, 2,1,3])
        rgb = np.array([[.2,.1,.5],[.2,.1,.5],[.9,.7,.5],[.9,.7,.5]])
        split,changed = brush.hem_colors(rgb,ids,np.array([0,3]),np.array([1,1,0,0]))
        self.assertEqual(changed,2)
        np.testing.assert_array_equal(split,rgb[[0,0,0,3,3,3]])
        self.assertIsNone(brush.hem_colors(rgb,ids,np.array([0,3]),np.ones(4,int))[0])

    def test_paws(self):
        u = np.linspace(-.9,.9,200)
        for count in [2,3,4,5]:
            _,v,_ = limbs.pads(u,-.9,0.,count)
            # Count contiguous troughs so a flat pair of samples at the
            # centerline is counted exactly once.
            trough = v<-.85
            self.assertEqual(np.sum(trough[1:] & ~trough[:-1]),count-1)
        with self.assertRaises(ValueError):
            limbs.pads(u,-.8,-.1,6)

    def test_style_fields_reach_actual_marks(self):
        q = np.random.default_rng(122).normal(size=(1400,3))*.04
        for mode in ('flow','dabs'):
            a = brush.strokes(q,mode=mode,wide=.025,long=.11)
            b = brush.strokes(q,mode=mode,wide=.034,long=.09)
            self.assertGreater(float(np.mean(abs(a-b))),.01)


if __name__=='__main__':
    unittest.main()
