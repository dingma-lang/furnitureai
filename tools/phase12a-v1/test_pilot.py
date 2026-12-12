"""CPU tests. Never generates another scene or invokes a detector."""
import unittest
import numpy as np
import torch
from binding import PLAN,OUT,read,sha,HERE,historical
from evidence12 import gate,eligible,CACHE,truth,examine,sample,anchor
from quality import rooms,split_check
from checks import overlap,footprints
from render import Builder,bbox,spec,used
from mixed import weights,corrected,prepare,scene_term


class Pilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=rooms()
        cls.train=read(OUT/'qualification.json')['records']['11B']

    def test_geometry_and_registrations(self):
        for i,r in enumerate(self.rows):
            self.assertEqual(footprints(Builder(spec(i))),[])
            for a in r['objects']:
                if 'solo_pixels' in a:
                    self.assertEqual(a['registration_edge_pixels'],0)
                    self.assertGreaterEqual(a['solo_pixels'],a['in_frame_pixels'])
                    self.assertGreater(a['visible_pixels'],0)
        self.assertEqual(sum(len(truth(r)['annotations']) for r in self.rows),172)

    def test_intersections(self):
        p=np.array([[0,0],[2,0],[2,2],[0,2]])
        self.assertTrue(overlap(p,p+1))
        self.assertFalse(overlap(p,p+3))

    def test_edge_box(self):
        x=np.zeros((3,4),bool)
        self.assertIsNone(bbox(x))
        x[2,3]=True
        self.assertEqual(bbox(x),[3,2,4,3])

    def test_isolation(self):
        with self.assertRaises(ValueError):
            split_check(self.rows[:-1]+[self.rows[0]])
        with self.assertRaises(ValueError):
            eligible(self.train[:-1]+[dict(self.train[-1],role='diagnostic')])
        with self.assertRaises(ValueError):
            scene_term(None,dict(role='diagnostic',i=27))
        with self.assertRaises(ValueError):
            truth(dict(self.rows[0],complete_visible={}))

    def test_fragment_gate(self):
        a=dict(occluded_pixels=0,truncated=False)
        p=dict(inside=.8,dominant=.6,gap=.15,other=False,assigned=False,q=3)
        match=dict(iou=.75,q=4)
        self.assertFalse(gate(a,match,p))
        for changed in [dict(inside=.79),dict(dominant=.59),dict(gap=.25),dict(q=4),dict(other=True),dict(assigned=True)]:
            self.assertTrue(gate(a,match,dict(p,**changed)))
        self.assertTrue(gate(dict(a,occluded_pixels=1),match,p))
        self.assertTrue(gate(dict(a,truncated=True),match,p))
        self.assertTrue(gate(a,None,p))
        self.assertTrue(gate(a,dict(match,iou=.749),p))

    def test_training_closed(self):
        self.assertFalse(eligible(self.train))
        with self.assertRaisesRegex(ValueError,'Insufficient'):
            prepare([],[])
        self.assertEqual(read(OUT/'decision.json')['updates'],0)
        self.assertFalse(list(OUT.rglob('*.pt')))

    def test_weight_budget(self):
        a=weights(['A','B','A'],PLAN['real_weight'])
        b=weights(['C','C','D','D','D'],PLAN['synthetic_weight'])
        self.assertAlmostEqual(a[1],a[0]+a[2])
        self.assertAlmostEqual(sum(a)+sum(b),1.)
        self.assertLessEqual(sum(b),.25)

    def test_fixture_equivalence_and_bound(self):
        from chair_b import Chair
        rng=torch.Generator().manual_seed(5)
        z=torch.randn(15,7,generator=rng)
        x=torch.randn(15,528,generator=rng)
        n=Chair().requires_grad_(False)
        n.w.copy_(torch.randn(528,1,generator=rng)*.05)
        self.assertTrue(torch.equal(corrected(z,x,n.w,torch.zeros(512,1)),n(z,x)))
        y=corrected(z,x,n.w,torch.ones(512,1)*100)
        self.assertTrue(torch.equal(y[:,[0,2,3,4,5,6]],z[:,[0,2,3,4,5,6]]))
        self.assertTrue((y-z).abs().max()<=1.)

    def test_query_replay(self):
        adapter=anchor()
        self.assertFalse(any(t.requires_grad for t in adapter.parameters()))
        diagnostic=read(OUT/'diagnostic-queries.json')['11B']
        for i,r in enumerate(self.rows):
            z,x,y,boxes=sample(i,adapter)
            self.assertTrue(torch.equal(corrected(z,x,adapter.w,torch.zeros(512,1)),y))
            self.assertEqual(examine(r,y,boxes)[0],(self.train+diagnostic)[i])

    def test_budget(self):
        info=read(CACHE/'exit.json')
        self.assertEqual((info['forwards'],info['completed'],info['updates']),(32,32,0))
        self.assertLess(info['allocated'],PLAN['max_vram'])
        self.assertLess(info['seconds'],PLAN['max_seconds'])
        self.assertLess(used(),PLAN['max_bytes'])
        self.assertLess(read(OUT/'render.json')['seconds'],3600)
        self.assertEqual(len(list(CACHE.glob('intent-*.json'))),32)

    def test_pin_preservation(self):
        self.assertEqual(historical(),read(OUT/'preflight.json')['history'])
        self.assertEqual(sha(HERE/'experiment.json'),read(OUT/'preflight.json')['experiment'])
