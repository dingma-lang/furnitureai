import unittest
import numpy as np
import torch
from panel import (HERE, CLASSES, identity, miss, mismatch, direction,
                   read, events, analyze)
from attribute import components,corrected,fragment_pressure,training_queries
from readiness11c import inventory


class FrozenAnalysis(unittest.TestCase):
    def test_identity_and_historical_replay(self):
        self.assertEqual(len(identity()['receipts']),87)
        analyze()
        r = read(HERE/'development.json')
        self.assertEqual(len(r['scored_mismatches']),25)
        self.assertEqual(len(r['misses']),16)
        self.assertEqual(len({x['group'] for x in r['photos']}),19)
        self.assertEqual(sum(x['new_unknown']-x['removed_unknown'] for x in r['photos']),10)

    def test_components(self):
        x = torch.zeros((1,528))
        x[0,[0,512,513,518,519,527]] = torch.tensor([.25,.125,-.5,.125,.125,-.25])
        terms = components(x,torch.ones(528,1))
        self.assertEqual(terms.tolist(),[[.25,-.5,.25,-.125]])
        z = torch.arange(7,dtype=torch.float32)[None,:]
        old = z.clone()
        self.assertTrue(torch.equal(corrected(z,terms,'descriptions'),z))
        self.assertTrue(torch.equal(old,z))
        self.assertTrue(torch.equal(corrected(z,terms)[:,2:],z[:,2:]))
        self.assertLessEqual(float(abs(corrected(z,terms*100)-z).max()),1)

    def test_bound_and_filtering(self):
        def probe(chair,sofa,other=-9):
            a = dict(boxes=np.array([[0,0,1,1]]),logits=np.array([[sofa,chair,other,-9,-9,-9,-9]]))
            return miss('chair',[0,0,1,1],a,a,[])
        self.assertEqual(probe(-3,-5)['bound'],'score_ceiling')
        self.assertEqual(probe(-1,2)['bound'],'competition_ceiling')
        self.assertEqual(probe(-1,-.5)['reason'],'chair_sofa')
        self.assertEqual(probe(-1,-3,0)['reason'],'other_competition')
        self.assertEqual(probe(-2,-3)['bound'],'possible_before_nms')
        self.assertEqual(probe(-1,-5)['reason'],'nms_or_cap')

    def test_unknown_and_ignore_are_not_fp(self):
        row = dict(image_id='synthetic',coverage=dict.fromkeys(CLASSES,False),
                   fp_coverage=dict.fromkeys(CLASSES,False),annotations=[])
        item = dict(label='chair',score=.15,box=[0,0,1,1])
        self.assertEqual(events(row,[item]),({},{},{(0,0,1,1)}))
        row['coverage']['chair'] = True
        row['annotations'].append(dict(item,ignore=True))
        self.assertEqual(events(row,[item]),({},{},set()))

    def test_mixed_gain_and_loss(self):
        self.assertEqual(direction(True,True),'mixed')
        self.assertEqual(direction(False,False),'unchanged')

    def test_fragment_heuristic_and_isolation(self):
        p = dict(label='chair',score=.5,box=[0,0,.3,.4],q=1,duplicate=False)
        g = [dict(label='chair',box=[0,0,1,1])]
        self.assertEqual(mismatch(p,g)['reason'],'fragment')
        self.assertEqual(mismatch(dict(p,duplicate=True),g)['reason'],'duplicate')
        with self.assertRaises(ValueError):
            fragment_pressure(dict(role='diagnostic'),[],None)
        with self.assertRaises(ValueError):
            training_queries(dict(positive=[dict(q=1)],negative={'1':'overlap'}),None)

    def test_no_automatic_followup(self):
        self.assertEqual(inventory(),read(HERE/'readiness.json'))
        pilot = read(HERE/'independent-pilot.json')
        self.assertEqual(sum(pilot['primary_scene_slots'].values()),30)
        self.assertEqual(pilot['proposed_caps']['photo_bodies_before_manifest_approval'],0)
        d = read(HERE/'phase11d-disabled.json')
        self.assertFalse(d['enabled'] or d['authorized'])
        self.assertEqual(d['arms'],1)
        self.assertEqual(d['limits']['detector_forwards'],0)
        self.assertEqual(d['initialization']['frozen_11b_sha256'],identity()['checkpoint'])
