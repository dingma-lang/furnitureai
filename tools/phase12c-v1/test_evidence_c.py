import unittest
import numpy as np
import torch
from evidence_c import DIR,OUT,evidence,guard,summary,passed,read,load_real,inspect
from close_c import report


class Rules(unittest.TestCase):
    def test_directions(self):
        self.assertEqual(evidence('chair','chair','sofa',.5,-.1),'wrong')
        self.assertEqual(evidence('sofa',None,'chair',.1,-.1),'wrong')
        self.assertIsNone(evidence('chair','sofa','chair',-.1,.1))
        self.assertIsNone(evidence('sofa','chair',None,-.1,-.4))

    def test_erosion(self):
        self.assertEqual(evidence('sofa','sofa','sofa',1,.75),'eroded')
        self.assertEqual(evidence('sofa','sofa','sofa',.26,.23),'eroded')
        self.assertIsNone(evidence('sofa','sofa','sofa',1,.80))
        self.assertIsNone(evidence('sofa','sofa','sofa',.1,.12))
        self.assertIsNone(evidence('chair','chair','chair',1,.1))

    def test_independent_support(self):
        def gate(a,b):
            return passed(dict(chair=dict(informative=[10,8,a]),sofa=dict(informative=[12,5,b])))
        self.assertFalse(gate(2,5))
        self.assertFalse(gate(6,2))
        self.assertTrue(gate(3,3))
        with self.assertRaisesRegex(ValueError,'Diagnostic'):
            summary([dict(role='diagnostic')])

    def test_protected_seat(self):
        g=dict(label='sofa',id='s')
        p=dict(dims=[100,100],targets=[g],restricted=[],context=[])
        mask=dict(positive=[],rank=[],competition=[],negative={})
        def reason(x=0):
            return guard(p,g,np.array([0.,0.,1.,1.]),np.array([.9,x]),mask,4)
        self.assertIsNone(reason())
        self.assertEqual(reason(.25),'multiple_targets')
        p['restricted']=[dict(box_pixels=[99,99,101,101])]
        self.assertEqual(reason(),'restricted')
        p['restricted']=[]
        p['context']=[dict(id='b',native_label='bar stool',box=[20,20,30,30],
                           native_ignored=False,uncertain_part=False)]
        self.assertEqual(reason(),'other_seating_or_ignored')
        mask['positive']=[dict(q=4)]
        self.assertEqual(reason(),'positive')


class PrivateReplay(unittest.TestCase):
    def test_training_only(self):
        torch.set_num_threads(1)
        saved=read(OUT/'evidence.json')
        self.assertEqual(len(saved['records']),55)
        for (p,z,x,y,b,t,err),record in zip(load_real(),saved['records'],strict=True):
            self.assertEqual(inspect(p,z,y,b,t),record)
            self.assertFalse(x.requires_grad)
            self.assertFalse(torch.cuda.is_initialized())

    def test_decision(self):
        results=report()
        self.assertEqual(results,read(DIR/'results.json'))
        self.assertEqual(results['summary']['chair']['informative'],[1,1,1])
        self.assertEqual(results['summary']['sofa']['informative'],[0,0,0])
        selected=[v for v in results['cases'] if v['selected']]
        self.assertEqual(len(selected),1)
        self.assertLess(selected[0]['best_possible_margin'],0)
        self.assertEqual(results['original_retained_sofa']['retained'],25)


if __name__=='__main__':
    unittest.main()
