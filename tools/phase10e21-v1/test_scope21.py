import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import numpy as np
import capture21 as cap


class ScopeTests(unittest.TestCase):
    def test_budget(self):
        for i,n in enumerate(cap.SCOPE):
            cap.admit(i,i,i,n)
        for args in [(8,8,8,110593),(0,1,0,110593),(0,0,0,306822),(1,1,0,139503)]:
            with self.assertRaises(ValueError):
                cap.admit(*args)

    def test_exact_partition(self):
        rows=cap.inputs()
        self.assertEqual(len(rows),8)
        self.assertEqual(sum(len(r['targets']) for r in rows),9)
        self.assertEqual({t['label'] for r in rows for t in r['targets']},{'desk','lamp'})
        self.assertTrue(all(set(r['coverage'].values())=={'unknown'} for r in rows))

    def test_projection_and_atomicity(self):
        out=SimpleNamespace(logits=torch.zeros(1,3600,7),
            pred_boxes=torch.tensor([.5,.5,.5,.5]).repeat(1,3600,1))
        data=cap.arrays(out,[640,320])
        np.testing.assert_array_equal(data['raw_pixels'][0],[160,160,480,480])
        np.testing.assert_array_equal(data['normalized_clipped'][0],[.25,.5,.75,1])
        np.testing.assert_array_equal(data['scores'][0],[.5]*7)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'fixture.npz'
            cap.store(path,data)
            with self.assertRaises(FileExistsError):
                cap.store(path,data)
        out.logits[0,0,0]=float('nan')
        with self.assertRaisesRegex(ValueError,'Nonfinite'):
            cap.arrays(out,[640,480])
