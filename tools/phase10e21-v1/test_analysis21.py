import unittest

import torch
from analyze21 import grid, reason, assign, nms, CLASSES


class AnalysisTests(unittest.TestCase):
    def test_two_lamps_cannot_share_detection(self):
        targets=[dict(norm=[0,0,.35,.8],label='lamp'),dict(norm=[.05,0,.4,.8],label='lamp')]
        predictions=[dict(q=1,box=[0,0,.35,.8],label='lamp',score=.15)]
        self.assertEqual(grid(predictions,targets)['0.15/0.50'],{0:1})
        self.assertEqual(grid(predictions,targets)['0.30/0.50'],{})

    def test_low_scoring_better_box_suppressed(self):
        gt=[dict(norm=[0,0,1,1],label='desk')]
        candidates=[dict(q=1,box=[0,0,.74,1],label='desk',score=.52),
                    dict(q=2,box=[0,0,.80,1],label='desk',score=.11),
                    dict(q=3,box=[0,0,.80,1],label='table',score=.55)]
        self.assertEqual(grid(candidates,gt)['0.10/0.75'],{0:2})
        final=grid(nms(candidates),gt)
        self.assertEqual(final['0.10/0.75'],{})
        self.assertEqual(final['0.15/0.50'],{0:1})

    def test_all_cause_codes(self):
        self.assertEqual(reason(0,True,True,True,True),'hit')
        for i,letter in enumerate('ACBDE'):
            self.assertEqual(reason(None,*[j<i for j in range(4)]),letter)

    def test_assignment_with_padding_and_unique_queries(self):
        targets=[dict(norm=[.1,.1,.3,.3],label='lamp'),dict(norm=[.6,.1,.8,.3],label='lamp')]
        boxes=torch.tensor([[.70,.10,.20,.10],[.20,.10,.20,.10]])
        self.assertEqual(assign(torch.zeros(2,len(CLASSES)),boxes,targets,[640,320]),{0:1,1:0})
