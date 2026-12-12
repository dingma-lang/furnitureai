"""Synthetic evaluation records only."""
import json
import unittest
from outcomes_f import summarize, CLASSES

A=[.05,.05,.45,.45]
B=[.6,.6,.65,.65]


def target(box,partial=False):
    return dict(label='chair',box=box,ignore=False,partial=partial)


def detection(q,box,score=.9,label='chair'):
    return dict(q=q,box=box,label=label,score=score)


def row(uid,targets,exposed=False):
    return dict(image_id=uid,group='abc123',annotations=targets,coverage=dict.fromkeys(CLASSES,True),
                fp_coverage={c:exposed and c=='chair' for c in CLASSES})


class Outcomes(unittest.TestCase):
    def test_partial(self):
        rows=[row('private',[target(A,True),target(B)])]
        h={'private':[detection(10,[.05,.05,.3,.45])]}
        j={'private':[detection(3600,A),detection(3601,B),detection(3602,[.05,.05,.2,.3]),
                      detection(3603,[.24,.05,.45,.45]),detection(3604,[.7,.7,.8,.8],.149)]}
        result=summarize('train',rows,{'11B':h,'12F':j})
        self.assertEqual(result['12F']['known_hits'],{'chair':2})
        self.assertEqual(result['12F']['unscored'],2)
        self.assertEqual(result['12F']['fragment_candidates'],1)
        self.assertEqual(result['12F']['duplicate_candidates'],1)
        self.assertEqual(result['changes']['retained_with_crop'],1)
        self.assertEqual(result['changes']['previously_partial_kept'],{'chair':1})
        self.assertEqual(result['changes']['new75'],{'chair':2})
        self.assertEqual(result['changes']['crop_recoveries'],1)
        self.assertEqual(result['sizes']['under_1pct']['new'],1)
        self.assertNotIn('precision',json.dumps(result))
        self.assertNotIn('fp',json.dumps(result))
        self.assertNotIn('private',json.dumps(result))

    def test_lost_and_gained_are_separate(self):
        rows=[row('one',[target(A,True)]),row('two',[target(B)])]
        h={'one':[detection(4,A)],'two':[]}
        j={'one':[],'two':[detection(5603,B)]}
        out=summarize('diagnostic',rows,dict(original=h,**{'11B':h,'12D':h,'12F':j}))
        self.assertEqual(out['changes']['partial_lost'],{'chair':1})
        self.assertEqual(out['groups']['abc123']['new'],{'chair':1})
        self.assertEqual(out['groups']['abc123']['lost'],{'chair':1})

    def test_exposed_scored_and_unscored(self):
        rows=[row(str(i),[target(A)],True) for i in range(61)]
        h={str(i):[detection(4,A,.95-i/100)] for i in range(61)}
        j={**h,'0':h['0']+[detection(4800,[.05,.05,.2,.2],.17),detection(5602,B,.45,'cabinet')]}
        out=summarize('exposed',rows,dict(original=h,**{'11B':h,'12D':h,'12F':j}))
        self.assertEqual(out['12F']['fp'],1)
        self.assertEqual(out['changes']['scored_fragments_added'],{'chair':1})
        self.assertEqual(out['changes']['unscored_added'],{'cabinet':1})
        self.assertEqual(out['12F']['matched']['42/61']['exact']['tp'],42)
        self.assertEqual(out['12F']['matched']['45/61']['exact']['tp'],45)
        self.assertEqual(out['12F']['unknown_at_cutoff'],1)
        json.dumps(out,allow_nan=False)

    def test_reject_scope_and_ids(self):
        for rows,arm in [([row('a',[],True)],{'a':[]}),([row('a',[])],{'b':[]})]:
            with self.assertRaises(ValueError):
                summarize('train',rows,{'11B':arm,'12F':arm})


if __name__=='__main__':
    unittest.main()
