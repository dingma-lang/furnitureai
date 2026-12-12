import unittest
import numpy as np
import torch

from cache_g import CLASSES
from ceilings_g import limits,frame,explain,make_bundle,assignments
from policy_g import alternatives
from competition_g import gate


A=[.10,.10,.55,.55]
B=[.12,.11,.53,.53]


def fixture(boxes,rows):
    s=np.full((len(boxes),7),.001,np.float32)
    for i,spec in enumerate(rows):
        for c,value in spec.items():
            s[i,CLASSES.index(c)]=value
    z=np.log(s/(1-s))
    return dict(box=np.asarray(boxes),original=s,adapted=s,logits=z,adjusted=z,
                interior=np.ones(len(boxes),bool),adapted_recorded=(s.max(1),s.argmax(1)))


def policy(x):
    return alternatives(x['box'],x['adjusted'],x['adapted'],x['adapted_recorded'])


class Diagnostic(unittest.TestCase):
    def test_exclusive_failures(self):
        target=[dict(label='chair',norm=A)]
        for cause,box,p in [('geometry',[0,0,.05,.1],dict(chair=.35)),
                            ('confidence',B,dict(chair=.149,desk=.6)),
                            ('competition',B,dict(chair=.15,desk=.2)),
                            ('hit',B,dict(chair=.19))]:
            d=frame(target,make_bundle([fixture([box],[p])]),'adapted',.5)
            self.assertEqual(explain(d,0)['cause'],cause)
            self.assertEqual(len(d['assignment']['B']),int(cause in ('competition','hit')))

    def test_nms_and_conflict(self):
        t=[dict(label='chair',norm=A)]
        x=fixture([[.20,.10,.65,.55],A],[dict(chair=.8),dict(chair=.6)])
        y=frame(t,make_bundle([x]),'adapted',.75)
        self.assertEqual(explain(y,0)['cause'],'nms')
        self.assertEqual(explain(y,0)['blocking_queries'],[0])
        d=frame(t+[dict(label='chair',norm=B)],make_bundle([x]),'adapted',.5)
        self.assertEqual(len(d['hits']),1)
        self.assertEqual(len(d['assignment']['winner']),2)
        self.assertIn('assignment',[explain(d,i)['cause'] for i in range(2)])

    def test_duplicate_geometry_and_reserved_query(self):
        mask=np.array([[True,True],[True,False]])
        self.assertEqual(len(assignments({'C':mask},np.array([A,A]))['D']),1)
        d=assignments({'C':mask},np.array([A,B]),{0:0})
        self.assertEqual(len(d['C']),2)
        self.assertEqual(d['fixed_C'],{0:0})

    def test_original_bound(self):
        z=np.full((5,7),-10.,dtype=np.float32)
        z[:,:2]=[[1,0],[.99,0],[0,1],[0,1.01],[-9,-3]]
        ok=limits(z)
        self.assertEqual(ok[:,1].tolist(),[False,True,True,True,False])
        self.assertEqual(ok[:,0].tolist(),[True,True,True,False,False])
        self.assertFalse(torch.cuda.is_initialized())

    def test_active_and_low_score_protected(self):
        for scores,reason in [(dict(sofa=.24,chair=.22),'cross_label'),
                              (dict(sofa=.9,chair=.22),'margin'),
                              (dict(sofa=.17,chair=.14),None),
                              (dict(lamp=.5,chair=.46),None)]:
            a,b,c=policy(fixture([A],[scores]))
            self.assertEqual(a,b)
            self.assertEqual([v['reason'] for v in c],[] if reason is None else [reason])

    def test_suppressed_vote_and_limit(self):
        # The winner's box was suppressed by an active shifted proposal
        # with same-class IoU > .5 but cross-label IoU below .55.
        boxes=[]
        scores=[]
        for i in range(3):
            start=.05+.31*i
            boxes.extend([[start,.1,start+.2,.3],[start+.062,.1,start+.262,.3]])
            scores.extend([dict(sofa=.50),dict(sofa=.25,chair=.23)])
        a,b,c=policy(fixture(boxes,scores))
        self.assertEqual([r['reason'] for r in c],['added','added','cap'])
        self.assertEqual(len(b)-len(a),2)
        self.assertEqual(a,b[:3])
        self.assertEqual([r['q'] for r in b[3:]],[3601,3603])

    def test_three_groups_and_scoped_evidence(self):
        x={'11B':dict(detections=100),'12G':dict(detections=104),
           'groups':{i:dict(new={'chair':1}) for i in range(3)},'changes':dict(lost_objects=[]),
           'negative_scope':dict(new=0),'known_duplicate_risks':0}
        self.assertTrue(gate(x)['passed'])
        x['negative_scope']['new']=1
        self.assertFalse(gate(x)['passed'])
        x['negative_scope']['new']=0
        x['groups'].pop(2)
        self.assertFalse(gate(x)['passed'])
