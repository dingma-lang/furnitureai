import unittest
import numpy as np
from policy_f import window,select,merge,proposals,metric
from report_f import gate
from outcomes_f import summarize
from test_outcomes_f import row,target,detection,A,B


def raw(s):
    z=np.ones((len(s),7))*-5
    z[:,1]=-1
    return dict(scores=np.asarray(s),labels=np.ones(len(s),int),logits=z)


def proposal(q,box=A,score=.30,edge=False,label='chair'):
    return dict(q=3600+q,box=box,score=score,label=label,edge=edge)


class TestPolicy(unittest.TestCase):
    def test_windows(self):
        anchors=np.asarray([[.1,.1,.2,.25],[.11,.11,.2,.25],[.70,.7,.77,.8],[.68,.2,.8,.3]])
        views=select([800,600],anchors,raw([.12,.11,.10,.07]))
        self.assertEqual(len(views),3)
        self.assertEqual(views,select([800,600],anchors,raw([.12,.11,.10,.07])))
        for i,r in enumerate(views):
            a,b,c,d=r['crop']
            self.assertTrue(0<=a<c<=800 and 0<=b<d<=600)
            self.assertTrue(all(metric.iou(r['crop'],v['crop'])<.45 for v in views[:i]))
        self.assertIsNone(window([0,0,1,1],[640,480]))
        self.assertIsNone(window([.05,.1,.06,.11],[640,480]))

    def test_add_and_duplicate(self):
        pp,events=merge(np.array([A]),raw([.05]),[[proposal(1),proposal(2)]])
        self.assertEqual([e['action'] for e in events],['added','overlap'])
        self.assertEqual(len(pp),1)
        self.assertAlmostEqual(pp[0]['score'],.24)

    def test_boundary_and_conflict(self):
        for crop,action in [(proposal(0,edge=True),'boundary'),(proposal(0,score=.18),'discount'),
                            (proposal(0,B),'unsupported'),(proposal(0,label='bed'),'unsupported')]:
            pp,events=merge(np.array([A]),raw([.18]),[[crop]])
            self.assertEqual(events[0]['action'],action)
            self.assertEqual(pp[0]['q'],0)
        votes=proposals(np.array([A,B]),np.array([0.,15.]),np.array([True,False]),
                        np.array([[.10,.2],[.4,.5]]),[5,5,245,245],2)
        self.assertEqual(len(votes),1)
        self.assertTrue(votes[0]['edge'])
        self.assertEqual(votes[0]['q'],10800)

    def test_refine(self):
        b=[.065,.04,.46,.46]
        for s in (.21,.56):
            pp,ev=merge(np.array([A]),raw([s]),[[proposal(0,b)]])
            self.assertEqual(pp[0]['score'],s)
            self.assertEqual(pp[0]['q'],0)
            self.assertEqual(ev[0]['action'],'refined' if s==.21 else 'overlap')
            self.assertEqual(pp[0]['box']==A,s==.56)
        edge=[0,.05,.4,.45]
        pp,_=merge(np.array([edge]),raw([.2]),[[proposal(0)]])
        self.assertEqual(pp[0]['box'],edge)

    def test_gate(self):
        rows=[dict(row(str(i),[target(A)]),group=str(i)) for i in range(3)]
        a={str(i):[detection(0,[.05,.05,.33,.45])] for i in range(3)}
        b={str(i):[detection(0,A)] for i in range(3)}
        ps={'11B':a,'12F':b}
        report=summarize('train',rows,ps)
        report.update(registration=True,scoped=dict(new=0),crop=dict(edge_uses=0))
        self.assertTrue(gate(rows,ps,report)['passed'])
        rows[1]['group']='0'
        self.assertFalse(gate(rows,ps,report)['passed'])
