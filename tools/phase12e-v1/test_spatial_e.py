import unittest
import numpy as np
from spatial_e import spatial, PLAN
from regression_e import weights,fit,predict,median,grouped_folds,gate,paired,metrics


class Neighbors(unittest.TestCase):
    def test_empty_and_self(self):
        boxes=[[0,0,1,1],[0,0,0,0]]
        x=spatial(boxes,[1,1],[0,1],[0,1])
        np.testing.assert_array_equal(x[:,:2],1)
        np.testing.assert_array_equal(x[:,2:],0)

    def test_raw_votes_include_low_and_competing(self):
        boxes=[[0,0,1,1],[0,0,.5,1],[0,0,1,.25]]
        x=spatial(boxes,[.2,.00001,.1],[1,1,2],[0])[0]
        self.assertAlmostEqual(x[3],.5)
        self.assertAlmostEqual(x[4],.25)
        self.assertAlmostEqual(x[11],.5)
        self.assertAlmostEqual(x[12],1)
        self.assertAlmostEqual(x[13],.125)
        self.assertAlmostEqual(x[14],.050005)
        self.assertAlmostEqual(x[6],.25)
        self.assertEqual(x[7],0.)
        np.testing.assert_array_equal(x,spatial(boxes,[.9,.00001,.1],[1,1,2],[0])[0])

    def test_duplicate_and_ties(self):
        boxes=[[0,0,1,1],[0,0,.5,1],[0,0,.51,1]]
        a=spatial(boxes,[.6,.3,.3],[1,1,1],[0])
        b=spatial(boxes[:2],[.6,.3],[1,1],[0])
        np.testing.assert_array_equal(a,b)
        self.assertEqual(a[0,5],.5)
        self.assertEqual(spatial(boxes,[.6,.3,.3],[1,0,0],[0])[0,1],1.)
        self.assertRaises(ValueError,spatial,boxes,[.6,.3,np.nan],[1,1,1],[0])


class Regression(unittest.TestCase):
    def test_balance(self):
        k=np.array([['a','p','1'],['a','p','1'],['a','p','2'],['b','b','3']])
        y=np.array([.4,.4,.5,.9])
        np.testing.assert_allclose(weights(k),[.125,.125,.25,.5])
        self.assertAlmostEqual(median(y,weights(k)),.7)
        m=metrics(y,np.ones(4),k)
        self.assertAlmostEqual(m['instance_mae'],.4)
        self.assertAlmostEqual(m['group_mae'],.325)
        self.assertIsNone(m['pearson'])

    def test_fixed_folds_and_training_only_scale(self):
        k=np.array([[str(i)] for i in range(16) for _ in range(i+1)])
        f=grouped_folds(k)
        np.testing.assert_array_equal(f[::-1],grouped_folds(k[::-1]))
        for g in range(16):
            self.assertEqual(len(set(f[k[:,0]==str(g)])),1)
        a=np.zeros((4,526))
        a[3,:]=90
        net=fit(a[:3],np.array([.45,.6,.75]),np.ones(3)/3)
        np.testing.assert_array_equal(net['center'],0)
        np.testing.assert_allclose(predict(a,net),.6)

    def test_dominance(self):
        groups=[dict(vs_constant=a,vs_individual=a) for a in (.2,-.01,-.02)]
        self.assertLess(paired(groups)['constant']['drop_one_min'],0)
        m={k:dict(group_mae=a,high=dict(mae=.1)) for k,a in
           [('constant',.15),('individual',.14),('spatial',.12)]}
        self.assertFalse(gate(m,paired(groups))['passed'])
        self.assertTrue(gate(m,paired([groups[0]]*3))['passed'])
        m['spatial']['high']['mae']=.12
        self.assertFalse(gate(m,paired([groups[0]]*3))['passed'])
