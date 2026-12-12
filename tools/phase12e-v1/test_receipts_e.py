"""Read-only audit of the single recorded assessment. No repeated CV or held-out scoring."""
import unittest
import numpy as np
from dataset_e import HERE,OUT,read,sha,load,budget
from regression_e import grouped_folds,summarize,paired,gate,ARMS
from verify_e import verify,PRIVATE,D


class Receipts(unittest.TestCase):
    def test_preservation(self):
        s=read(HERE/'assessment.json')
        self.assertEqual(verify(),s['preflight']['verified'])
        old=read(D/'results.json')['quality']['diagnostic']['data']
        self.assertEqual([old[k] for k in ('instances','groups','selected')],[9,6,76])
        self.assertEqual(set(p.name for p in OUT.iterdir()),
                         {'cv-intent.json','preflight.json','context.npz','oof.json'})
        self.assertLess(budget(),256*2**20)

    def test_receipts_and_decision(self):
        s=read(HERE/'assessment.json')
        intent=read(OUT/'cv-intent.json')
        self.assertEqual(s['intent'],sha(OUT/'cv-intent.json'))
        self.assertEqual(s['pins'],intent['pins'])
        self.assertEqual(intent['preflight'],sha(OUT/'preflight.json'))
        self.assertEqual(s['preflight'],read(OUT/'preflight.json'))
        for k,v in intent['pins'].items():
            self.assertEqual(sha(HERE/k),v)
        self.assertEqual(s['oof'],sha(OUT/'oof.json'))
        oof=read(OUT/'oof.json')
        x,y,keys=load()
        self.assertEqual(x.shape,(164,542))
        self.assertEqual(oof['keys'],keys.tolist())
        self.assertEqual(oof['y'],y.tolist())
        p={k:np.asarray(oof[k]) for k in ARMS}
        f=grouped_folds(keys)
        for info in s['folds']:
            test=f==info['fold']
            self.assertEqual(sorted(set(keys[test,0])),info['groups'])
            self.assertEqual(len(info['groups']),4)
            self.assertEqual(test.sum(),info['test'])
            for col in range(3):
                self.assertFalse(set(keys[test,col])&set(keys[~test,col]))
            np.testing.assert_array_equal(p['constant'][test],info['constant'])
            # Confirm that neither side of each training-only weighted median exceeds half the mass.
            from regression_e import weights
            w=weights(keys[~test])
            for subset in (y[~test]<info['constant'],y[~test]>info['constant']):
                self.assertLessEqual(w[subset].sum(),.5+1e-12)
        m,groups=summarize(y,p,keys,f)
        self.assertEqual(m,s['measures'])
        self.assertEqual(groups,s['groups'])
        uncertainty=paired(groups)
        self.assertEqual(uncertainty,s['paired'])
        self.assertEqual(gate(m,uncertainty),s['gate'])
        self.assertFalse(s['gate']['passed'])

    def test_independent_group_reduction(self):
        s=read(HERE/'assessment.json')
        oof=read(OUT/'oof.json')
        for arm in ARMS:
            groups={}
            for key,y,val in zip(oof['keys'],oof['y'],oof[arm],strict=True):
                groups.setdefault(key[0],{}).setdefault(tuple(key[1:3]),[]).append(abs(y-val))
            values=[np.mean([np.mean(errors) for errors in ids.values()]) for ids in groups.values()]
            self.assertAlmostEqual(np.mean(values),s['measures'][arm]['group_mae'])
