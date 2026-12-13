"""CPU regressions. No mining, detector calls, or held-out scoring."""
import unittest
from copy import deepcopy
import numpy as np
from audit_j import (DIR,OUT,OLD,read,sha,torch,support,geometric,secondary,source_mask,pool)
from close_j import validated,decision,eligibility,deduplicate


class Rules(unittest.TestCase):
    def test_geometry_is_not_mask_purity(self):
        self.assertTrue(geometric([0,0,.4,1],[0,0,1,1]))
        self.assertFalse(geometric([0,0,.5,1],[0,0,1,1]))
        m=np.zeros((4,8),bool)
        m[:,:2]=True
        s=support(m,[0,0,4,4],[8,4])
        self.assertEqual((s['purity'],s['coverage']),(.5,1))
        self.assertIsNone(support(None,[0,0,4,4],[8,4]))

    def test_wrong_partition_or_source_digest(self):
        with self.assertRaises(ValueError):
            pool([dict(role='diagnostic',image_id='x',context=[],targets=[],group='g')],{})
        with self.assertRaises(ValueError):
            source_mask(dict(dims=[40,40]),dict(id='x'),
                        dict(id='x',native_annotation={},native_sha256='changed'))

    def test_raw_or_pre_nms_alone_is_insufficient(self):
        box=[.1,.1,.9,.9]
        p=dict(dims=[10,10],targets=[dict(id='x',norm=box)],restricted=[],context=[],legacy=[])
        g=dict(label='chair',id='x',norm=box)
        a=dict(id='x',box=[1,1,9,9])
        mask=np.ones((10,10),bool)
        mask[[0,-1],:]=False
        mask[:,[0,-1]]=False
        raw=dict(valid=np.array([True]),winner=np.array([1]),unresolved=[False],partial=[False],
                 categories=np.array([[.1,.8,0,0,0,0,0]]),boxes=np.asarray([box]))
        pre=[dict(q=0,box=box,score=.8,label='chair')]
        def check(kept):
            return secondary(p,g,a,mask,[.3,.3,.6,.5],raw,pre,kept)
        self.assertFalse(check([])['supports'])
        self.assertTrue(check(pre)['supports'])
        p['restricted'].append(dict(reason='ignored or restricted native region',box_pixels=[1,1,9,9]))
        self.assertFalse(check(pre)['supports'])
        p['restricted'].clear()
        p['targets'].append(dict(id='y',norm=box))
        self.assertFalse(check(pre)['supports'])

    def test_secondary_cannot_erase_unsafe_cases(self):
        a=dict(legacy=None,hard_blocks=[],additional_blocks=[],dino=dict(supports=True))
        clear='unambiguous_same_chair_fragment'
        self.assertFalse(eligibility(dict(associations=[a]),clear))
        self.assertTrue(eligibility(dict(associations=[a]),'partial'))
        self.assertTrue(eligibility(dict(associations=[a,a]),clear))
        for x in [dict(hard_blocks=[k]) for k in
                  ('existing_rank','duplicate','partial_or_edge','prior_assignment','part_below_80pct')]+[
                      dict(legacy=dict(blockers=['whole_overlap'])),dict(dino=dict(supports=False))]:
            self.assertTrue(eligibility(dict(associations=[dict(a,**x)]),clear))

    def test_identity_and_source_minima(self):
        pairs=[dict(photo=i,group=i%3,part=10,instance=i,score=.5) for i in range(6)]
        self.assertFalse(deduplicate(pairs[:5])['passed'])
        self.assertFalse(deduplicate([dict(x,group=x['photo']%2) for x in pairs])['passed'])
        res=deduplicate(pairs+[dict(pairs[0],part=9)])
        self.assertTrue(res['passed'])
        self.assertEqual(res['instances'],6)
        self.assertEqual(res['pairs'][0]['part'],9)
        with self.assertRaises(ValueError):
            deduplicate(pairs+pairs[:1])


class FrozenRecords(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc=read(OUT/'audit.json')
        cls.obs=read(DIR/'observations.json')
        cls.rows=cls.doc['records']

    def test_receipts_report_history_and_storage(self):
        result,table=validated()
        self.assertEqual(table,(DIR/'associations.csv').read_bytes())
        self.assertEqual(dict(result,trace=sha(DIR/'associations.csv')),read(DIR/'qualification.json'))
        self.assertEqual(result['pool']['hard_survivors'],0)
        self.assertEqual(result['gate'],dict(passed=False,pairs=[],instances=0,groups=0))
        self.assertFalse(torch.cuda.is_initialized())

    def test_repeated_or_missing_candidate(self):
        doc=deepcopy(self.doc)
        doc['records'][-1]=doc['records'][0]
        with self.assertRaises(ValueError):
            decision(doc,self.obs)
        with self.assertRaises(ValueError):
            decision(self.doc,dict(self.obs,rows=self.obs['rows'][:-1]))

    def test_exact_legacy_rejections(self):
        old=read(OLD/'qualification.json')['rows']
        checked=[]
        for r in self.rows:
            for a in r['associations']:
                if not a['legacy']:
                    continue
                k=a['legacy']['number']
                checked.append(k)
                prev=old[k-1]
                self.assertEqual((r['photo'],r['group'],a['whole']['q'],r['query']),
                                 tuple(prev[s] for s in ('photo','group','whole','part')))
                self.assertEqual(a['legacy']['blockers'],prev['blockers'])
                self.assertTrue(a['hard_blocks'])
        self.assertCountEqual(checked,range(1,16))

    def test_independent_upper_bound(self):
        chairs=[r for r in self.rows if r['category']=='chair']
        self.assertEqual(len(chairs),27)
        masked=[a for r in chairs for a in r['associations'] if a['part']['mask']]
        self.assertEqual(len(masked),16)
        survivor,=[a for a in masked if a['part']['mask']['inside']*5>=4*a['part']['mask']['pixels']]
        self.assertEqual(survivor['whole']['q'],724)
        self.assertGreater(survivor['whole']['conflicts']['restricted'],0)
        self.assertFalse(survivor['dino']['supports'])
        self.assertEqual(sum(a['dino']['supports'] for a in masked),1)
        self.assertEqual(sum(len(r['associations']) for r in self.rows),53)
        self.assertEqual(sum(len(r['associations'])>1 for r in self.rows),1)
