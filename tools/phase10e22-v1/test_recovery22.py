"""Local CPU tests on the pinned parent, saved results and synthetic geometry."""
import unittest
from copy import deepcopy

from prepare22 import BASE, DEST, HERE, NEW, append, assemble, candidates, positives, preserve, read, sha
from replay22 import grid, nms, suppressor, trace


class Qualification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parent = read(BASE/'native-import.json')
        cls.doc,cls.summary = assemble(cls.parent)
        cls.rows = cls.doc['photos']

    def test_preserve(self):
        preserve(self.parent['photos'],self.rows)
        self.assertEqual(self.summary['total'],dict(boxes=210,photos=68,groups=65,masks=165))
        self.assertEqual(self.summary['added'],dict(boxes=17,photos=16,groups=15,masks=13))
        self.assertEqual(sum(len(p['prior_local_negative_evidence']) for p in self.rows),41)
        self.assertFalse(self.doc['active'] or self.doc['training_authorized'] or self.doc['proposals_included'])

    def test_locked(self):
        records = self.summary['decisions']
        self.assertEqual(sum(v['review']=='carry' for v in records),12)
        self.assertFalse(any(v['status']=='A' and (v['review']=='carry' or v['alias_of']) for v in records))
        self.assertEqual([v['id'] for v in records if v['status']=='existing'],['LVIS:1202542'])

    def test_native(self):
        for p,a in positives(self.rows):
            if a['disposition']==NEW:
                original, = [b for b in p['context'] if b['id']==a['id']]
                for k in ('native_annotation','native_sha256','native_category_id','box','source_file_sha256'):
                    self.assertEqual(a[k],original[k])
                self.assertFalse(a['human_reviewed'] or a['active'])

    def test_wardrobe(self):
        decisions = self.summary['decisions'][16:21]
        self.assertEqual([a['status'] for a in decisions],list('CCCCA'))
        self.assertTrue(all(a['alias_of']==decisions[-1]['id'] for a in decisions[:-1]))
        self.assertEqual(self.summary['categories']['cabinet']['boxes'],1)

    def test_guards(self):
        for which in ('blocked','hash','ignore','alias','active','duplicate'):
            p,a = deepcopy(candidates(self.parent['photos'])[20])
            v = deepcopy(self.summary['decisions'][20])
            if which=='blocked':
                p['blocked_group_overlap'] = True
            if which=='hash':
                a['native_annotation']['YMin'] = '0'
            if which=='ignore':
                a['native_ignored'] = True
            if which=='alias':
                v['alias_of'] = 'other'
            if which=='active':
                p['active'] = True
            if which=='duplicate':
                append(p,a,v)
            with self.subTest(which=which), self.assertRaises(ValueError):
                append(p,a,v)

    def test_private_digests(self):
        index = read(HERE/'manifest.json')
        self.assertEqual(read(DEST/'native-import.json'),self.doc)
        for name,digest in index['private_sha256'].items():
            self.assertEqual(sha(DEST/name),digest)


class Suppression(unittest.TestCase):
    def test_distinct_score_and_nms(self):
        target = [dict(label='desk',norm=[0,0,1,1])]
        raw = {0:dict(q=0,score=.5,label='desk',box=[0,0,.7,1]),
               1:dict(q=1,score=.11,label='desk',box=[0,0,.9,1])}
        kept = nms(raw.values())
        events = trace(0,raw,kept,grid(raw.values(),target),grid(kept,target))
        self.assertNotIn('0.15/0.75',events)
        self.assertTrue(events['0.10/0.75']['same_object_50'])

    def test_cap_class_and_ties(self):
        a = dict(q=2,score=.5,label='chair',box=[0,0,1,1])
        self.assertIsNone(suppressor(dict(a,q=3),[a],1))
        self.assertIsNone(suppressor(dict(a,q=1),[a]))
        self.assertIsNone(suppressor(dict(a,q=3,label='table'),[a]))
        self.assertIsNone(suppressor(dict(a,q=3,box=[0,0,.5,1]),[a]))
        self.assertEqual(suppressor(dict(a,q=3),[a]),a)

    def test_e21_replay(self):
        results = read(DEST/'coverage.json')['original']
        for v in read(HERE.parent/'phase10e21-v1/results.json')['objects']:
            a, = [a for a in results if a['id']=='LVIS:'+str(v['id'])]
            self.assertEqual(a['post'],v['grid'])
            self.assertEqual(a['assigned']['q'],v['assigned']['q'])
        desk, = [a for a in results if a['id']=='LVIS:156540']
        self.assertIsNone(desk['pre']['0.15/0.75'])
        e = desk['suppressions']['0.10/0.75']
        self.assertEqual((e['q'],e['by']),(1704,1956))

    def test_no_cross_state_pooling(self):
        results = read(DEST/'coverage.json')
        for model,n in [('original',209),('E5',200)]:
            rows = results[model]
            self.assertEqual(n,len({(a['photo'],a['id']) for a in rows}))
            new = [a for a in rows if a['new']]
            self.assertEqual(len(new),17)
            self.assertTrue(all(a['assigned']['iou']>=.5 for a in new))
