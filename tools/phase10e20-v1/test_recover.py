import copy
import itertools
import unittest

import recover as m
from verify20 import duplicate


class Recovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.before = m.read(m.OUT/'native-import.json')['photos']
        cls.photos = m.read(m.DEST/'native-import.json')['photos']
        cls.docs = m.read(m.DEST/'evidence.json')
        cls.items = cls.docs['decisions']
        cls.sources = cls.docs['sources']
        cls.index = m.read(m.HERE/'manifest.json')
        cls.additions = [(p,a) for p,a in m.positives(cls.photos)
                         if a['disposition']=='qualified_source_positive_e20']

    def test_exact_dispositions(self):
        self.assertEqual(m.Counter(v['status'] for v in self.items),{'A':9,'B':27,'C':27})
        self.assertEqual(len(self.sources),44)
        self.assertEqual(len({v['id'] for v in self.items}),63)
        self.assertEqual({v['id'] for v in self.items if v['status']=='A'},
                         {a['id'] for p,a in self.additions})
        self.assertTrue(all(v['reason'] and not v['human_reviewed'] for v in self.items))

    def test_no_exposed_images(self):
        held = [v for v in self.items if v['cohort']=='inner_development']
        self.assertEqual(len(held),6)
        self.assertTrue(all(v['status']=='C' and v['cache'] is None for v in held))
        self.assertTrue({p['image_id'] for p in self.photos}.isdisjoint(v['image_id'] for v in held))

    def test_no_source_group_split(self):
        for left,right in itertools.combinations(self.photos,2):
            if set(left['known_groups']) & set(right['known_groups']):
                self.assertEqual(left['source_group'],right['source_group'])
        self.assertEqual(len({p['source_group'] for p,a in self.additions}),8)

    def test_preserve_and_fail_closed(self):
        m.preserve(self.before,self.photos)
        for key,value in [('active',True),('restricted',[{}]),('absent_labels_are_negatives',True)]:
            changed = [dict(self.photos[0],**{key:value}),*self.photos[1:]]
            with self.assertRaises(ValueError):
                m.preserve(self.before,changed)

    def test_mask_registration_and_original_binding(self):
        for p,a in self.additions:
            v, = [v for v in self.items if v['id']==a['id']]
            raw = a['native_annotation']
            self.assertEqual(m.canonical(raw),v['original_sha256'])
            self.assertEqual(m.canonical(raw['segmentation']),v['mask_sha256'])
            self.assertEqual(m.geometry_issues(a,p['photo']['width'],p['photo']['height']),[])
            self.assertFalse(v['prior_positive_hits'] or v['restricted_hits'] or v['prior_negative_hits'])

    def test_no_alias_or_restricted_override(self):
        p,a = self.additions[0]
        original, = [v for v in p['context'] if v['id']==a['id']]
        item, = [v for v in self.items if v['id']==a['id']]
        source = self.sources[p['image_id']]
        m.guard(item,source,original)
        for override in [{'matches':['collision']},{'known_protected':True},{'cohort':'inner_development'}]:
            with self.assertRaises(ValueError):
                m.guard(item,dict(source,**override),original)
        for override in [{'restricted_hits':[0]}, {'status':'B'},
                         {'context_overlap':[dict(id='LVIS:0',label='drawer',raster_intersection_over_smaller=.99)]}]:
            with self.assertRaises(ValueError):
                m.guard(dict(item,**override),source,original)
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            m.add(copy.deepcopy(p),original,item,source)

    def test_near_duplicates(self):
        self.assertEqual(duplicate({'phash63':'00'},{'phash63':'3f'}),'suspected_perceptual')
        self.assertEqual(duplicate({'sha256':'same'},{'sha256':'same'}),'exact')
        self.assertIsNone(duplicate({'dhash64':'0'},{'dhash64':'ff'}))

    def test_crowd_and_mismatch(self):
        raw = dict(segmentation=dict(counts=[1,2,3],size=[2,3]),area=2)
        self.assertEqual(m.mask(raw,(3,2)).tolist(),[[False,True,False],[True,False,False]])
        with self.assertRaises(ValueError):
            m.mask(dict(raw,area=3),(3,2))
        desk, = [v for v in self.items if v['id']=='LVIS:425606']
        self.assertEqual(desk['status'],'B')
        self.assertIn('crowd_area_mismatch',desk['flags'])

    def test_no_synthetic_confidence_or_negatives(self):
        summary = self.index['summary']
        self.assertEqual(summary['added']['total']['cached'],0)
        self.assertEqual(summary['negative_screen']['new_trusted_negatives'],0)
        self.assertEqual(summary['negative_screen']['existing_scoped_entries'],41)
        self.assertEqual(summary['prepared']['total']['complete_photos'],0)

    def test_no_replacement_and_no_activation(self):
        proposal = m.read(m.HERE/'disabled-proposal.json')
        self.assertFalse(proposal['enabled'] or proposal['training_authorized'] or self.index['active'])
        self.assertEqual(proposal['dataset_sha256'],m.sha(m.DEST/'native-import.json'))
        for path,digest in self.index['private_sha256'].items():
            self.assertEqual(m.sha(m.DEST/path),digest)
        with self.assertRaisesRegex(ValueError,'Refuse'):
            m.persist({}, {}, True)
