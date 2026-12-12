"""CPU-only checks for the frozen Phase 11E screen and negative controls."""
import unittest
from unittest.mock import patch
import discover
from pool import select, source
from screen import (HERE,OUT,RASTER_HASH,bins,crosswalk,checked_rows,discovery,eligible_partition,
                    features,issues,ledger,measure,preservation,read,sha)


class Screen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=checked_rows()
        cls.aliases=crosswalk(cls.rows)
        cls.summary=read(HERE/'screening.json')
        cls.stats,cls.queue=measure(cls.rows,cls.aliases)
        cls.r=next(r for r in cls.rows if r['id']==cls.queue[0]['id'])
        cls.a=cls.queue[0]['target']

    def test_repeat_selection_frozen_indexes(self):
        self.assertEqual(select(),{r['id']:r['source'] for r in self.rows})

    def test_receipts(self):
        log=discovery()
        self.assertEqual(log,self.summary['discovery'])
        self.assertEqual(log['body_bytes'],79903)
        self.assertEqual([r['file'] for r in log['requests'] if r['bytes']],['download_v7.html','classes.txt'])
        self.assertFalse(log['native_masks']['Chair']['present'])
        self.assertTrue(log['native_masks']['Couch']['present'])

    def test_network_closed(self):
        with patch.object(discover.http.client,'HTTPSConnection',side_effect=AssertionError):
            for url in ['https://www.flickr.com/photos','http://storage.googleapis.com/x',discover.DOC,
                        'https://storage.googleapis.com/openimages/v5/train-masks/train-masks-0.zip']:
                with self.assertRaises(ValueError):
                    discover.fetch(url,1000,name='forbidden')

    def test_alias_keys(self):
        for u in ['http://farm4.staticflickr.com/3/987_abc.jpg','https://live.staticflickr.com/5/987_def.jpg']:
            self.assertEqual(source(u),'flickr-photo:987')
        self.assertIsNone(source('https://elsewhere/3/987_abc.jpg'))

    def test_external_splits(self):
        self.assertEqual(len(self.aliases),3)
        self.assertEqual(sum(eligible_partition(r,self.aliases) for r in self.rows),659)
        self.assertFalse(eligible_partition(dict(self.r,lvis_split='val'),{}))
        self.assertFalse(eligible_partition(self.r,{self.r['source']:[]}))
        self.assertFalse(set(self.aliases)&{x['source'] for x in self.queue})

    def test_malformed_or_ambiguous(self):
        self.assertFalse(issues(self.r,self.a))
        for edit in [dict(crowd=True),dict(ignore=True),dict(label='stool'),dict(polygon_count=0),
                     dict(area=float('nan')),dict(extent=[0,0,1,2]),dict(xywh=[1,1,-2,3])]:
            self.assertTrue(issues(self.r,dict(self.a,**edit)))
        self.assertIn('negative_conflict',issues(dict(self.r,negative=[19]),self.a))

    def test_border_small(self):
        for expected,x,w in [('edge',1,90),('small',10,35)]:
            a=dict(self.a,xywh=[x,10,w,100],extent=[x,10,x+w,110],area=2100)
            self.assertIn(expected,issues(self.r,a))

    def test_protected_alias_and_partial_label(self):
        f=features(self.r,self.a)
        self.assertTrue(f['other_publisher_seat_overlap'])
        self.assertEqual(bins(self.a,dict(f,target_nonexhaustive=True)),[])
        self.assertEqual(bins(self.a,dict(f,room_context=[])),[])
        self.assertEqual(bins(self.a,dict(f,outside_context=['boat'])),[])
        self.assertNotIn('separated',bins(dict(self.a,category=232),f))

    def test_single_target_and_order(self):
        self.assertEqual(self.stats,self.summary['masks'])
        self.assertEqual(measure(list(reversed(self.rows)),self.aliases)[1],self.queue)
        self.assertEqual(len(self.queue),len({x['source'] for x in self.queue}))
        self.assertEqual(len(self.queue),40)

    def test_grid_and_unverified_ledger(self):
        path=OUT/'raster.json'
        self.assertEqual(sha(path),RASTER_HASH)
        doc=ledger(self.rows,self.aliases,self.queue,read(path)['grids'])
        self.assertEqual(doc,read(OUT/'rights-queue.json'))
        self.assertEqual(sha(OUT/'rights-queue.json'),self.summary['queue_sha256'])
        self.assertTrue(all(x['grid']['visible_pixels']>0 and x['source_group'] is None
                            and not any(x[k] for k in ('allowed_endpoint','image_permission_verified','active'))
                            for x in doc['records']))
        m=read(HERE/'acquisition-manifest.json')
        self.assertFalse(m['authorized'] or m['images'] or m['photograph_bytes'])
        self.assertTrue(all(not x['active'] and not x['verified'] for x in read(OUT/'rights-status.json')))

    def test_historical_files(self):
        self.assertEqual(preservation(self.rows),self.summary['history'])


if __name__=='__main__':
    unittest.main()
