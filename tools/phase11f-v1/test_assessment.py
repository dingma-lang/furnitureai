"""Offline tests only. No network, model loading, or image fixtures."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from provider import allowance, endpoint, project, CAP, write_once, PRIVATE, HERE, read, sha
from assessment import polygon, seat_proxies, aggregate, inspect, preservation, metadata


def fixture(**kwargs):
    row = dict(index=1,image_id='synthetic',width=30,height=20,truncated=[],
               segmented_objects=['Chair','Chairs','Desk bell','Footstools','Wooden Stool'],
               segmentation_masks=[[2,2,10,2,10,10,2,10]]*5)
    return dict(row,**kwargs)


class Safety(unittest.TestCase):
    def test_endpoint_scope(self):
        for kind,q,n in [('parquet','',1),('rows','',51),('search','other',1),
                         ('search','chair',0),('validation','chair',2)]:
            with self.assertRaises(ValueError):
                endpoint(kind,q,n)
        self.assertIn('split=train',endpoint('search','chair',2)[1])

    def test_bounds(self):
        allowance([{'charged':100,'seen':48}],2,1000)
        for n,c in [(3,1),(2,CAP)]:
            with self.assertRaises(ValueError):
                allowance([{'charged':100,'seen':48}],n,c)

    def test_deny_binary(self):
        for bad in [{'bytes':'blob'},{'src':'data:image/jpeg;base64,AAAA'}]:
            with self.assertRaises(ValueError):
                project({'rows':[{'row':{'image':bad}}]},1)
        with self.assertRaises(ValueError):
            project({'rows':[{},{}]},1)

    def test_coordinates(self):
        self.assertEqual(polygon([1,1,5,1,5,7],10,10),[1,1,5,7])
        for p in ([1,1,1,2,1,3],[1,1,2,1,3],[1,1,30,1,2,4],[-1,2,3,4,1,1],
                  [1,1,5,1,float('nan'),10]):
            self.assertIsNone(polygon(p,10,10))

    def test_ignore_partial_or_unpaired_data(self):
        for kwargs in [dict(truncated=['image']),dict(width=None),dict(segmented_objects=['Chair'])]:
            with self.assertRaises(ValueError):
                inspect(fixture(**kwargs))

    def test_semantic_groups_not_instances(self):
        result,regions=inspect(fixture())
        counts=aggregate([regions])
        self.assertEqual(counts['Chair']['regions'],2)
        self.assertEqual(counts['Chair']['singular_regions'],1)
        self.assertEqual(counts['StoolUnresolved']['regions'],1)
        self.assertEqual(counts['Desk']['regions'],0)
        self.assertFalse(result['instance_identity_verified'])
        self.assertEqual(result['admission'],'inactive')
        self.assertIsNone(result['source_group'])
        self.assertEqual(result['interior_singular_chair_ordinals'],[])

    def test_geometry_filter_is_conservative(self):
        _,regions=inspect(fixture())
        self.assertEqual(seat_proxies(regions[:1],30,20),[0])
        self.assertEqual(seat_proxies(regions[:2],30,20),[])
        self.assertEqual(seat_proxies([dict(regions[0],xyxy=[1,3,5,6])],30,20),[])
        self.assertEqual(seat_proxies(regions[1:2],30,20),[])

    def test_write_once(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'fixture.json'
            write_once(p,{'n':1})
            write_once(p,{'n':1})
            with self.assertRaises(ValueError):
                write_once(p,{'n':2})
            self.assertEqual(read(p),{'n':1})

    def test_exact_sample_and_isolation(self):
        rows,events=metadata()
        self.assertEqual((sum(x['seen'] for x in events),len(rows)),(42,40))
        self.assertEqual(sum(x['charged'] for x in events),9483018)
        summary=read(HERE/'assessment.json')
        self.assertEqual(summary['receipts'],[{k:v for k,v in e.items() if k not in
                                             ('finished','file')} for e in events])
        private=read(PRIVATE/'extent-audit.json')
        self.assertEqual(summary['categories'],aggregate(private.values()))
        self.assertEqual(sum(map(len,private.values())),661)
        for part in ('A-free','B-commercial','C-unresolved','D-independent'):
            m=read(HERE/(part+'.json'))
            self.assertFalse(m['active'] or m['authorized'])
            if part=='C-unresolved':
                self.assertEqual(m['records'],[inspect(r)[0] for r in sorted(rows.values(),key=lambda r:r['index'])])
                group=next(r for r in m['records'] if r['train_row']==4161)
                self.assertEqual(group['furniture_native'],{'Chairs':1})
                self.assertFalse(group['interior_singular_chair_ordinals'])
            else:
                self.assertEqual(m['records'],[])

    def test_preservation(self):
        self.assertEqual(preservation(),read(HERE/'assessment.json')['history'])
