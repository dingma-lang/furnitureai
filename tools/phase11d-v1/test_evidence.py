import unittest
from evidence import (HERE, read, candidates, polygon_mask, window, np, report, qualify,
                      check_source, conflicts)


def synthetic(i):
    return dict(photo=str(i),group=str(i%3),instance='example',whole=1,part=2,
                whole_iou=.75,part_iou=.4,area_ratio=.4,part_chair=.2,part_pixels=10,
                intersection=8,whole_conflicts={},part_conflicts={},other_positive=False,
                scoped_negative=False,touches_edge=False,observation='unambiguous_same_chair_fragment')


class Gates(unittest.TestCase):
    def test_polygon_union_and_gap(self):
        m = polygon_mask([[0,0,2,0,2,3,0,3],[1,1,3,1,3,2,1,2],[4,0,5,0,5,1,4,1]],(5,3))
        self.assertEqual(int(m.sum()),8)
        self.assertFalse(m[:,3].any())
        self.assertEqual(m[window([.5,0,1.5,3],(5,3))].shape,(3,1))

    def test_invalid_mask(self):
        for m in ([],[[1,2,3]],[[0,0,4,0,0,5]],[[1,1,1,1,1,1]]):
            with self.assertRaises(ValueError):
                polygon_mask(m,(4,4))

    def test_no_diagnostic_queries(self):
        with self.assertRaises(ValueError):
            check_source(dict(role='diagnostic'),{})

    def test_six_distinct_pairs_three_groups(self):
        self.assertFalse(qualify([synthetic(i) for i in range(5)])['passed'])
        self.assertTrue(qualify([synthetic(i) for i in range(6)])['passed'])
        self.assertFalse(qualify([dict(synthetic(i),group='same') for i in range(6)])['passed'])

    def test_sort_and_deduplicate(self):
        p = synthetic(0)
        r = qualify([dict(p,part=4),dict(p,part=3),dict(p,part_chair=.19)])
        self.assertEqual([x['part'] for x in r['pairs']],[3])
        with self.assertRaises(ValueError):
            qualify([p,p])

    def test_independent_exclusions(self):
        for change in (dict(whole_conflicts={'table':1}),dict(part_conflicts={'seat':1}),
                       dict(intersection=7),dict(scoped_negative=True),dict(other_positive=True),
                       dict(observation='visible_extent'),dict(touches_edge=True)):
            self.assertEqual(qualify([dict(synthetic(1),**change)])['pairs'],[])

    def test_exact_self_exemption(self):
        box = [0,0,2,2]
        p = dict(legacy=[],context=[],restricted=[dict(reason='known Chair/seating-positive region',box_pixels=box)])
        self.assertFalse(conflicts(p,dict(box=box),box))
        p['restricted'][0]['reason'] = 'ignored or restricted native region'
        self.assertEqual(conflicts(p,dict(box=box),box),{'restricted':1})

    def test_immutable_real_candidates(self):
        found = candidates()
        record = report(found)
        self.assertEqual(record,read(HERE/'qualification.json'))
        self.assertEqual(len(record['rows']),15)
        self.assertEqual([m['part'] for m in record['rows'] if m['mask_fraction']>=.8],[790])
        self.assertIn('whole_overlap',record['rows'][2]['blockers'])
        self.assertFalse(record['gate']['passed'])
        self.assertEqual(record['gate']['pairs'],[])
        p,a,*_ = found[0]
        with self.assertRaises(ValueError):
            check_source(p,dict(a,native_sha256='0'*64))
