"""Count-based matching, tie, and private replay regression tests."""
import unittest
from reconcile_e import DIR, metric, matched_points, read, replay


class RecallChecks(unittest.TestCase):
    def test_exact_vs_envelope(self):
        def point(tp, fp):
            return dict(tp=tp, fp=fp, recall=tp/61, precision=tp/(tp+fp))
        curve = [point(42, 10), point(43, 10), point(45, 16), point(45, 17)]
        r = matched_points(dict(tp=45, fn=16, pr_curve=curve))
        self.assertEqual(r['42/61']['exact'], curve[0])
        self.assertEqual(r['42/61']['envelope'], curve[1])
        self.assertEqual(r['45/61']['exact'], curve[2])
        self.assertEqual(r['45/61']['envelope'], curve[2])

    def test_exact_unreachable_with_ties(self):
        events = [dict(score=.7 if i<41 else .6, image_id='sample', index=i, label='chair',
                       outcome='tp') for i in range(43)]
        curve = metric.curve(events, 61)
        self.assertEqual([v['tp'] for v in curve], [41,43])
        r = matched_points(dict(tp=43, fn=18, pr_curve=curve))
        self.assertIsNone(r['42/61']['exact'])
        self.assertEqual(r['42/61']['envelope']['tp'], 43)
        self.assertEqual(r['45/61'], dict(exact=None, envelope=None))

    def test_denominator_and_precision(self):
        with self.assertRaises(ValueError):
            matched_points(dict(tp=42, fn=18, pr_curve=[]))
        with self.assertRaises(ValueError):
            matched_points(dict(tp=42, fn=19, pr_curve=[
                dict(tp=42, fp=19, precision=42/61, recall=.6885)]))

    def test_archived_panel(self):
        result = replay()
        self.assertEqual(result, read(DIR/'recall.json'))
        for arm, fp in zip(('original','11B','12D'), [(19,120), (10,16), (8,14)], strict=True):
            with self.subTest(arm=arm):
                stats=result['arms'][arm]['matched']
                self.assertEqual((stats['42/61']['exact']['fp'],stats['45/61']['exact']['fp']), fp)
                self.assertEqual(stats['45/61']['exact'],stats['45/61']['envelope'])
