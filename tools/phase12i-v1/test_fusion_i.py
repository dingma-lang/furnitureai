"""Small normalized detector outputs only. No annotations or image access."""
from copy import deepcopy
import unittest

from fusion_i import fuse


A = [.125, .125, .4375, .500]
B = [.500, .125, .750, .500]
C = [.125, .625, .4375, .875]


def prediction(q, box=A, score=.7, label='chair'):
    return dict(q=q, label=label, box=list(box), score=score)


class FusionTest(unittest.TestCase):
    def test_inclusive_association_and_preserved_primary_identity(self):
        primary = [prediction(12, A, .15)]
        secondary = [prediction(12, [.125, .125, .328125, .5], .95)]
        saved = deepcopy((primary, secondary))
        out, events = fuse(primary, secondary)
        self.assertEqual((primary, secondary), saved)
        self.assertEqual(events[0]['iou'], .65)
        self.assertEqual(out, [dict(primary[0], box=secondary[0]['box'], refinement=12)])

    def test_abstain_for_equidistant_primary_neighbors(self):
        # Primary IoU < .50, but the secondary has IoU 2/3 with each.
        primary = [prediction(2), prediction(1, [.25, .125, .5625, .5])]
        middle = prediction(3, [.1875, .125, .5, .5])
        out, events = fuse(primary, [middle])
        self.assertEqual(out, primary)
        self.assertEqual(events[0]['action'], 'crowded')

    def test_tied_secondary_neighbors_cannot_replace_or_add(self):
        primary = [prediction(4, [.1875, .125, .5, .5])]
        candidates = [prediction(8), prediction(1, [.25, .125, .5625, .5])]
        out, events = fuse(primary, candidates)
        self.assertEqual(out, primary)
        self.assertEqual([e['action'] for e in events], ['crowded', 'nonmutual'])
        self.assertEqual(fuse(primary, candidates[::-1]), (out, events))

    def test_contained_fragment_and_competing_label(self):
        primary = [prediction(11)]
        items = [prediction(7, [.2, .2, .3, .3]), prediction(9, A, label='sofa')]
        out, events = fuse(primary, items)
        self.assertEqual(out, primary)
        self.assertEqual([e['action'] for e in events], ['duplicate', 'competing'])

    def test_edge_protection_in_both_directions(self):
        edge = prediction(1, [.005, .1, .3, .6])
        interior = prediction(2, [.01, .1, .3, .6])
        out, events = fuse([edge], [interior])
        self.assertEqual(out, [edge])
        self.assertEqual(events[0]['action'], 'protected_edge')
        out, events = fuse([], [edge])
        self.assertEqual(out, [])
        self.assertEqual(events[0]['action'], 'boundary')

    def test_distinct_additions_use_native_scores_and_stable_ties(self):
        candidates = [prediction(7, A, .8), prediction(3, B, .8), prediction(8, C, .9)]
        out, events = fuse([], candidates)
        self.assertEqual(out, [prediction(3608, C, .9), prediction(3603, B, .8)])
        self.assertEqual([e['action'] for e in events], ['added', 'added', 'limit'])
        self.assertEqual(fuse([], candidates[::-1]), (out, events))

    def test_additions_respect_one_another_and_unconfirmed_primaries(self):
        primary = [prediction(4, C, .6)]
        items = [prediction(8, B, .6), prediction(3, B, .4, 'table')]
        out, events = fuse(primary, items)
        self.assertEqual(out, primary + [prediction(3608, B, .6)])
        self.assertEqual(events[1]['action'], 'competing')
        self.assertEqual(fuse(primary, []), (primary, []))

    def test_inactive_tail_does_not_block_recovery_and_obeys_nms(self):
        primary = [prediction(2, A, .149), prediction(3, B, .1)]
        out, events = fuse(primary, [prediction(0, A, .251)])
        self.assertEqual(out, [prediction(3600, A, .251), primary[1]])
        self.assertEqual(events[0]['action'], 'added')

    def test_bad_inputs_rejected(self):
        for primary, secondary in [
            ([], [prediction(3, A, .25)]),
            ([prediction(3600)], []),
            ([], [prediction(900)]),
            ([], [prediction(2), prediction(2, B)]),
            ([], [prediction(7, [.1, .1, .1, .3])]),
            ([prediction(3, score=float('nan'))], []),
        ]:
            with self.subTest(primary=primary, secondary=secondary):
                with self.assertRaises(ValueError):
                    fuse(primary, secondary)


if __name__ == '__main__':
    unittest.main()
