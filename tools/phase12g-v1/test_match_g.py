import itertools
import unittest

import numpy as np

from match_g import maximum, overlaps


class Assignment(unittest.TestCase):
    def test_conflict_and_ties(self):
        self.assertEqual(maximum([]), {})
        self.assertEqual(maximum([[], [7, 5, 7], [7, 5]]), {1: 7, 2: 5})
        self.assertEqual(maximum([[7, 5], [7]]), {0: 5, 1: 7})
        # A long chain must move every earlier match, without recursion.
        rows = [[i, i+1] for i in range(1100)] + [[0]]
        self.assertEqual(maximum(rows), {i: (i+1) % 1101 for i in range(1101)})

    def test_one_vote_two_labels_and_repeated_views(self):
        labels = ['chair', 'sofa']
        scores = {'chair': .22, 'sofa': .27}
        rows = [[np.int64(120)] if scores[c] >= .15 else [] for c in labels]
        self.assertEqual(maximum(rows), {0: 120})
        # Three distinct crop votes still correspond to just one physical object.
        self.assertEqual(maximum([[120, 3720, 7320, 10920]]), {0: 120})

    def test_brute_force_3x3(self):
        for flags in itertools.product([False, True], repeat=9):
            rows = [[q for q in range(3) if flags[t*3+q]] for t in range(3)]
            candidates = itertools.product(*[[None, *row] for row in rows])
            valid = [[x for x in assignment if x is not None] for assignment in candidates]
            expected = max(len(ids) for ids in valid if len(set(ids)) == len(ids))
            result = maximum(rows)
            self.assertEqual(len(result), expected, rows)
            self.assertEqual(len(set(result.values())), expected, rows)
            self.assertTrue(all(q in rows[t] for t,q in result.items()))

    def test_reject_query_ids(self):
        for invalid in [-1, 1.0, True, np.bool_(False), '1', None]:
            with self.assertRaises(ValueError):
                maximum([[3, invalid]])


class Geometry(unittest.TestCase):
    def test_boundaries(self):
        targets = [[0, 0, 1, 1], [.5, 0, 1, 1]]
        queries = [[0, 0, .5, 1], [.25, 0, 1, 1], [1, 1, 1, 1], [0, .5, 1, .5]]
        iou = overlaps(np.float32(targets), queries)
        self.assertEqual(iou.dtype, np.float64)
        np.testing.assert_array_equal(iou, [[.5, .75, 0, 0], [0, 2/3, 0, 0]])
        self.assertEqual(overlaps([], queries).shape, (0, 4))
        self.assertEqual(overlaps(targets, []).shape, (2, 0))

    def test_invalid_coordinates(self):
        for boxes in [[[0,0,np.nan,1]], [[0,0,np.inf,1]], [[-.1,0,1,1]], [[0,0,1,1.01]],
                      [[1,0,.5,1]], [[0,1,1]], [0,0,1,1], np.empty((0,3))]:
            with self.assertRaises(ValueError):
                overlaps([], boxes)
            with self.assertRaises(ValueError):
                overlaps(boxes, [])
        with self.assertRaises(ValueError):
            overlaps([[.5,0,.5,1]], [])
