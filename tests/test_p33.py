import unittest

from experiments.p33_overlap import positions
from experiments.p33_sync import row_plan


class Communication(unittest.TestCase):
    def test_sparse_balanced_and_unequal(self):
        self.assertEqual(row_plan([], [[] for _ in range(6)]), (0, []))
        self.assertEqual(
            row_plan([0, 2, 4, 12, 21], [[2, 12], [], [], [0], [21], [4]]),
            (2, [6, 0, 10, 1, 8]),
        )
        self.assertEqual(
            row_plan([0, 1, 2], [[], [0, 1, 2], [], [], [], []]), (3, [3, 4, 5])
        )

    def test_reject_ambiguity(self):
        for slots, owners in [
            ([2, 3], [[2], [2, 3]]),
            ([2, 3], [[2], []]),
            ([2, 3], [[2], [3, 4]]),
            ([3, 2], [[2], [3]]),
            ([2, 3], [[3, 2]]),
            ([24], [[24]]),
        ]:
            with self.assertRaises(ValueError):
                row_plan(slots, owners)

    def test_stream_tag_is_exact(self):
        self.assertEqual(positions([0, 4, 6, 23], [24, 0, 7, 0, 1, 5]), [4, 5, 2, 0])
        self.assertEqual(positions([], []), [])
        for tags in [[0, 1, 1, 5], [1], [5, 1, 25], [1, 5, 0.5], [1, 5, float("nan")]]:
            with self.assertRaises(ValueError):
                positions([0, 4], tags)

    def test_order_respects_cancellation(self):
        # Sorted slot order is observable for non-associative sums.
        values = [1e30, 1.0, -1e30, 0.0]
        self.assertEqual(
            sum(values[i] for i in positions([0, 1, 2], [1, 3, 2, 0])), 1.0
        )
