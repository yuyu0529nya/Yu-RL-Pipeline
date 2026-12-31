"""Post-hoc history diagnostics, independently checked against the training reward."""

import unittest
from itertools import product

from experiments.p27_task import reward
from experiments.p29_train_signal import band, group_signal


class SignalTest(unittest.TestCase):
    def test_decode(self):
        for call, facts, fmt in product((0, 1), repeat=3):
            joint = call * facts * fmt
            v = int(
                8
                * reward({"call": call, "facts": facts, "format": fmt, "joint": joint})
            )
            d = group_signal([v] * 4)
            self.assertEqual(d["history_hits"], 4 * facts)
            self.assertEqual(d["joint_hits"], 4 * joint)
            self.assertEqual(d["flat_no_history"], 1 - facts)
            self.assertEqual(d["flat_five"], int(call and fmt and not facts))

    def test_group_outcomes(self):
        self.assertEqual(group_signal([0, 5, 4, 4])["mixed_history"], 0)
        self.assertEqual(group_signal([0, 5, 4, 4])["effective"], 1)
        self.assertEqual(group_signal([5, 5, 5, 8])["mixed_history"], 1)
        self.assertEqual(group_signal([2, 3, 6, 8])["mixed_history"], 0)
        for v in ([7] * 4, [5] * 3):
            with self.assertRaises(AssertionError):
                group_signal(v)
        self.assertEqual(
            [band(x) for x in ("1", "3", "4", "8")], ["1", "3", "4+", "4+"]
        )
