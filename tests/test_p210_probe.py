"""Probe math can be checked before accessing the GPU runs."""

import unittest

from experiments.p210_probe_report import expected
from experiments.p210_strata import design, probabilities


class TestProbe(unittest.TestCase):
    def test_extremes(self):
        for p in (0, 1):
            x = expected(p)
            self.assertEqual(x["strata_mixed"], 0)
            self.assertEqual(x["strata_miss"], 1 - p)
        self.assertAlmostEqual(expected(0.5)["iid_mixed"], 0.875)
        self.assertEqual(expected(0.25)["strata_mixed"], 1)

    def test_four_answers_and_shared_first_draw(self):
        p = probabilities({f"p{i}": 0.249 if 0 < i < 5 else 0 for i in range(10)})
        for i in range(100):
            draws, seeds = design(p, 271000, i)
            self.assertEqual(len(set(seeds)), 4)
            self.assertEqual(draws[0][0], draws[1][0])
            self.assertEqual(sorted(draws[1]), [1, 2, 3, 4])
            self.assertEqual(design(p, 271000, i), (draws, seeds))

    def test_small_mass(self):
        for i in range(1000):
            draws, _ = design([0.65, 0.05, 0.30], 271097, i)
            self.assertIn(draws[1].count(0), (2, 3))
            self.assertIn(draws[1].count(1), (0, 1))
            self.assertIn(draws[1].count(2), (1, 2))
