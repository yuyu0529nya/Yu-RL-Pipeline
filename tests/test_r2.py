import unittest
from collections import Counter

from experiments.r2_inputs import make
from experiments.r2_quality import confirmed, paired_interval
from experiments.r2_stats import mask_check, tv


class PlanTests(unittest.TestCase):
    def test_seed(self):
        a = make(200, 271000)
        b = make(200, 271041)
        self.assertEqual(a[:192], b[:192])
        self.assertNotEqual(a[192:], b[192:])
        self.assertEqual(Counter(b), Counter({i: 25 for i in range(192)}))
        self.assertAlmostEqual(tv(Counter(a)), 0)
        self.assertAlmostEqual(tv(Counter([0] * 10)), 191 / 192)

    def test_inclusive(self):
        mask_check([42, 151658], True)
        mask_check([42, 151658, 151645], False)
        mask_check([42] * 256, True)
        with self.assertRaises(AssertionError):
            mask_check([42, 151658, 151643], True)

    def test_confirmation(self):
        self.assertIsNone(confirmed([165, 178, 177, 179]))
        self.assertEqual(confirmed([165, 178, 178, 175, 178]), 16)
        self.assertEqual(confirmed([165, 180, 175, 178, 179]), 32)

    def test_cluster(self):
        tasks = list(range(7))
        z = [[0] * 7] * 3
        self.assertEqual(
            paired_interval(z, z, tasks), dict.fromkeys(["delta_pp", "lo", "hi"], 0)
        )
        self.assertEqual(paired_interval(z, [[1] * 7] * 3, tasks)["lo"], 100)
