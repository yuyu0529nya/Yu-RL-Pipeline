"""Portable guards for the training span, projection selection and paired jobs."""

import unittest

from experiments.p27_task import CAP, WIDTH
from experiments.p32_compact import PAD, TESTED
from experiments.p34_decode import MODES
from experiments.p34_eval import schedule
from experiments.p34_plan import PAIRS, jobs
from experiments.p34_span import span


class Windows(unittest.TestCase):
    def test_aligned_cover(self):
        for first in [0, 1, 63, 127, 128, 255, 256, 561, 725, 1024, WIDTH - 1]:
            x = [PAD] * first + [9] * (WIDTH - first)
            for longest in [1, 128, 193, 512, 1000, CAP - 1, CAP]:
                group = ([x + [8] * i for i in (longest, 1, 1, 1)], [1, 0, 0, 0])
                w = span(group)
                self.assertIn(w.length, TESTED)
                self.assertEqual((w.left % 128, w.right % 128), (0, 0))
                self.assertTrue(
                    0 <= w.left <= first < WIDTH + longest <= w.right <= WIDTH + CAP
                )

    def test_batch_one_stays_on_vllm(self):
        self.assertEqual(set(MODES), set(range(2, 17)))

    def test_three_pairs_and_fixed_evaluation(self):
        primary = {n for n, k in schedule("quality") if k == 24}
        self.assertEqual(len(primary), 9)
        self.assertTrue(primary <= set(jobs()))
        self.assertEqual(schedule("reverse"), list(reversed(schedule("quality"))))
        for i, (a, b) in enumerate(PAIRS):
            self.assertEqual({a, b}, {f"fast_{'abc'[i]}", f"base_{'abc'[i]}"})
        self.assertEqual(len(jobs()), len(set(jobs())))
