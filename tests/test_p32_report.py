"""CPU checks of the P3-2 telemetry and overlap accounting."""

import unittest

from experiments.p32_report import tail_lanes, utilization


class Accounting(unittest.TestCase):
    def setUp(self):
        self.step = {"job": "example", "step": 1, "gen": 10, "tail": 6}

    def test_cut_at_last_rollout(self):
        tasks = [
            {"rank": 0, "begin": 14, "end": 15},
            {"rank": 0, "begin": 8, "end": 12},
            {"rank": 1, "begin": 0, "end": 10},
            {"rank": 2, "begin": 10, "end": 16},
        ]
        rows = list(tail_lanes(self.step, tasks))
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0]["tail_work_s"], 3)
        self.assertEqual(rows[0]["tail_gap_s"], 3)
        self.assertEqual(rows[0]["after_last_task_s"], 1)
        self.assertEqual(rows[1]["tasks_in_tail"], 0)
        self.assertEqual(rows[2]["tail_gap_s"], 0)
        self.assertEqual(rows[5]["tail_gap_s"], 6)
        for r in rows:
            self.assertAlmostEqual(r["tail_gap_s"] + r["tail_work_s"], 6)

    def test_bad_interval_fails(self):
        tasks = [{"rank": 0, "begin": 10, "end": 14}]
        for bad in [(0, 13, 15), (1, 15, 17), (6, 15, 16), (1, 8, 7)]:
            rank, begin, end = bad
            with self.subTest(bad=bad), self.assertRaises(AssertionError):
                list(
                    tail_lanes(
                        self.step, [*tasks, {"rank": rank, "begin": begin, "end": end}]
                    )
                )

    def test_weight_by_sample_count(self):
        phases = [{"samples": 4, "busy_sum": 400}, {"samples": 1, "busy_sum": 0}]
        self.assertEqual(utilization(phases), 80)
        with self.assertRaises(AssertionError):
            utilization([])
