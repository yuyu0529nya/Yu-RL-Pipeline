"""Regression tests for the anonymous external framework summaries."""

import unittest
from pathlib import Path

from experiments.p42_replay import areal_rows, check_block, check_csv
from experiments.p421_plan import read


class ExternalReplayTests(unittest.TestCase):
    def test_areal_timers(self):
        log = "P423_STEP 1 21 80 111\nP423_STEP 2 25 82 116\n"
        self.assertEqual(areal_rows(log, 2)[1]["step"], 116)
        for bad in (log * 2, log.replace("111", "99"), log.replace("82", "nan")):
            with self.assertRaises(AssertionError):
                areal_rows(bad, 2)

    def test_training_checks(self):
        root = Path(__file__).resolve().parents[1]
        row = read(root / "results/p422/report/slime_a_audit.json")
        check_block(row, "slime_a", 271000)
        with self.assertRaises(AssertionError):
            check_block(row, "slime_a", 271041)
        for key, value in (
            ("tokens", 0),
            ("mixed", -1),
            ("strict", "1" * 96),
            ("export_interval_s", -1),
            ("rewards", "0" * 96),
        ):
            steps = [dict(row["steps"][0], **{key: value}), *row["steps"][1:]]
            with self.subTest(key=key), self.assertRaises(AssertionError):
                check_block(dict(row, steps=steps), "slime_a", 271000)

    def test_timing_roundoff_does_not_hide_wrong_counts(self):
        expected = [dict(steps=24, busy=85.0)]
        check_csv([dict(steps="24", busy="85.00000000000001")], expected)
        for k, v in [("steps", "23"), ("busy", "nan"), ("busy", "85.0002")]:
            record = dict(steps="24", busy="85.0")
            record[k] = v
            with self.assertRaises(AssertionError):
                check_csv([record], expected)
