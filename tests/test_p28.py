"""CPU checks for the P2-8 protocol. No model weights or GPU needed."""

import unittest
from unittest.mock import patch

from experiments.p27_task import SEEDS
from experiments.p28_counts import predicted
from experiments.p28_data import rebalance
from experiments.p28_diagnostics import breakdown, repeats
from experiments.p28_metrics import cost, distributions, verdict
from experiments.p28_plan import checkpoint, policies, rate
from experiments.p28_retest import endpoints
from experiments.p28_trajectory import matching


class P28(unittest.TestCase):
    def test_nonzero_overlap(self):
        m = matching("0001" + "0000" * 23, "0000" + "0010" + "0000" * 22)
        self.assertEqual((m["both_mixed"], m["both_constant"]), (0, 22))
        self.assertEqual((m["verl_only"], m["yu_only"], m["same_reward"]), (1, 1, 94))

    def test_retests(self):
        endpoints_only = [
            (name, k)
            for name, k in policies()
            if k == 200 and not name.startswith("prior_")
        ]
        self.assertEqual(len(endpoints_only), 6)
        self.assertEqual(list(endpoints()), endpoints_only * 2)

    def test_repeat_columns_and_pair_keys(self):
        base = [
            {
                "version": "p28",
                "arm": a,
                "seed": s,
                "case": i,
                "task": "1",
                "step": 200,
                "tokens": 1,
                "history_check": "ok",
                "facts": 1,
                "format": 1,
                "call": 1,
                "joint": 1,
                "sha": "f" * 64,
                "adapter": "a",
            }
            for a in ["verl", "yu"]
            for s in SEEDS
            for i in range(770)
        ]
        snaps = [
            {"name": name, "step": k, "adapter": "a"} for name, k in set(endpoints())
        ]
        extra = [{**r, "pass": p} for p in (2, 3) for r in base]
        extra[0].update(history_check="turns", facts=0, joint=0, sha="e" * 64)
        with patch("experiments.p28_diagnostics.paired_eval", return_value=({}, [])):
            stats = repeats(base, extra, snaps)
            self.assertTrue(all(r.keys() == stats[0].keys() for r in stats))
            self.assertEqual(
                [r["verl_score_changed"] for r in stats], [0, 0, 1, 0, 0, 0]
            )
            extra[0] = extra[1]
            with self.assertRaises(AssertionError):
                repeats(base, extra, snaps)

    def test_error_partition(self):
        def entry(call, error):
            return {
                "history_check": error,
                "call": call,
                "joint": int(call and error == "ok"),
                "format": 1,
            }

        ok = entry(1, "ok")
        z = breakdown(
            [(ok, entry(1, "turns")), (entry(0, "both"), ok), (ok, entry(1, "both"))]
        )
        self.assertEqual((z["common_delta"], z["other_delta"], z["delta"]), (-2, 1, -1))
        self.assertEqual(
            (z["verl_next"], z["verl_both"], z["verl_wrong_count"]), (1, 0, 1)
        )
        self.assertEqual((z["yu_turns"], z["yu_both"], z["yu_wrong_count"]), (1, 1, 2))

    def test_turn_counts(self):
        gold = {"user_turns": 2, "prior_calls": []}
        self.assertEqual(
            predicted('EVIDENCE: {"user_turns":3,"prior_calls":[]}\nextra', gold), "3"
        )
        self.assertEqual(
            predicted('{"user_turns":true,"prior_calls":[]}', gold), "invalid"
        )
        self.assertEqual(predicted("unknown", gold), "invalid")

    def test_schedule(self):
        self.assertEqual(rate(0), 8e-5)
        self.assertAlmostEqual(rate(100), 5e-5)
        self.assertAlmostEqual(rate(199), 2.0003701025550182e-5)
        self.assertTrue(all(rate(i) > rate(i + 1) for i in range(199)))
        with self.assertRaises(AssertionError):
            rate(200)

    def test_matched_replacements(self):
        def case(i, k, n=2, split="train"):
            return {
                "history": str(i),
                "task": "0",
                "split": split,
                "gold": {"call": {"name": k}, "evidence": {"user_turns": n}},
            }

        old = [case(0, "x"), case(1, "b")]
        pool = old + [case(2, "x", 1), case(3, "b", 1, "test"), case(4, "b", 2)]
        updated, changes = rebalance(old, pool, 1)
        self.assertEqual(updated, [pool[2], old[1]])
        self.assertEqual(changes[0]["new_turns"], 1)
        with self.assertRaises(AssertionError):
            rebalance(old, pool, 2)

    def test_schedule_distinct(self):
        specs = list(policies())
        self.assertEqual(len(set(specs)), 61)
        self.assertEqual(len({checkpoint(*p) for p in specs}), 61)
        self.assertEqual(sum(k == 200 for _, k in specs), 12)

    def test_budget(self):
        jobs = [
            {"seed": n, "arm": arm, "seconds": t, "monitor_s": t + 1}
            for n in SEEDS
            for arm, t in [("yu", 200), ("verl", 400)]
        ]
        hours = cost(jobs)
        self.assertEqual(hours[-2]["fraction"], 0.5)
        self.assertLess(hours[-1]["fraction"], 0.5)
        stats = [
            {"version": "p28", "split": "all", "metric": key, "lo": -1.99}
            for key in ["call", "joint"]
        ]
        self.assertFalse(verdict(stats, hours)["passed"])
        hours[-1]["fraction"] = 0.5
        self.assertTrue(verdict(stats, hours)["passed"])
        stats[1]["lo"] = -2.0
        self.assertFalse(verdict(stats, hours)["passed"])
        jobs.pop()
        with self.assertRaises(AssertionError):
            cost(jobs)

    def test_distribution(self):
        parts = [
            {
                "step": 180,
                "loc": "call",
                "tv": v,
                "kl": 0,
                "top1": int(v > 0),
                "vocab": 152064,
            }
            for v in [0.0, 0.1, 0.2]
        ]
        s = distributions(parts)[0]
        self.assertAlmostEqual(s["tv"], 0.1)
        self.assertEqual((s["p95"], s["top1_changes"]), (0.2, 2))


if __name__ == "__main__":
    unittest.main()
