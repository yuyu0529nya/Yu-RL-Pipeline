"""Protocol and task tests without CUDA or third-party libraries."""

import unittest

from experiments.p27_diagnostics import (
    absolute_targets,
    endpoint,
    evidence_error,
    history_by_task,
    near_final,
)
from experiments.p27_metrics import (
    confirmed,
    costs,
    different,
    passes,
    signal,
)
from experiments.p27_task import CHECKS, SEEDS, compact, fields, reward


class Tok:
    def encode(self, text, add_special_tokens):
        return text.split()


class P27(unittest.TestCase):
    def test_history_categories(self):
        gold = self.gold["evidence"]
        for turns, n, tag in [
            (2, 2, "ok"),
            (3, 2, "turns"),
            (2, 1, "calls"),
            (0, 0, "both"),
        ]:
            entry = compact({"user_turns": turns, "prior_calls": ["a"] * n})
            self.assertEqual(evidence_error(entry + "\nbody", gold), tag)
        self.assertEqual(evidence_error("{}", gold), "invalid")

    def test_history_counts(self):
        rows = [
            {
                "seed": s,
                "task": 9,
                "arm": "yu",
                "step": k,
                "facts": int(t == "ok"),
                "history_check": t,
                "call": 1,
                "joint": int(t == "ok"),
            }
            for s in SEEDS
            for k in (180, 200)
            for t in ("ok", "turns", "calls", "both", "invalid")
        ]
        out = history_by_task(rows)
        self.assertEqual(len(out), 3)
        for t in out:
            self.assertEqual((t["n"], t["exact_call"], t["joint"]), (5, 5, 1))
            self.assertEqual(
                [t[x] for x in ("ok", "turns", "calls", "both", "invalid")], [1] * 5
            )

    def test_absolute_gate(self):
        curve = [
            {
                "arm": arm,
                "seed": s,
                "step": k,
                "joint": 0.7,
                "call": 0.8,
                "tokens": 550,
                "gpu_h": k / 10,
            }
            for s in SEEDS
            for arm in ("verl", "yu")
            for k in CHECKS
        ]
        curve.append(
            {"arm": "initial", "seed": 0, "step": 0, "joint": 0.05, "call": 0.6}
        )
        report = absolute_targets(curve)
        self.assertEqual(
            [r["joint_pct"] for r in report if r["seed"] == "all"],
            list(range(10, 71, 5)),
        )
        self.assertEqual(report[0]["verl_step"], 40)
        self.assertEqual(report[-1]["saved_h"], "")

    def test_near_final_requires_both_metrics_twice(self):
        curve = [
            {
                "arm": arm,
                "seed": s,
                "step": k,
                "joint": 0.60 if k >= 160 else 0.40,
                "call": 0.80 if arm == "verl" or k == 200 else 0.77,
                "tokens": 550,
                "gpu_h": k / 10,
            }
            for s in SEEDS
            for arm in ("verl", "yu")
            for k in CHECKS
        ]
        self.assertEqual([r["step"] for r in near_final(curve)], [180, ""] * 3)

    def test_paired_endpoint(self):
        rows = [
            {
                "arm": a,
                "seed": s,
                "case": 0,
                "step": 200,
                "joint": int(a == "yu"),
                "call": 1,
            }
            for s in SEEDS
            for a in ("verl", "yu")
        ]
        out = endpoint(rows, [{"task": "5", "target": "x"}])
        self.assertEqual(len(out), 4)
        for r in out:
            self.assertEqual(
                (r["n"], r["gain"], r["loss"]),
                (3, 3 if r["metric"] == "joint" else 0, 0),
            )

    def setUp(self):
        self.gold = {
            "evidence": {"user_turns": 2, "prior_calls": ["a", "a"]},
            "call": {"name": "x", "arguments": {"id": "123"}},
        }
        self.body = "\n".join(f"{j}. " + "word " * 55 for j in range(1, 11))

    def score(self, body=None, ev=None, call=None):
        return fields(
            compact(self.gold["evidence"] if ev is None else ev)
            + "\n"
            + (self.body if body is None else body)
            + "\nNEXT_CALL: "
            + compact(self.gold["call"] if call is None else call),
            self.gold,
            Tok(),
        )

    def test_facts_and_contract(self):
        good = self.score()
        self.assertEqual((good["joint"], reward(good)), (1, 1))
        short = self.score(body="1. Hello")
        self.assertEqual((short["call"], short["format"], short["joint"]), (1, 0, 0))
        self.assertEqual(reward(short), 0.75)
        wrong = self.score(ev={"user_turns": 2, "prior_calls": ["a"]})
        self.assertEqual((wrong["facts"], wrong["joint"], reward(wrong)), (0, 0, 0.625))
        wrong = self.score(call={"name": "x", "arguments": {"id": "122"}})
        self.assertEqual((wrong["call"], wrong["tool"], reward(wrong)), (0, 1, 0.375))
        self.assertFalse(self.score(body=self.body.replace("10. ", "9. "))["sections"])
        self.assertFalse(fields("bad JSON", self.gold, Tok())["joint"])

    def test_fractional_signal(self):
        fail = self.score(call={})
        partial = self.score(body="")
        complete = self.score()
        self.assertEqual(different([0.25, 0.25, 0.25, 0.25]), 0)
        s = signal(
            [fail] * 4 + [partial] * 3 + [complete] + [fail, partial, partial, fail]
        )
        self.assertEqual((s["mixed"], s["mixed_joint"], s["mixed_call"]), (2, 1, 1))
        self.assertEqual(s["rewards"], "333366683663")

    def test_threshold_gate(self):
        init = {"joint": 0.1, "call": 0.6}
        points = [
            {"step": k, "joint": 0.15, "call": 0.58, "tokens": 512} for k in CHECKS
        ]
        self.assertTrue(passes(init, points[0], 5))
        self.assertEqual(confirmed(init, points, 5), 40)
        points[1]["call"] = 0.579
        points[2]["tokens"] = 511
        self.assertEqual(confirmed(init, points, 5), 100)
        self.assertEqual(confirmed(init, points, 10), 0)

    def test_missing_seed_no_ratio(self):
        gates = [
            {"arm": a, "gpu_h": n, "seed": s, "gain_pp": 5, "step": 20}
            for s in range(3)
            for a, n in [("verl", 4), ("yu", 3)]
        ]
        self.assertEqual(costs(gates)[-1]["saved_h"], 3)
        gates[-1].update(gpu_h="", step="")
        c = costs(gates)
        self.assertFalse(any(t["seed"] == "all" for t in c))
        self.assertEqual(c[-1]["ratio"], "")


if __name__ == "__main__":
    unittest.main()
