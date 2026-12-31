"""P2-9 regressions for paired endpoints, cost accounting and reproducibility."""

import unittest

from experiments.p27_task import SEEDS, STEPS
from experiments.p29_metrics import (
    ARMS,
    CASES,
    _endpoints,
    cost,
    determinism,
    stress_summary,
    tables,
    verdict,
)


def evaluation():
    rows = []
    for arm in ARMS:
        for s in SEEDS:
            for i in CASES:
                old = i < 437
                check = {192: "calls", 193: "both", 194: "invalid", 195: "turns"}.get(
                    i, "ok"
                )
                call = int(arm != "data" or i != 196)
                rows.append(
                    {
                        "arm": arm,
                        "seed": s,
                        "step": STEPS,
                        "case": i,
                        "task": i % 7 if old else 10 + i % 12,
                        "split": "old" if old else "new",
                        "sha": "f" * 64,
                        "tokens": 512,
                        "call": call,
                        "format": 1,
                        "history_check": check,
                        "facts": int(check == "ok"),
                        "joint": int(check == "ok") * call,
                    }
                )
    return rows


def jobs():
    return [
        {"arm": arm, "seed": s, "steps": STEPS, "seconds": t, "monitor_s": t * 1.1}
        for s in SEEDS
        for arm, t in zip(ARMS, [1200, 600, 700, 600, 800])
    ]


def csv_rows(rows):
    return [{k: str(v) for k, v in r.items()} for r in rows]


class P29Metrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = evaluation()
        cls.stress = [
            {
                "arm": r["arm"],
                "seed": r["seed"],
                "case": r["case"],
                "task": r["task"],
                "turns": 2,
                "changed_turns": 3,
                "prediction": a,
                "changed_prediction": b,
            }
            for r in cls.rows
            if r["case"] < 940
            for a, b in [
                {192: (1, 2), 193: (2, 2), 194: ("invalid", 3)}.get(r["case"], (2, 3))
            ]
        ]

    def test_csv_roundtrip_and_paired_arms(self):
        raw, decision = tables(self.rows, jobs(), self.rows, self.stress, draws=20)
        self.assertTrue(decision["passed"])
        replay = tables(
            csv_rows(self.rows),
            csv_rows(jobs()),
            csv_rows(self.rows),
            csv_rows(self.stress),
            draws=20,
        )
        self.assertEqual((raw, decision), replay)
        self.assertEqual(len(raw["paired_tasks"]), 4 * 3 * 3 * 19)
        self.assertEqual(len(raw["paired_seeds"]), 4 * 3 * 3 * 3)
        self.assertEqual(sum(r["primary"] for r in raw["intervals"]), 2)
        for r in raw["intervals"]:
            self.assertEqual(
                r["n"], 3 * {"all": 770, "old": 245, "new": 525}[r["split"]]
            )
            self.assertEqual(r["loss"], 0)
            gain = (
                3
                if r["reference"] == "data"
                and r["metric"] != "count"
                and r["split"] != "new"
                else 0
            )
            self.assertEqual(r["gain"], gain)
            self.assertEqual(r["yu_hits"] - r["ref_hits"], gain)
        row = next(
            r
            for r in raw["curve"]
            if r["seed"] == "all" and r["arm"] == "yu" and r["split"] == "all"
        )
        self.assertEqual(row["count_hits"], 3 * (770 - 3))
        self.assertEqual(row["hits"], 3 * (770 - 4))
        self.assertEqual(
            row["count_hits"] + row["turn_errors"] + row["invalid"], row["n"]
        )

    def test_score_agreement_cannot_override_digest_mismatch(self):
        changed = [{**self.rows[0], "sha": "b" * 64}, *self.rows[1:]]
        repeat = determinism(self.rows, list(reversed(changed)))
        a = next(r for r in repeat if r["arm"] == "verl" and r["seed"] == "all")
        self.assertEqual((a["n"], a["equal"], a["changed"]), (2310, 2309, 1))
        with self.assertRaises(AssertionError):
            determinism(self.rows, changed[:-1])
        with self.assertRaises(AssertionError):
            determinism(self.rows, [self.rows[1], *self.rows[1:]])
        with self.assertRaises(AssertionError):
            determinism(self.rows, [{**self.rows[0], "tokens": 1}, *self.rows[1:]])

    def test_strict_quality_and_both_costs(self):
        stats = [
            {"reference": "verl", "split": "all", "metric": m, "lo": -1.999}
            for m in ("call", "joint")
        ]
        stats += [
            {**stats[0], "reference": "stock", "lo": -20},
            {**stats[0], "split": "new", "lo": -20},
        ]
        repeat = determinism(self.rows, self.rows)
        ledger = cost(jobs())
        self.assertTrue(verdict(stats, ledger, repeat)["passed"])
        stats[0]["lo"] = -2.0
        self.assertFalse(verdict(stats, ledger, repeat)["noninferior"])
        stats[0]["lo"] = -1.9
        job = next(
            r
            for r in ledger
            if r["reference"] == "verl" and r["seed"] == "all" and r["scope"] == "job"
        )
        job["fraction"] = 0.499
        self.assertFalse(verdict(stats, ledger, repeat)["halved"])
        job["fraction"] = 0.5
        next(r for r in repeat if r["arm"] == "yu" and r["seed"] == "all")["equal"] -= 1
        self.assertFalse(verdict(stats, ledger, repeat)["passed"])

    def test_stress_delta_and_correct_pair_are_different(self):
        rows = stress_summary(self.stress, self.rows)
        for r in rows:
            k = 3 if r["seed"] == "all" else 1
            self.assertEqual(
                (r["n"], r["plus_one"], r["both"]), (748 * k, 746 * k, 745 * k)
            )
            self.assertEqual(
                (r["invalid"], r["unchanged"], r["loss"], r["gain"]), (k, k, k, k)
            )
        with self.assertRaises(AssertionError):
            stress_summary(
                [{**self.stress[0], "changed_turns": 4}, *self.stress[1:]], self.rows
            )

    def test_duplicate_case_or_job(self):
        with self.assertRaises(AssertionError):
            _endpoints([self.rows[1], *self.rows[1:]])
        with self.assertRaises(AssertionError):
            cost([jobs()[1], *jobs()[1:]])
        with self.assertRaises(AssertionError):
            cost([{**jobs()[0], "steps": 199}, *jobs()[1:]])

    def test_cost_ratio_uses_sums(self):
        records = jobs()
        records[0].update(seconds=600, monitor_s=1200)
        pooled = next(
            r
            for r in cost(records)
            if r["reference"] == "verl" and r["scope"] == "steps" and r["seed"] == "all"
        )
        self.assertEqual(
            (pooled["ref_gpu_h"], pooled["yu_gpu_h"], pooled["saved_h"]),
            (5.0, 3.0, 2.0),
        )
        self.assertAlmostEqual(pooled["fraction"], 0.4)


if __name__ == "__main__":
    unittest.main()
