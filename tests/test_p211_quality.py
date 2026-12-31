"""Paired historical, matched control, and primary P2-11 endpoint checks."""

import unittest

from experiments import p211_quality as q
from experiments.p29_metrics import verdict


def generate(modes):
    for mode in modes:
        for name, k in q.schedule(mode):
            arm, seed = name.removeprefix("previous_").split("_")
            for i in q.old.CASES:
                count = 1 + i % 5
                if mode == "primary_stress":
                    count += int(i < 940)
                error = mode == "prior" and count == 1 and arm == "yu"
                hit = (i % 10) < {"verl": 6, "yu": 6, "iid": 8}[arm]
                row = {
                    "arm": arm,
                    "seed": seed,
                    "step": k,
                    "mode": mode,
                    "case": i,
                    "task": i % 7 if i < 437 else 20 + i % 12,
                    "split": "old" if i < 437 else "new",
                    "turns": count,
                    "pass": 1,
                    "tokens": 690,
                    "adapter": f"{name}/{k}",
                    "prediction": count + int(error),
                    "history_check": "turns" if error else "ok",
                    "facts": int(not error),
                    "call": int(hit),
                    "format": 1,
                    "joint": int(hit and not error),
                    "sha": "f" * 64,
                }
                yield {kk: str(v) for kk, v in row.items()}


def one(rows, **kwargs):
    matches = [r for r in rows if all(r[k] == v for k, v in kwargs.items())]
    assert len(matches) == 1
    return matches[0]


class QualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = list(generate(("primary", "curve")))
        cls.repeat = list(generate(("primary_cold",)))
        cls.repeat[next(i for i, r in enumerate(cls.repeat) if r["arm"] == "iid")][
            "sha"
        ] = "e" * 64
        cls.stress = list(generate(("primary_stress",)))
        cls.prior = list(generate(("prior",)))
        cls.out = q.tables(cls.data, cls.repeat, cls.stress, cls.prior, draws=20)

    def test_primary_isolated_from_better_control_and_cold_mismatch(self):
        report = self.out
        self.assertEqual(sum(r["primary"] for r in report["intervals"]), 2)
        self.assertEqual({r["reference"] for r in report["intervals"]}, {"verl"})
        self.assertEqual(
            one(report["determinism"], arm="iid", seed="all")["changed"], 1
        )
        cost = [
            {"reference": "verl", "seed": "all", "scope": scope, "fraction": 0.50}
            for scope in ("job", "steps")
        ]
        self.assertTrue(
            verdict(report["intervals"], cost, report["determinism"])["passed"]
        )
        self.assertEqual(len(report["paired_seeds"]), 27)
        self.assertEqual(len(report["paired_tasks"]), 171)
        self.assertEqual(len(report["secondary_seeds"]), 54)
        self.assertEqual(len(report["secondary_tasks"]), 342)
        self.assertEqual(len(report["secondary_intervals"]), 18)
        for r in report["secondary_intervals"]:
            self.assertEqual(r["primary"], 0)
            self.assertNotIn("yu_hits", r)
            if r["metric"] == "joint" and r["split"] == "all":
                self.assertEqual(r["n"], 2310)
                self.assertAlmostEqual(r["pp"], 20 if r["candidate"] == "iid" else -20)
        self.assertEqual({r["arm"] for r in self.data}, set(q.ARMS))

    def test_edited_cases_are_paired_once(self):
        self.assertEqual(len(self.out["stress"]), 748 * 9)
        self.assertEqual(len(self.out["stress_summary"]), 12)
        self.assertEqual(len(self.out["stress_by_count"]), 48)
        for a in q.ARMS:
            r = one(self.out["stress_summary"], arm=a, seed="all")
            self.assertEqual((r["both"], r["plus_one"], r["n"]), (2244,) * 3)
        self.assertEqual(len(self.out["curve"]), 3 * 7 * 3 * 4)
        self.assertEqual(len(self.out["by_count"]), 3 * 4 * 5)
        self.assertEqual(len(self.out["count_curve"]), 3 * 7 * 4 * 5)

    def test_prior_correct_seed_and_reference(self):
        self.assertEqual(len(self.out["prior_by_count"]), 2 * 4 * 5)
        for a in q.ARMS:
            r = one(
                self.out["prior_changes"], arm=a, seed="all", turns="1", metric="count"
            )
            self.assertEqual(r["prior_arm"], "verl" if a == "verl" else "yu")
            self.assertEqual(r["gain"], 0 if a == "verl" else 462)
            self.assertEqual(r["pp"], 0 if a == "verl" else 100)
        self.assertEqual(
            one(
                self.out["prior_changes"],
                arm="iid",
                seed="271000",
                turns="1",
                metric="count",
            )["n"],
            154,
        )

    def test_invalid_modes_and_edited_metadata(self):
        row = self.data[0]
        for bad in (
            dict(row, mode="prior"),
            dict(row, step="20"),
            dict(row, prediction="0"),
            dict(row, **{"pass": "2"}),
        ):
            with self.assertRaises(AssertionError):
                q._validate([bad], ("primary",), {})
        with self.assertRaises(AssertionError):
            q._validate([row, row], ("primary",), {})
        meta = {}
        q._validate(self.data, ("primary", "curve"), meta)
        for name, records in [("prior", self.prior), ("primary_stress", self.stress)]:
            with self.assertRaises(AssertionError):
                q._validate(
                    [dict(records[0], task="wrong"), *records[1:]], (name,), meta
                )
        with self.assertRaises(AssertionError):
            q._validate(self.repeat[:-1], ("primary_cold",), meta)
