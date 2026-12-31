"""CPU-only tests for P2-10, including CSV round trips and invalid pair rejection."""

import unittest

from experiments import p29_metrics as previous
from experiments import p210_metrics as metrics
from experiments.p27_task import SEEDS, STEPS
from experiments.p28_plan import CHECKS


def predictions():
    for arm in metrics.ARMS:
        for seed in SEEDS:
            for step in CHECKS:
                for i in metrics.CASES:
                    turns = 1 + i % 5
                    error = {
                        192: "turns",
                        193: "invalid",
                        194: "calls",
                        195: "both",
                    }.get(i, "ok")
                    facts = int(error == "ok")
                    count = (
                        "invalid"
                        if error == "invalid"
                        else turns + int(error in ("turns", "both"))
                    )
                    call = int(arm == "yu" or step == STEPS)
                    yield {
                        "arm": arm,
                        "seed": seed,
                        "step": step,
                        "case": i,
                        "turns": turns,
                        "task": i % 7 if i < 437 else 10 + i % 12,
                        "split": "old" if i < 437 else "new",
                        "history_check": error,
                        "prediction": count,
                        "facts": facts,
                        "format": 1,
                        "tokens": 620,
                        "call": call,
                        "joint": call * facts,
                        "sha": "f" * 64,
                    }


def stress(rows):
    for r in rows:
        if r["case"] < 940:
            i = r["case"]
            change = {192: r["turns"] + 2, 194: r["turns"], 195: "invalid"}.get(
                i, r["turns"] + 1
            )
            yield {**r, "changed_turns": r["turns"] + 1, "changed_prediction": change}


def csv_values(rows):
    return [{k: str(v) for k, v in r.items()} for r in rows]


class P210Metrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evals = list(predictions())
        cls.jobs = [
            {"arm": a, "seed": s, "seconds": n, "monitor_s": n * 1.1, "steps": STEPS}
            for s in SEEDS
            for a, n in (("verl", 1200), ("yu", 600))
        ]
        cls.end = [r for r in cls.evals if r["step"] == STEPS]
        cls.stress = list(stress(cls.end))
        cls.report, cls.decision = metrics.tables(
            cls.evals, cls.jobs, cls.end[::-1], cls.stress, draws=20
        )

    def test_metrics_and_csv_replay(self):
        replay = metrics.tables(
            *(csv_values(b) for b in [self.evals, self.jobs, self.end, self.stress]),
            draws=20,
        )
        self.assertEqual(replay, (self.report, self.decision))
        self.assertTrue(self.decision["passed"])
        self.assertEqual(self.decision["savings"], {"steps": 0.5, "job": 0.5})
        self.assertEqual(self.decision["lower_pp"], {"joint": 0.0, "call": 0.0})
        self.assertEqual(len(self.report["curve"]), 7 * 2 * 3 * 4)
        self.assertEqual(len(self.report["paired_seeds"]), 3 * 3 * 3)
        self.assertEqual(len(self.report["paired_tasks"]), 3 * 3 * 19)
        self.assertEqual(sum(r["primary"] for r in self.report["intervals"]), 2)
        self.assertEqual({r["reference"] for r in self.report["intervals"]}, {"verl"})
        self.assertEqual(previous.ARMS, ("verl", "yu", "data", "lr", "stock"))

    def test_actual_turn_buckets_and_correct_response_delta(self):
        for arm in metrics.ARMS:
            for seed in metrics.SEED_ROWS:
                k = 3 if seed == "all" else 1
                b = {
                    r["turns"]: r
                    for r in self.report["by_count"]
                    if r["arm"] == arm and r["seed"] == seed
                }
                self.assertEqual(b["4+"]["n"], 308 * k)
                self.assertEqual(b["all"]["correct"], 767 * k)
                self.assertEqual(sum(b[t]["n"] for t in metrics.BUCKETS), 770 * k)
                row = next(
                    r
                    for r in self.report["stress_summary"]
                    if r["arm"] == arm and r["seed"] == seed
                )
                self.assertEqual(
                    (row["n"], row["gain"], row["loss"], row["invalid"]),
                    (748 * k, k, k, 2 * k),
                )
                self.assertEqual(
                    (row["both"], row["plus_one"], row["unchanged"]),
                    (744 * k, 745 * k, k),
                )
                parts = [
                    r
                    for r in self.report["stress_by_count"]
                    if r["arm"] == arm and r["seed"] == seed
                ]
                self.assertEqual({r["turns"] for r in parts}, set(metrics.BUCKETS))
                for name in (
                    "n",
                    "both",
                    "plus_one",
                    "unchanged",
                    "gain",
                    "loss",
                    "invalid",
                ):
                    self.assertEqual(sum(r[name] for r in parts), row[name])

    def test_quality_strict_cost_inclusive(self):
        intervals = csv_values(self.report["intervals"])
        costs = csv_values(self.report["cost"])
        cold = csv_values(self.report["determinism"])
        self.assertTrue(metrics.verdict(intervals, costs, cold)["passed"])
        for metric in ("joint", "call"):
            r = next(
                x for x in intervals if x["metric"] == metric and x["split"] == "all"
            )
            r["lo"] = "-2"
            self.assertFalse(metrics.verdict(intervals, costs, cold)["passed"])
            r["lo"] = "-1.999"
        for scope in ("steps", "job"):
            r = next(x for x in costs if x["scope"] == scope and x["seed"] == "all")
            r["fraction"] = "0.499"
            self.assertFalse(metrics.verdict(intervals, costs, cold)["passed"])
            r["fraction"] = "0.5"
        self.assertTrue(metrics.verdict(intervals, costs, cold)["passed"])

    def test_cold_order_and_digest(self):
        cold = metrics.determinism(
            self.end, [{**self.end[0], "sha": "b" * 64}, *self.end[1:]]
        )
        verdict = metrics.verdict(self.report["intervals"], self.report["cost"], cold)
        self.assertFalse(verdict["deterministic"])
        self.assertFalse(verdict["passed"])
        self.assertEqual(sum(r["changed"] for r in cold if r["seed"] == "all"), 1)
        for bad in [
            self.end[1:],
            [self.end[1], *self.end[1:]],
            [{**self.end[0], "prediction": 1}, *self.end[1:]],
        ]:
            with self.assertRaises(AssertionError):
                metrics.determinism(self.end, bad)

    def test_missing_checkpoint_and_cross_arm_injection(self):
        for data in [
            self.evals[770:],
            [self.evals[1], *self.evals[1:]],
            [{**self.evals[0], "arm": "stock"}, *self.evals[1:]],
        ]:
            with self.assertRaises(AssertionError):
                metrics._endpoints(data)
        for jobs in [
            self.jobs[:-1],
            self.jobs + self.jobs[:1],
            [{**self.jobs[0], "steps": 199}, *self.jobs[1:]],
        ]:
            with self.assertRaises(AssertionError):
                metrics.cost(jobs)

    def test_stress_requires_each_first_pass_prediction_and_correct_label(self):
        for replacement in [
            self.stress[1],
            {**self.stress[0], "prediction": 1},
            {**self.stress[0], "changed_turns": 20},
        ]:
            with self.assertRaises(AssertionError):
                metrics.stress_tables([replacement, *self.stress[1:]], self.end)


if __name__ == "__main__":
    unittest.main()
