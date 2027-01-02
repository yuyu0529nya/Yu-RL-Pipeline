import unittest
from decimal import Decimal

from experiments.p44_diagnostics import baseline_changes, group_stats
from experiments.p44_eval import schedule
from experiments.p44_replay import inputs, normalized, paired_interval, quality
from experiments.p44_task import REPORT, fields, final
from experiments.p44_train import args_for
from experiments.p421_plan import FORMAL, SEEDS, Config, read


class Transfer(unittest.TestCase):
    def test_answer_groups_reconcile_to_training_audits(self):
        records = {name: read(REPORT / f"{name}_audit.json") for name in FORMAL}
        groups = group_stats(records)["groups_by_hits"]
        for prefix, counts in groups.items():
            self.assertEqual(sum(counts), 24 * 24 * 3)
            steps = [
                r
                for job, b in records.items()
                if job.startswith(prefix)
                for r in b["steps"]
            ]
            self.assertEqual(sum(counts[1:4]), sum(r["mixed"] for r in steps))
        records["fast_a"]["steps"][0]["mixed"] += 1
        with self.assertRaises(AssertionError):
            group_stats(records)

    def test_prepared_orders_and_plugin(self):
        cfg = inputs()
        cmd = args_for("verl_a", SEEDS[0], 24, cfg)
        self.assertEqual(normalized(cmd)[-1], "experiments/p44_data.py")
        cmd[-1] = cmd[-1].replace("p44_data", "p27_data")
        with self.assertRaises(AssertionError):
            normalized(cmd)

    def test_replay_rejects_inconsistent_scores(self):
        rows = [
            dict(
                mode=mode,
                job=name,
                case=str(i),
                tokens="12",
                correct="1",
                parsed="1",
                sha="0" * 64,
            )
            for mode in ("primary", "reverse")
            for name, _ in schedule(mode)
            for i in range(1319)
        ]
        self.assertEqual(quality(rows)[2], 7 * 1319)
        rows[-1]["correct"] = "0"
        self.assertEqual(baseline_changes(rows)["fast"]["correct_to_correct"], 3957)
        with self.assertRaises(AssertionError):
            quality(rows)
        with self.assertRaises(AssertionError):
            quality(rows[:-1])
        rows[0]["correct"] = rows[0]["parsed"] = "0"
        self.assertEqual(baseline_changes(rows)["verl"]["unparsed_to_correct"], 3)

    def test_interval_pairs_questions_and_excludes_reverse_pass(self):
        rows = [
            dict(
                mode=mode,
                job=name,
                case=i,
                correct=int(name.startswith("fast_") == (mode == "primary")),
            )
            for mode in ("primary", "reverse")
            for name in FORMAL
            for i in range(1319)
        ]
        self.assertEqual(
            paired_interval(rows, draws=40),
            dict(draws=40, delta_pp=100, lo95=100, hi95=100),
        )
        for row in rows:
            row["correct"] = row["case"] % 2
        self.assertEqual(
            paired_interval(rows, draws=40), dict(draws=40, delta_pp=0, lo95=0, hi95=0)
        )

    def test_strict_answer(self):
        for text in ("#### -1,254", "details\n#### -1254.00\n", " #### -1254 "):
            self.assertEqual(final(text), Decimal(-1254))
            self.assertEqual(
                fields(text, dict(answer="-1254")), dict(parsed=1, correct=1)
            )
        for text in (
            "",
            "-1254",
            "#### -1,25,4",
            "#### -1254 USD",
            "#### nan",
            "#### -1254\nOther words",
            "#### 5e3",
        ):
            self.assertIsNone(final(text))
        self.assertEqual(
            fields("#### 1254", dict(answer="-1254")), dict(parsed=1, correct=0)
        )

    def test_protocol(self):
        cfg = Config(2, 16, 16, packed=True, fused="triton", prefetch=True)
        for n in [2, 24]:
            for seed in SEEDS:
                left = args_for("verl_a", seed, n, cfg)
                right = args_for("fast_a", seed, n, cfg)
                self.assertEqual(
                    left[3:6], [f"long/p44/{seed}.json", str(seed - 271000), str(n)]
                )
                self.assertEqual(right[3:], [str(seed), str(n)])
                self.assertTrue(set(cfg.overrides()).issubset(set(left)))
                self.assertTrue(
                    all(x.endswith("experiments/p44_data.py") for x in left[-2:])
                )
        self.assertEqual(schedule("primary")[0], ("initial", 0))
        self.assertEqual(len(schedule("primary")), len(FORMAL) + 1)
        self.assertEqual(schedule("primary")[::-1], schedule("reverse"))
