"""Offline checks for P4-2.1. No GPU access or imported framework needed."""

import tempfile
import unittest
from pathlib import Path

from experiments.p421_eval import schedule
from experiments.p421_plan import FIRST, FORMAL, PILOTS, SEEDS, Config, command, seal
from experiments.p421_search import PACKED, extensions, ranking
from experiments.p421_stats import compare, number, summary


class Tuning(unittest.TestCase):
    def test_final_replay_summation_precision(self):
        from experiments.p421_replay import verify_totals

        expected = dict(steps=144, delta=-0.319155230377163)
        verify_totals(dict(steps=144, delta=-0.3191552303771772), expected)
        for changed in [
            dict(steps=144, delta=-0.319154),
            dict(steps=143, delta=expected["delta"]),
            dict(steps=144.0, delta=expected["delta"]),
            dict(steps=144, delta=float("nan")),
        ]:
            with self.assertRaises(AssertionError):
                verify_totals(changed, expected)

    def test_no_label_or_training_changes(self):
        grid = {**FIRST, **PACKED}
        choices = list(grid.values())
        self.assertEqual(len(choices), len(set(choices)))
        for item in choices:
            extra = list(extensions(item, choices).values())
            self.assertTrue(set(extra).isdisjoint(choices))
            for config in [item] + extra:
                for opt in config.overrides():
                    key = opt.partition("=")[0]
                    self.assertTrue(key.startswith("actor_rollout_ref."))
                    self.assertNotRegex(
                        key,
                        r"optim\.|seed|temperature|sampling|response_length|\.n$|loss_|\.kl_|ppo_mini|weight_decay|lora_|grad_clip",
                    )
                self.assertEqual(16 % config.update, 0)
                self.assertEqual(16 % config.logprob, 0)

    def test_formal(self):
        self.assertEqual(len(set(FORMAL)), 6)
        self.assertTrue(set(PILOTS).isdisjoint({s - 271000 for s in SEEDS}))
        for i, letter in enumerate("abc"):
            name = "verl_" + letter
            v = command(name, Config(), SEEDS[i], 24)
            self.assertTrue(v[3].endswith("/" + str(SEEDS[i]) + ".json"))
            self.assertEqual(v[4], str(SEEDS[i] - 271000))
            y = command("fast_" + letter, None, SEEDS[i], 24)
            self.assertEqual(
                y[-4:], ["native", "dense", "gate+vocab+final", "shared+head"]
            )
            self.assertEqual(v[5], y[4])
        self.assertEqual(schedule("reverse"), list(reversed(schedule("quality"))))

    def test_unrelated_seed(self):
        with self.assertRaises(AssertionError):
            command("verl_a", Config(), 42, 24)
        with self.assertRaises(AssertionError):
            command("fast_a", None, 173, 24)

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "record.json"
            seal(p, {"a": 1})
            seal(p, {"a": 1})
            with self.assertRaises(ValueError):
                seal(p, {"a": 2})

    def test_finite_metrics(self):
        self.assertEqual(
            number("step:42 - actor/lr:np.float64(8e-05)", "actor/lr"), 8e-5
        )
        for s in ("x:NaN", "x:1e999", "other_x:1.4"):
            with self.assertRaises(ValueError):
                number(s, "x")

    def test_pooled_throughput_and_p95(self):
        def b(n, sec, wall):
            return {
                "steps": [
                    {"seconds": sec, "gen": 1, "tokens": n, "old": "", "update": ""}
                ],
                "wall": wall,
                "peak_gib": 19,
                "job_busy": 55,
            }

        a = summary([b(100, 10, 15), b(300, 6, 10)])
        self.assertEqual(a["loop_tps"], 25)
        self.assertEqual(a["job_tps"], 16)
        self.assertEqual(a["p95_s"], 10)
        self.assertAlmostEqual(a["job_gpu_h"], 25 / 600)
        a["effective_s"] = 2
        c = compare(a, dict(a, job_tps=32, job_gpu_h=a["job_gpu_h"] / 2))
        self.assertEqual(c["job_ratio"], 2)
        self.assertEqual(c["fixed_steps_saved"], 0.5)
        self.assertEqual(c["loop_ratio"], 1)
        with self.assertRaises(AssertionError):
            summary([b(999, 5, 4)])

    def test_ranking_has_no_eval_input(self):
        a = dict(job="a", step_s=2, loop_tps=10, quality=1)
        b = dict(job="b", step_s=3, loop_tps=11, quality=0)
        self.assertEqual(ranking([a, b]), [b, a])
