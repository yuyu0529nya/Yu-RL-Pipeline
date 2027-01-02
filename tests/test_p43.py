"""Check the long comparison protocol separately from GPU results."""

import unittest
from pathlib import Path

from experiments.p43_eval import confirmed, schedule
from experiments.p43_replay import check_job, protocol, transitions, windows
from experiments.p43_train import REPORT as LONG_REPORT
from experiments.p43_train import argv
from experiments.p211_route import rate
from experiments.p421_plan import FORMAL, REPORT, SEEDS, Config, command, read
from experiments.p421_replay import load_csv


class LongComparison(unittest.TestCase):
    def test_paired_endpoint_scoring(self):
        observed = [r for r in load_csv(LONG_REPORT, "eval") if r["step"] == "200"]
        overall = {r["metric"]: r for r in transitions(observed) if r["seed"] == "all"}
        for metric in ("joint", "call"):
            row = overall[metric]
            self.assertEqual(row["count"], 2310)
            self.assertEqual(
                row["fast"] - row["verl"], row["improved"] - row["regressed"]
            )
        # An identical generation on the same prefix must score identically.
        observed[-1]["call"] = str(1 - int(observed[-1]["call"]))
        with self.assertRaises(AssertionError):
            list(transitions(observed))

    def test_nonoverlapping_training_windows(self):
        records = {
            name: {
                "steps": [
                    dict(mixed=step // 20, seconds=1 + seed, tokens=96 * (step + 1))
                    for step in range(200)
                ]
            }
            for seed, letter in enumerate("abc")
            for name in ("verl_" + letter, "fast_" + letter)
        }
        rows = list(windows(records))
        self.assertEqual(len(rows), 20)
        self.assertEqual(rows[0]["mean_len"], 10.5)
        self.assertEqual(rows[-1]["mean_len"], 190.5)
        self.assertEqual(rows[-1]["effective_s"], 9 / 2)
        self.assertEqual(rows[-1]["effective"], 9 / 24)
        self.assertEqual(sum(r["groups"] for r in rows), 28800)

    def test_protocol_and_long_audit(self):
        protocol()
        # Simulated rows are used only to test the checker, never saved as results.
        data = read(REPORT / "verl_a_audit.json")
        with self.assertRaises(AssertionError):
            check_job("verl_a", data)
        data["steps"] = [
            dict(data["steps"][i % 24], step=i + 1, lr=rate(i, 200)) for i in range(200)
        ]
        data["outer"] = data["wall"] = sum(x["seconds"] for x in data["steps"]) + 80
        for k in range(20, 201, 20):
            data["hashes"][f"checkpoint_{k}"] = "0" * 64
        self.assertEqual(check_job("verl_a", data)["steps"], 200)
        data["steps"][-1]["lr"] = 8e-5
        with self.assertRaises(AssertionError):
            check_job("verl_a", data)

    def test_same_runner_and_order(self):
        cfg = Config(2, 16, 16, packed=True, fused="triton", prefetch=True)
        for name in FORMAL:
            seed = SEEDS["abc".index(name[-1])]
            cmd = command(name, cfg, seed, 24)
            cmd[2] = "results/p43/" + name
            if name.startswith("fast"):
                cmd[1] = "experiments/p43_yu.sh"
                cmd[4] = "200"
            else:
                cmd[5] = "200"
            self.assertEqual(argv(name, cfg), cmd)
        self.assertEqual(
            Path("experiments/p43_yu.sh").read_text(),
            Path("experiments/p34_job.sh").read_text().replace("^(2|24)$", "^200$"),
        )

    def test_cold_reversal(self):
        self.assertEqual(len(schedule("curve")), 60)
        self.assertEqual(schedule("reverse"), list(reversed(schedule("curve")[-6:])))
        self.assertEqual(len(set(schedule("curve"))), 60)

    def test_confirmation_needs_both_metrics_twice(self):
        rows = [
            dict(step=step, call=call, joint=joint, train_gpu_h=step / 20)
            for step, call, joint in [
                (20, 0.80, 0.50),
                (40, 0.79, 0.51),
                (60, 0.82, 0.50),
                (80, 0.83, 0.49),
                (100, 0.80, 0.50),
                (120, 0.82, 0.52),
            ]
        ]
        self.assertIsNone(confirmed(rows[:-1]))
        self.assertIsNone(confirmed([rows[0], rows[2]]))
        self.assertEqual(confirmed(rows), rows[-1])
