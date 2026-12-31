import json
import tempfile
import unittest
from pathlib import Path

from experiments.p5_checkpoint import read, write
from experiments.p5_monitor import devices, status, summarize
from experiments.p5_report import OUT, audit


class ProgressTests(unittest.TestCase):
    def test_live_gpu_line(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "gpu.csv"
            p.write_text(
                "timestamp, 1, 95, 145, 12\ntimestamp, 1, 0, 149, 9\npartial, 1, "
            )
            self.assertEqual(
                devices(p), {"1": {"samples": 2, "busy_sum": 95, "peak_mib": 149}}
            )
            p.write_text("timestamp, 1, 110, 145, 12\n")
            with self.assertRaisesRegex(ValueError, "sample"):
                devices(p)

    def test_only_committed_steps_affect_progress(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write(root / "config.json", {"steps": 6})
            event = {"time": 10, "event": "ready", "attempt": 1}
            write(root / "status.json", event)
            (root / ".pending-000001-temp").mkdir()
            self.assertTrue(status(root, 30, now=45)["stale"])
            child = root / "step-000001"
            child.mkdir()
            write(child / "manifest.json", {})
            write(
                child / "record.json",
                {
                    "step": 1,
                    "answers": [[4, 0, 150, "digest"]],
                    "seconds": 3,
                    "effective": 1,
                    "tail": 0.4,
                    "gen": 2.5,
                },
            )
            row = status(root, 30, now=25)
            self.assertEqual(
                (row["committed"], row["pending"], row["tok_s"]), (1, 1, 50)
            )
            self.assertFalse(row["stale"])
            write(root / "status.json", dict(event, event="interrupted"))
            self.assertFalse(status(root, 30, now=90)["stale"])

    def test_p95_and_throughput_are_pooled(self):
        rows = [
            {
                "seconds": x,
                "gen": 0.5,
                "tail": 0.1,
                "effective": 1,
                "answers": [[1, 0, 25, "hash"]],
            }
            for x in [1] * 18 + [2, 5]
        ]
        report = summarize(rows)
        self.assertEqual(report["p95_s"], 2)
        self.assertEqual(report["tok_s"], 20)


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.cfg = read(OUT / "config.json")
        self.jobs = read(OUT / "attempts.json")
        self.rows = [
            json.loads(r) for r in (OUT / "steps.jsonl").read_text().splitlines()
        ]

    def check(self):
        return audit(self.cfg, self.jobs, self.rows)

    def test_restart_counts_only_accepted_work(self):
        result = self.check()
        self.assertEqual(result["full"]["matching_answers"], 576)
        self.assertEqual(result["after_restart"]["matching_answers"], 288)
        self.assertEqual(result["recomputed_uncommitted"]["matching_answers"], 96)
        self.assertEqual(result["control"]["tokens"], result["restart"]["tokens"])

    def test_matching_norm_is_insufficient(self):
        self.rows[-1]["clipped_gradient"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "trajectory"):
            self.check()

    def test_stream_restore_disagreement(self):
        self.jobs["resume"]["events"]["restored-000003"]["streams"].reverse()
        self.jobs["resume"]["events"]["restored-000003"]["streams"][0] = "0" * 64
        with self.assertRaisesRegex(ValueError, "restored state"):
            self.check()

    def test_uncommitted_answers_must_replay(self):
        next(x for x in self.rows if x["job"] == "pending")["answers"][0][3] = "b" * 64
        with self.assertRaisesRegex(ValueError, "trajectory"):
            self.check()

    def test_duplicate_commits_rejected(self):
        self.rows[-1] = self.rows[-2].copy()
        with self.assertRaisesRegex(ValueError, "noncontiguous"):
            self.check()

    def test_failed_attempt_cannot_be_reported_as_success(self):
        self.jobs["fault"]["exit"] = 0
        with self.assertRaisesRegex(ValueError, "unexpected exit"):
            self.check()


if __name__ == "__main__":
    unittest.main()
