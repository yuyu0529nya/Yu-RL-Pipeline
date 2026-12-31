"""Synthetic CPU negatives for portable P2-10 checks."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments import p210_verify as audit
from experiments.p23_plan import sha


class PortableAudit(unittest.TestCase):
    def test_manifest_has_exact_coverage(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "counts.csv"
            path.write_text("a,b\n1,2\n")
            manifest = root / "checks.sha256"
            line = f"{sha(path)}  counts.csv\n"
            manifest.write_text(line)
            audit.verify_files(root)
            manifest.write_text(line * 2)
            with self.assertRaises(AssertionError):
                audit.verify_files(root)
            manifest.write_text(line)
            (root / "extra.json").write_text("{}")
            with self.assertRaises(AssertionError):
                audit.verify_files(root)
            with patch.object(audit, "OUT", root):
                audit.audit("counts", [{"a": 1, "b": 2}])
                with self.assertRaises(AssertionError):
                    audit.audit("counts", [{"a": 1}])

    def test_rewards_recover_history_and_format(self):
        r = {
            "step": 1,
            "lr": audit.rate(0),
            "arm": "yu",
            "grad": "1.0",
            "seconds": "11",
            "gen": "9",
            "tail": "1",
            "old": "",
            "update": "",
            "splits": "0",
            "tokens": 700 * 96,
            "capped": 0,
            "rewards": "0568" * 24,
            "points": 19 * 24,
            "mixed": 24,
            "calls": "0111" * 24,
            "correct": 72,
            "mixed_call": 24,
            "strict": "0001" * 24,
            "joint": 24,
            "mixed_joint": 24,
            "facts": 48,
            "format": 48,
            "valid": 96,
            "long": 96,
            "sections": 72,
            "body": 600 * 96,
        }
        audit.step(r, 1)
        for key, value in [
            ("lr", 1e-4),
            ("facts", 47),
            ("format", 96),
            ("body", 1),
            ("calls", "1011" * 24),
            ("mixed", 0),
            ("tail", 3),
            ("grad", "nan"),
        ]:
            with self.subTest(key=key), self.assertRaises(AssertionError):
                audit.step({**r, key: value}, 1)

    def test_shard_and_adapter_order(self):
        ids = [192, 193, 198]
        cases = {i: {"turns": "3", "task": "1", "split": "old"} for i in ids}
        edited = {192: {**cases[192], "turns": "4"}}
        jobs = [("yu_271041", 200), ("verl_271041", 200)]
        weights = {jobs[0]: "a" * 64, jobs[1]: "b" * 64}
        batch = []
        for rank in range(6):
            for name, k in jobs:
                for i in ids[rank::6]:
                    batch.append(
                        {
                            "case": str(i),
                            "step": str(k),
                            "seed": "271041",
                            "arm": name.split("_")[0],
                            "pass": "1",
                            "split": "old",
                            "task": "1",
                            "adapter": weights[name, k],
                            "sha": "f" * 64,
                            "turns": "4" if i == 192 else "3",
                            "prediction": "3",
                            "history_check": "turns" if i == 192 else "ok",
                            "facts": int(i != 192),
                            "tokens": 770,
                            "body": 700,
                            "long": 1,
                            "sections": 1,
                            "format": 1,
                            "call": 1,
                            "joint": int(i != 192),
                            "tool": 1,
                            "valid": 1,
                        }
                    )
        with patch.object(audit, "CASES", ids):
            audit.mode_check(batch, jobs, cases, edited, weights)
            for bad, plan, modified in [
                (batch, jobs[::-1], edited),
                (batch, jobs, {}),
                (batch[:-1], jobs, edited),
                (batch[:-1] + batch[:1], jobs, edited),
            ]:
                with self.assertRaises(AssertionError):
                    audit.mode_check(bad, plan, cases, modified, weights)
            for key, val in [
                ("joint", 1),
                ("adapter", "b" * 64),
                ("pass", "2"),
                ("prediction", "4"),
            ]:
                first = {**batch[0], key: val}
                with self.subTest(key=key), self.assertRaises(AssertionError):
                    audit.mode_check([first, *batch[1:]], jobs, cases, edited, weights)

    def test_sampler_metadata_and_counters(self):
        logs = []
        streams = []
        for arm, s in audit.JOBS:
            for gpu in ["all"] if arm == "verl" else audit.GPU_IDS:
                key = {"arm": arm, "seed": str(s), "gpu": gpu}
                if arm == "verl":
                    logs.append(
                        {**key, **audit.settings(arm), "calls": "", "mode": "vllm"}
                    )
                else:
                    logs.append(
                        {**key, **audit.settings(arm), "calls": "3", "mode": "fast"}
                    )
                    streams.extend(
                        {**key, "step": i + 1, "start": i * 4, "end": (i + 1) * 4}
                        for i in range(200)
                    )
        audit.sampler_check(logs, streams)
        with self.assertRaises(AssertionError):
            audit.sampler_check([*logs[:-1], logs[0]], streams)
        streams[-1]["start"] -= 1
        with self.assertRaises(AssertionError):
            audit.sampler_check(logs, streams)

    def test_snapshot_inventory_and_time(self):
        jobs = [{"arm": "yu", "seed": "271000", "monitor_s": "700"}]
        records = [
            {
                "arm": "yu",
                "seed": "271000",
                "step": k,
                "job_h_at_save": k / 200,
                "adapter": "c" * 64,
            }
            for k in audit.CHECKS
        ]
        result = audit.adapters(records, jobs)
        self.assertEqual(result["yu_271000", 200], "c" * 64)
        for change in (
            {"step": 20},
            {"adapter": "x"},
            {"job_h_at_save": 1.5},
            {"job_h_at_save": 0.1},
        ):
            with self.assertRaises(AssertionError):
                audit.adapters([*records[:-1], {**records[-1], **change}], jobs)


if __name__ == "__main__":
    unittest.main()
