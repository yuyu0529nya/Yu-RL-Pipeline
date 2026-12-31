"""Tests of physical placement, token controls and GPU-hour accounting."""

import tempfile
import unittest
from pathlib import Path

from experiments import p31_devices
from experiments.p23_plan import freeze, sha
from experiments.p211_diagnostics import breakdown, token_comparison
from experiments.p211_report import aggregate


class Audit(unittest.TestCase):
    def test_physical_devices(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "placement.json"
            proto = Path(tmp) / "protocol.json"
            freeze(proto, {"test": True})
            meta = {
                "protocol": sha(proto),
                "script": sha(Path(p31_devices.__file__)),
                "devices": {"6": [0, 1, 2, 3, 6, 7]},
            }
            freeze(p, meta)
            self.assertEqual(p31_devices.mapping(6, p), (0, 1, 2, 3, 6, 7))
            self.assertEqual(p31_devices.mapping(4, p), (0, 1, 2, 3))
            self.assertEqual(p31_devices.mapping(8, p), tuple(range(8)))
            proto.write_text("{}")
            with self.assertRaises(AssertionError):
                p31_devices.mapping(6, p)

    def test_direct_token_draws(self):
        actual = token_comparison([17, 17, 17, 17], [16, 17, 18, 220], 1)
        self.assertEqual(actual["original_none"], 1)
        self.assertEqual(actual["stratified_hits"], 1)
        self.assertEqual(actual["stratified_nondigit"], 1)
        self.assertEqual(actual["stratified_mixed"], 1)

    def test_timeline(self):
        z = breakdown(
            {
                "generations": [[0, 2], [0, 4]],
                "backwards": [[2, 5, 1, 0], [4, 5, 1, 1]],
                "seconds": 6,
                "gen": 4,
                "tail": 1,
                "reduce": 0.6,
                "publish": 0.4,
            },
            2,
            6,
        )
        self.assertEqual(z["overlap_gpu_s"], 2)
        self.assertEqual(z["backward_gpu_s"], 4)
        self.assertEqual(z["finish_spread"], 2)

    def test_world_and_cost(self):
        counters = ["mixed", "mixed_call", "mixed_joint", "points", "correct", "joint", "facts", "format", "long", "sections", "body", "valid", "capped", "splits"]
        step = {
            **dict.fromkeys(counters, 0),
            "tokens": 9600,
            "seconds": 36,
            "gen": 25,
            "arm": "yu",
        }
        monitor = {"monitor_s": 45, "peak_gib": 38, "job_busy": 90}
        for w in (1, 2, 4, 6, 8):
            r = aggregate([dict(step, world=w)], [monitor], 271000)
            self.assertAlmostEqual(r["gpu_h"], w / 100)
            self.assertAlmostEqual(r["job_gpu_h"], w / 80)
            self.assertAlmostEqual(r["tok_s"], 9600 / 36)
            self.assertAlmostEqual(r["job_tok_s"], 9600 / 45)
