"""Exercise raw P2-9 readers and cache rejection using only the standard library."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments import p29_training as training


def state(seed, offset):
    return list(
        (seed - training.SEEDS[0]).to_bytes(8, "little") + offset.to_bytes(8, "little")
    )


def draws(seed):
    return [
        json.dumps([i + 1, state(seed, 4 * i), state(seed, 4 * i + 4)])
        for i in range(2)
    ]


class P29Training(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name)
        self.seed = training.SEEDS[1]

    def test_sampler_telemetry(self):
        with patch.object(training, "STEPS", 2):
            for arm, calls, mode in [("stock", 0, "expand"), ("yu", 128, "fast")]:
                obj = {"arm": arm, "calls": calls, "mode": mode}
                for gpu in training.GPUS.split(","):
                    (self.path / f"sampler_{gpu}.json").write_text(json.dumps(obj))
                    (self.path / f"draws_{gpu}.jsonl").write_text(
                        "\n".join(draws(self.seed))
                    )
                data, streams = training.sampler_rows(self.path, arm, self.seed)
                self.assertEqual(len(data), 6)
                self.assertEqual(len(streams), 12)
                self.assertEqual(data[0]["calls"], calls)
                obj["calls"] = int(not calls)
                (self.path / "sampler_0.json").write_text(json.dumps(obj))
                with self.assertRaises(AssertionError):
                    training.sampler_rows(self.path, arm, self.seed)
        self.assertEqual(training.settings("lr")["lr"], 5e-5)
        self.assertEqual(training.settings("data"), training.settings("yu"))

    def test_rng_discontinuity(self):
        seq = draws(self.seed)
        bad = json.dumps([2, state(self.seed, 0), state(self.seed, 8)])
        with self.assertRaises(AssertionError):
            list(training.stream_rows([seq[0], bad], self.seed))
        with self.assertRaises(AssertionError):
            list(training.stream_rows(seq, training.SEEDS[0]))

    def test_paired_readers(self):
        stats = {
            "call": 1,
            "joint": 1,
            "facts": 1,
            "format": 1,
            "valid": 1,
            "long": 1,
            "sections": 1,
            "body": 700,
        }

        def score(j, slot, text):
            self.assertEqual((j, text), (0, "answer"))
            return stats

        class Decoder:
            def decode(self, ids, skip_special_tokens):
                return "answer"

        metrics = {
            "training/global_step": 1,
            "actor/lr": "np.float64(8e-05)",
            "critic/score/mean": 1,
            "prompt_length/mean": 2,
            "timing_s/step": 8,
            "timing_s/gen": 5,
            "response_length/mean": 2,
            "response_length/clip_ratio": 0,
            "timing_s/old_log_prob": 1,
            "timing_s/update_actor": 2,
            "actor/grad_norm": 0.3,
        }
        (self.path / "steps.txt").write_text(
            " - ".join(f"{k}:{v}" for k, v in metrics.items())
        )
        scores = [json.dumps([i // 4, stats, "answer"]) for i in range(96)]
        (self.path / "scores.jsonl").write_text("\n".join(scores))
        batch = [[{"x": [1, 2]}] * 24]
        (vanilla,) = training.native_steps(self.path, batch, score)
        obj = {
            "step": 1,
            "samples": [[i, [1] * 4, [[12, 151645]] * 4, 4] for i in range(24)],
            "routes": [],
            "backwards": [],
            "canceled": {},
            "seconds": 8,
            "gen": 5,
            "reduce": 1,
            "tail": 1,
            "publish": 1,
            "grad": 0.3,
            "splits": [],
            "lr": 8e-5,
        }
        p = self.path / "steps.jsonl"
        p.write_text(json.dumps(obj))
        (yu,) = training.yu_steps(self.path, list(range(24)), score, Decoder())
        for key in ("tokens", "points", "joint", "lr", "seconds", "mixed"):
            self.assertEqual(yu[key], vanilla[key])
        self.assertEqual(yu["points"], 96 * 8)
        obj["samples"][0][1][0] = 0
        p.write_text(json.dumps(obj))
        with self.assertRaises(AssertionError):
            list(training.yu_steps(self.path, list(range(24)), score, Decoder()))
        scores[10] = json.dumps([0, stats, "answer"])
        (self.path / "scores.jsonl").write_text("\n".join(scores))
        with self.assertRaises(AssertionError):
            list(training.native_steps(self.path, batch, score))

    def test_cache_binds_raw_and_tables(self):
        name = f"verl_{self.seed}"
        raw = self.path / name
        raw.mkdir()
        for file in (
            "scores.jsonl",
            "steps.txt",
            "gpu.csv",
            "console.log",
            "overrides.yaml",
        ):
            (raw / file).write_text("raw data")
        for file in (f"{self.seed}.order", f"{self.seed}.json", "mix.json", "initial"):
            (self.path / file).write_text("input")
        (self.path / f"{name}.exit").write_text("0")
        with (raw / "adapter_model.safetensors").open("wb") as f:
            f.truncate(4_000_001)

        def checkpoint(job, k):
            self.assertEqual((job, k), (name, 20))
            return raw

        payload = {"training": [{"tok_s": 123}]}
        with (
            patch.dict(os.environ, MODEL="local"),
            patch.multiple(
                training,
                ROOT=self.path,
                LOG=self.path,
                CHECKS=(20,),
                INITIAL=self.path / "initial",
            ),
            patch.object(training, "audit", return_value=payload),
            patch("builtins.print"),
        ):
            args = ("verl", self.seed, checkpoint)
            training.cache_job(*args)
            self.assertEqual(training.load_job(*args), payload)
            (raw / "scores.jsonl").write_text("modified")
            with self.assertRaisesRegex(AssertionError, "raw evidence changed"):
                training.load_job(*args)
            (raw / "scores.jsonl").write_text("raw data")
            path = training.cache_path("verl", self.seed)
            obj = json.loads(path.read_text())
            obj["data"]["training"][0]["tok_s"] = 456
            path.write_text(json.dumps(obj))
            with self.assertRaisesRegex(AssertionError, "audit cache changed"):
                training.load_job(*args)


if __name__ == "__main__":
    unittest.main()
