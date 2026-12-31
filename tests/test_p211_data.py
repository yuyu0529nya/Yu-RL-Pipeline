"""Checks for task separation, natural source prefixes and matched ordering."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from experiments import p211_data as d


class _Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(text.encode()[::4])


class P211InputTests(unittest.TestCase):
    def test_real_boundary_only(self):
        def call(arg):
            return {"name": "get_user_details", "arguments": {"user_id": arg}}

        def record(task, content, arg):
            return {
                "task_id": task,
                "messages": [
                    {"role": "user", "content": content},
                    {"role": "assistant", "tool_calls": [call(arg)]},
                    {"role": "user", "content": "XYZ"},
                    {"role": "assistant", "tool_calls": [call("XYZ")]},
                ],
            }

        src = [
            record("train", "My ID is ABC", "ABC"),
            record("held", "My ID is DEF", "DEF"),
            record("train", "My ID is GHI", "NOTVISIBLE"),
            record("train", "JKL or MNO", "JKL"),
            record("train", "JKL or MNO", "MNO"),
        ]
        with tempfile.TemporaryDirectory() as path:
            file = Path(path) / "distill_tiny.jsonl"
            file.write_text("".join(json.dumps(r) + "\n" for r in src))
            with (
                patch.dict(d.os.environ, {"P0_DATA": path}),
                patch.object(d, "SOURCE", {"tiny": d.sha(file)}),
            ):
                pool = d.singles(_Tokenizer(), {"train"})
                self.assertEqual(list(pool), [d.digest("USER: My ID is ABC")])
                (r,) = pool.values()
                self.assertEqual(r["gold"]["call"], call("ABC"))
                self.assertEqual(
                    r["gold"]["evidence"], {"user_turns": 1, "prior_calls": []}
                )
                self.assertEqual(r["x"], d.encode(_Tokenizer(), "USER: My ID is ABC"))
                file.write_text("{}\n")
                with self.assertRaises(AssertionError):
                    d.singles(_Tokenizer(), {"train"})

    def test_exact_coverage_with_scarce_tools(self):
        pool = {
            f"h{i}": {
                "task": "8",
                "tool": "scarce" if i >= 21 else "common",
                "length": 800 + i,
            }
            for i in range(25)
        }
        old = []
        for j in range(d.STEPS * 24):
            i = j % d.N
            old.append(
                {
                    "epoch": str(1 + j // d.N),
                    "case": str(i),
                    "history": f"h{i}" if i < 8 else f"untouched{i}",
                    "task": "8",
                    "turns": "1" if i < 8 else ("2" if i < 100 else "4"),
                    "tool": "scarce" if i in (30, 31) else "common",
                    "mode": "original",
                    "length": "796",
                }
            )
        new = list(d.index(old, pool))
        self.assertEqual(new, list(d.index(old, dict(reversed(list(pool.items()))))))
        for start in range(0, len(new), d.N):
            block = new[start : start + d.N]
            counts = Counter(z["history"] for z in block if z["turns"] == "1")
            self.assertEqual(sum(counts.values()), 32)
            self.assertEqual(len(counts), 23)
            self.assertEqual(max(counts.values()), 2)
        for before, after in zip(old, new):
            self.assertEqual(before["tool"], after["tool"])
            if before["turns"] != "2":
                self.assertEqual(before["history"], after["history"])
            if after["mode"] == "single":
                self.assertEqual(after["old_history"], before["history"])
                self.assertEqual(after["old_turns"], "2")
                self.assertEqual(after["turns"], "1")
                self.assertEqual(after["tool"], pool[after["history"]]["tool"])
        for order in d.orders().values():
            self.assertEqual(sorted(order), list(range(d.STEPS * 24)))
            for k in range(0, len(order), 24):
                self.assertEqual(
                    len({new[i]["history"] for i in order[k : k + 24]}), 24
                )

    @unittest.skipUnless(
        (d.OUT / "inputs.json").exists(), "requires anonymous P2-11 inputs"
    )
    def test_portable_manifest(self):
        cases, mix, modified = d.verify_inputs()
        self.assertEqual((len(cases), len(mix), len(modified)), (962, 4800, 748))
        self.assertEqual(sum(z["turns"] == "1" for z in mix), 800)
        self.assertEqual(sum(z["mode"] == "single" for z in mix), 564)
        self.assertEqual(sum(int(z["turns"]) >= 4 for z in mix), 580)
        self.assertEqual(len({z["task"] for z in mix if z["turns"] == "1"}), 7)
