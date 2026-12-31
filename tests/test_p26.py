"""Task, sampling and paired reporting tests. No GPU required."""

import unittest

from experiments.p26_eval import policies
from experiments.p26_plan import JOBS
from experiments.p26_report import visibility
from experiments.p26_stats import coverage, eval_totals, p95, paired_eval, totals
from experiments.p26_task import CHECKS, SEEDS, parsed, score
from experiments.r2_inputs import make


class P26(unittest.TestCase):
    def test_visibility_keeps_empty_labels_separate(self):
        class Example:
            def decode(self, ids, skip_special_tokens):
                return "CASE\nFlight HAT211\nEND CASE\n2024-05-11"

        for args, label in [
            ({}, "other"),
            ({"date": None}, "other"),
            ({"flight_number": "hat211"}, "present"),
            ({"flight_number": "HAT211", "date": "2024-05-11"}, "absent"),
        ]:
            gold = {"name": "get_flight_status", "arguments": args}
            self.assertEqual(visibility({"x": [], "gold": gold}, Example()), label)

    def test_call_requires_final_object(self):
        answer = 'Summary\nNEXT_CALL: {"name":"get_flight_status","arguments":{"date":"2024-05-11","flight_number":"HAT211"}}'
        gold = {
            "arguments": {"flight_number": "HAT211", "date": "2024-05-11"},
            "name": "get_flight_status",
        }
        self.assertEqual(score(answer, gold), 1)
        self.assertEqual(score(answer.replace("HAT211", "HAT212"), gold), 0)
        self.assertIsNone(parsed(answer + " more text"))
        self.assertIsNone(parsed(answer + answer))
        self.assertIsNone(parsed('NEXT_CALL: {"name":"x","arguments":null}'))
        self.assertIsNone(parsed('{"name":"x","arguments":{}}'))
        self.assertIsNone(parsed("NEXT_CALL: {"))

    def test_order(self):
        self.assertEqual(set(JOBS), {(a, s) for s in SEEDS for a in ("yu", "verl")})
        self.assertEqual(len(set(policies())), 1 + 6 * len(CHECKS))
        orders = [make(200, s) for s in SEEDS]
        self.assertEqual(len(set(map(tuple, orders))), 3)
        for order in orders:
            self.assertEqual(len(order), 4800)
            for i in range(0, 4800, 192):
                self.assertEqual(sorted(order[i : i + 192]), list(range(192)))

    def test_timing(self):
        self.assertEqual(p95(range(1, 201)), 190)
        self.assertEqual(p95(range(1, 601)), 570)
        rows = [
            {
                "seconds": n,
                "gen": 1,
                "tokens": 96 * 512,
                "capped": 0,
                "hits": 4,
                "tool": 8,
                "parsed": 12,
                "mixed": 3,
                "grad": 0.1,
                "splits": 0,
                "text_sizes": " ".join(["510"] * 96),
            }
            for n in (2, 6)
        ]
        result = totals(rows)
        self.assertEqual(result["tokens_s"], 96 * 512 * 2 / 8)
        self.assertEqual(result["answers_s"], 24)
        self.assertEqual(result["avg_len"], 512)
        self.assertEqual(result["text_median"], 510)
        self.assertEqual(result["text512"], 0)
        self.assertEqual(result["mixed_rate"], 0.125)

    def test_exact_and_length(self):
        rows = [
            {"tokens": n, "hit": hit, "parsed": 1, "tool": 1}
            for n, hit in [(511, 1), (512, 1), (1024, 0), (2048, 0)]
        ]
        result = eval_totals(rows)
        self.assertEqual(result["exact"], 0.5)
        self.assertEqual(result["long_exact"], 0.25)
        self.assertEqual(result["min512"], 0.75)
        self.assertEqual(result["cap"], 0.25)

    def test_coverage_uses_case_order(self):
        row = {"arm": "yu", "seed": "1", "step": 1, "outcomes": "11111000" + "0" * 88}
        result = coverage([row], {"1": list(reversed(range(24)))})
        self.assertEqual((result[23]["hits"], result[23]["mixed"]), (4, 0))
        self.assertEqual((result[22]["hits"], result[22]["mixed"]), (1, 1))
        self.assertEqual(result[24]["visits"], 0)

    def test_resample_by_task_and_seed(self):
        rows = [
            {
                "arm": a,
                "seed": s,
                "case": i,
                "task": str(i // 2),
                "hit": int(i in hits),
                "step": 200,
            }
            for s in SEEDS
            for a, hits in [("verl", [0, 1]), ("yu", [0, 2, 3])]
            for i in range(4)
        ]
        out, by_task = paired_eval(rows, 200)
        self.assertEqual(
            [out[k] for k in ("gain", "loss", "both", "neither", "n", "pp")],
            [6, 3, 3, 0, 12, 25.0],
        )
        self.assertEqual(len(by_task), 6)
        self.assertEqual((out["lo"], out["hi"]), (-50, 100))
        self.assertEqual(paired_eval(rows, 200), (out, by_task))
        rows.extend(
            {
                "arm": "initial",
                "seed": 0,
                "step": 0,
                "case": i,
                "task": str(i // 2),
                "hit": int(i == 0),
            }
            for i in range(4)
        )
        d, _ = paired_eval(rows, 200, initial_vs="verl")
        self.assertEqual((d["gain"], d["loss"], d["both"], d["pp"]), (3, 0, 3, 25.0))


if __name__ == "__main__":
    unittest.main()
