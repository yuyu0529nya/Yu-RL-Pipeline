"""Small cross-round fixtures check paired denominators and disjoint slots."""

import unittest

from experiments.p210_diagnosis import compare_cases, compare_slots, indexed


class TestMatchedDiagnostics(unittest.TestCase):
    def test_distinguish_replacement_from_generalization(self):
        same = {
            "mode": "natural",
            "history": "h",
            "old_history": "h",
            "turns": "4",
            "old_turns": "4",
        }
        replace = {
            "mode": "project_long",
            "history": "z",
            "old_history": "b",
            "turns": "5",
            "old_turns": "2",
        }
        base = {
            "arm": "yu",
            "seed": "271000",
            "step": "161",
            "slot": "3",
            "idx": "0",
            "actual": "4",
            "effective": "0",
            "flat_all_wrong": "1",
            "flat_wrong_three": "1",
            "count_hits": "0",
            "mixed_count": "0",
            "rewards": "5555",
        }
        correct = dict(
            base,
            effective="1",
            flat_all_wrong="0",
            flat_wrong_three="0",
            count_hits="2",
            mixed_count="1",
            rewards="5858",
        )
        a = [base, dict(correct, idx="1", actual="2", slot="4")]
        b = [correct, dict(base, idx="1", actual="5", slot="4")]
        out = list(
            compare_slots(indexed(a, "idx"), indexed(b[::-1], "idx"), [same, replace])
        )
        end = {r["source"]: r for r in out if r["start"] == 161 and r["seed"] == "all"}
        self.assertEqual(end["same_4+"]["gained"], 1)
        self.assertEqual(end["project_long"]["delta_effective"], -1)
        with self.assertRaises(AssertionError):
            indexed(a + a, "idx")
        with self.assertRaises(AssertionError):
            list(compare_slots(indexed(a, "idx"), indexed(a, "idx"), [same, replace]))

    def test_holdout_counts_paired_despite_zero_net_change(self):
        r = {
            "arm": "yu",
            "seed": "271000",
            "case": "193",
            "task": "9",
            "turns": "5",
            "split": "old",
            "prediction": "3",
            "joint": "0",
            "call": "1",
        }
        a = [r, dict(r, case="194", prediction="5")]
        b = [dict(r, prediction="5"), dict(r, case="194")]
        out = list(compare_cases(indexed(a, "case"), indexed(b[::-1], "case")))
        total = next(
            z for z in out if z["seed"] == z["task"] == "all" and z["turns"] == "4+"
        )
        self.assertEqual(
            [total[k] for k in ("n", "gain", "loss", "new_correct")], [2, 1, 1, 1]
        )
        with self.assertRaises(AssertionError):
            list(compare_cases(indexed(a, "case"), indexed(b[:-1], "case")))


class TestCountFeedback(unittest.TestCase):
    def test_flat_group_predictions(self):
        from experiments.p210_errors import feedback

        def parse(preds):
            r = {
                "actual": "4",
                "flat": "1",
                "rewards": "5555",
                "flat_all_wrong": int("4" not in preds),
            }
            r.update({f"p{i}": x for i, x in enumerate(preds)})
            return feedback(r)

        self.assertEqual(parse("3333")["flat_wrong_unanimous"], 1)
        self.assertEqual(parse("3535")["flat_wrong_distance_varies"], 0)
        self.assertEqual(parse("3323")["flat_wrong_distance_varies"], 1)
        self.assertEqual(parse("3423")["flat_exact_varies"], 1)
        self.assertEqual(parse(["invalid"] * 4)["flat_wrong_distance_varies"], 0)

    def test_isolated_count_failure(self):
        from experiments.p210_errors import outcome

        r = {
            "joint": "0",
            "format": "1",
            "call": "1",
            "facts": "0",
            "history_check": "turns",
        }
        self.assertEqual(outcome(r), "count_only")
        for k, v in [("format", "0"), ("call", "0"), ("history_check", "both")]:
            self.assertEqual(outcome({**r, k: v}), "multiple_or_invalid")
