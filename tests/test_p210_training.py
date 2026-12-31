"""CPU-only checks for P2-10 grouping and exact count diagnostics."""

import json
import unittest
from collections import Counter
from itertools import product
from unittest.mock import patch

from experiments import p29_training
from experiments import p210_training as audit


class TrainingCounts(unittest.TestCase):
    def test_flat_wrong_and_history_are_distinct(self):
        # All calls and formats match. A bad prior call list can still earn 5/8.
        wrong = audit.count_signal(4, [3] * 4, "5555")
        right = audit.count_signal(3, [3] * 4, "5555")
        self.assertEqual((wrong["flat_all_wrong"], wrong["flat_wrong_three"]), (1, 1))
        self.assertEqual((right["flat_all_wrong"], right["flat_wrong_three"]), (0, 0))
        self.assertEqual((right["flat_no_history"], right["flat_no_joint"]), (1, 1))
        self.assertEqual((right["all_three"], right["count_hits"]), (1, 4))
        with self.assertRaises(AssertionError):
            audit.count_signal(4, [3] * 4, "5558")

    def test_disagreement_and_invalid(self):
        split = audit.count_signal(4, [1, 3, 3, 3], "5555")
        self.assertEqual(
            (split["flat_all_wrong"], split["disagree"], split["mixed_count"]),
            (1, 1, 0),
        )
        mixed = audit.count_signal(4, [4, 3, 4, "invalid"], "8535")
        self.assertEqual(
            (mixed["count_hits"], mixed["invalid"], mixed["mixed_count"]), (2, 1, 1)
        )
        malformed = audit.count_signal(4, ["invalid", 3, 3, 3], "4555")
        self.assertEqual(
            (malformed["effective"], malformed["all_wrong"], malformed["disagree"]),
            (1, 1, 0),
        )

    def test_capture_is_scoped_and_preserves_answer_order(self):
        module = audit.reader()
        self.assertEqual(str(module.LOG), "long/p210")
        self.assertEqual(str(p29_training.LOG), "long/p29")
        original = p29_training.predicted
        s = audit.SEEDS[0]

        def replay(arm, seed, manifest):
            evidence = {"user_turns": 4, "prior_calls": []}
            for _ in range(24):
                for value in [4, True, 3, 12]:
                    txt = (
                        json.dumps({"user_turns": value, "prior_calls": []})
                        + "\nPRIVATE BODY"
                    )
                    module.predicted(txt, evidence)
            return {
                "steps": [{"arm": arm, "seed": seed, "step": 1, "rewards": "8555" * 24}]
            }

        module.sources = lambda *args: {}
        module.audit = replay
        with patch.object(audit, "STEPS", 1):
            tables = audit.audit_run(module, "yu", s, None, [4] * 24)
        self.assertIs(p29_training.predicted, original)
        self.assertIs(module.predicted, original)
        self.assertEqual(len(tables["train_groups"]), 24)
        self.assertNotIn("PRIVATE", json.dumps(tables))
        for row in tables["train_groups"]:
            self.assertEqual(
                [row[f"p{k}"] for k in range(4)], ["4", "invalid", "3", "12"]
            )

    def test_anonymous_replay_and_rejection(self):
        with patch.multiple(audit, STEPS=40, WINDOWS=((1, 40),)):
            steps = [
                {"arm": a, "seed": str(s), "step": str(k), "rewards": "5555" * 24}
                for a, s, k in product(audit.ARMS, audit.SEEDS, range(1, 41))
            ]
            labels = [2, 3, 4, 6] * 240
            groups = []
            counts = Counter()
            for key in audit.positions(steps, labels):
                preds = ["3"] * 4
                group = {
                    **key,
                    **audit.count_signal(key["actual"], preds, key["rewards"]),
                }
                groups.append(
                    {
                        **{k: str(v) for k, v in group.items()},
                        **dict.fromkeys(("p0", "p1", "p2", "p3"), "3"),
                    }
                )
                counts[
                    key["arm"],
                    key["seed"],
                    ((key["step"] - 1) // 20 + 1) * 20,
                    key["actual"],
                ] += 4
            rows = [
                {"arm": a, "seed": s, "end": k, "actual": n, "prediction": "3", "n": v}
                for (a, s, k, n), v in counts.items()
            ]
            result = audit.verify_groups(steps, rows, labels, groups)
            rare = next(
                r
                for r in result
                if r["arm"] == "yu" and r["seed"] == "all" and r["turns"] == "4+"
            )
            self.assertEqual(rare["groups"], 1440)
            self.assertEqual(rare["flat_wrong_three"], 1440)
            self.assertEqual(len({tuple(r) for r in result}), 1)
            groups[0]["slot"] = "2"
            with self.assertRaises(AssertionError):
                audit.verify_groups(steps, rows, labels, groups)
            groups[0]["slot"] = "0"
            rows[0]["n"] += 1
            with self.assertRaises(AssertionError):
                audit.verify_groups(steps, rows, labels, groups)


if __name__ == "__main__":
    unittest.main()
