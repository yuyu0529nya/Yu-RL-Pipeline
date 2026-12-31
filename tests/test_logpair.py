import copy
import unittest

from experiments.closure_audit import audit as closure
from experiments.logpair_report import audit as compare


class Tokens:
    def decode(self, ids, skip_special_tokens):
        assert skip_special_tokens
        return "".join({1: 'ok"}', 2: "</tool_call>", 3: 'bad"}'}[i] for i in ids)


class PairTests(unittest.TestCase):
    def setUp(self):
        self.step = {
            "step": 1,
            "samples": [
                [i, [1, 0, 0, 1], [[1, 2, 3, 2], [3, 2], [1], [1, 2]], 0.1]
                for i in range(24)
            ],
            **dict.fromkeys(("seconds", "gen", "tail", "reduce", "publish", "grad"), 1),
            "weights": "a",
        }

    def test_first_close_keeps_delimiter_and_unclosed_answer(self):
        stats = closure(self.step, [{"gold": {"name": "ok"}}] * 24, Tokens(), 2)
        self.assertEqual(stats["suffix"], 48)
        self.assertEqual(stats["closed"], 72)
        self.assertEqual(stats["longest_cut"], 2)
        self.assertEqual(stats["reward_flips"], 0)

    def test_distinct_answer_and_weight_checks(self):
        ids = copy.deepcopy(self.step)
        pair = {
            "step": 1,
            "start_state": "s",
            "order": ["logs", "ids"],
            "records": {"ids": ids, "logs": self.step},
        }
        ids["samples"][0][2][0].pop()
        ids["weights"] = "b"
        row = compare(pair)
        self.assertEqual(
            (row["same_answers"], row["same_rewards"], row["same_weights"]), (95, 96, 0)
        )
        ids["samples"][0][0] = 3
        with self.assertRaises(AssertionError):
            compare(pair)
