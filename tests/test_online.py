import unittest

import torch

from experiments.budget import ingest, plan
from experiments.live import response_mask
from experiments.online_report import union
from tau2_rl_pipeline.sampling import live_plan, observe


class OnlineTests(unittest.TestCase):
    def test_eos_inclusive(self):
        x = torch.tensor([[151643, 3, 4], [1, 151645, 5], [7, 9, 0]])
        self.assertEqual(
            response_mask(x).int().tolist(), [[1, 0, 0], [1, 1, 0], [1, 1, 1]]
        )

    def test_overlap_is_not_summed_over_gpus(self):
        self.assertEqual(union([(0, 2), (1, 4), (6, 9), (6, 8)]), 7)
        self.assertEqual(union([]), 0)

    def test_cold_start(self):
        history = {}
        for step in range(8):
            ids = live_plan(step, 0, history)
            assert len(set(ids)) == 48
            self.assertEqual(len(set(ids) & set(history)), 24 if step >= 4 else 0)
            observe(history, [(i, 2 if i % 7 == 0 else 4) for i in ids])
        self.assertEqual(len(history), 288)
        self.assertEqual(sum(n for _, n in history.values()), 1536)

    def test_history_only(self):
        history = {i: (4, 4) if i >= 72 else (2, 4) for i in range(576)}
        result = plan("adaptive", 3, history)
        self.assertEqual(len(set(result)), 144)
        self.assertTrue(set(range(72)).issubset(result))
        self.assertEqual(plan("uniform", 3, history), plan("uniform", 3, {}))
        ingest(history, [{"idx": 0, "scores": [[1, 1, 0]] * 4}])
        self.assertEqual(history[0], (2, 8))


if __name__ == "__main__":
    unittest.main()
