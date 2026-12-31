import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from tau2_rl_pipeline import reward
from tau2_rl_pipeline.projection import backward_ce
from tau2_rl_pipeline.trajectories import partition


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(21, 9)
        self.head = nn.Linear(9, 21, bias=False).requires_grad_(False)

    def get_output_embeddings(self):
        return self.head

    def get_base_model(self):
        return self

    def model(self, input_ids, use_cache):
        return SimpleNamespace(last_hidden_state=self.emb(input_ids))


class Pipeline(unittest.TestCase):
    def test_gradient(self):
        torch.manual_seed(11)
        model = Tiny()
        tokens = torch.tensor([4, 6, 14, 1, 5, 9, 13, 20, 7])
        pos = torch.tensor([0, 1, 4, 5, 7])
        target = torch.full_like(tokens, -100)
        target[1 + pos] = tokens[1 + pos]
        dense = nn.functional.cross_entropy(
            model.head(model.emb(tokens))[:-1], target[1:], reduction="sum"
        )
        (dense / 17).backward()
        ref = model.emb.weight.grad.clone()
        for selected in [False, True]:
            for chunk in (1, 3, 32):
                model.zero_grad()
                value = backward_ce(
                    model, tokens, pos, 17, selected=selected, chunk=chunk
                )
                torch.testing.assert_close(value[0], dense.detach())
                torch.testing.assert_close(model.emb.weight.grad, ref)
        model.head.requires_grad_(True)
        with self.assertRaises(ValueError):
            backward_ce(model, tokens, pos, 17)

    def test_partition(self):
        lengths = [11, 2, 9, 2, 7, 2]

        def peak(balanced):
            ranks = partition(lengths, 2, balanced)
            self.assertEqual(sorted(j for r in ranks for j in r), list(range(6)))
            return max(sum(lengths[i] for i in r) for r in ranks)

        self.assertLess(peak(True), peak(False))

    @patch.dict(
        os.environ, {"TAU2_CURRICULUM_MIN_ATTEMPTS": "5", "TAU2_USE_CURRICULUM": "1"}
    )
    def test_history(self):
        tracker = reward._Curriculum()
        a = reward._key({"domain": "airline", "task_id": 0})
        b = reward._key({"domain": "retail", "task_id": "0"})
        self.assertNotEqual(a, b)
        self.assertEqual(tracker.score_batch([a] * 6, [1] * 6, [1] * 6), [1] * 6)
        self.assertEqual(
            tracker.score_batch([a, b, b], [0, 0, 0], [1, 1, 0]), [0.1, 1.0, 0.0]
        )
        self.assertEqual(tracker._attempts[b], 1)

    def test_gate(self):
        def calc(values, mask, raw):
            return reward._normalize_rewards(
                values,
                valid_mask=mask,
                n_samples_per_prompt=len(mask),
                apply_std=True,
                outcomes=raw,
            )

        for outcome in (0, 1):
            self.assertEqual(calc([0, 0.1, 0.2], [1, 1, 1], [outcome] * 3), [0] * 3)
        self.assertEqual(calc([0, 1, 0.2], [1, 0, 1], [0, 1, 0]), [0] * 3)
        self.assertEqual(calc([0.1] * 10, [1] * 10, None), [0] * 10)
        self.assertEqual(calc([0.1] * 2, [0] * 2, None), [0] * 2)
        self.assertEqual(
            calc([0.1, 1.2], [1, 1], [0, 1]), calc([0.1, 1.2], [1, 1], None)
        )
        with self.assertRaises(ValueError):
            calc([0.25, 1.2], [1, 1], [0.5, 1])

    @patch.dict(os.environ, {"TAU2_OUTCOME_GATE": "1", "TAU2_USE_CURRICULUM": "0"})
    def test_hook(self):
        args = SimpleNamespace(
            advantage_estimator="grpo",
            rewards_normalization=True,
            n_samples_per_prompt=2,
            grpo_std_normalization=True,
        )

        def fake(v, domain="airline"):
            return SimpleNamespace(
                metadata={
                    "domain": domain,
                    "task_id": "0",
                    "reward_info": {"action_checks": [{"action_match": v}]},
                },
                get_reward_value=lambda args: 0.0,
                remove_sample=False,
            )

        raw, adv = reward.tau2_reward_post_process(args, [[fake(True), fake(False)]])
        self.assertEqual((raw, adv), ([0.0, 0.0], [0.0, 0.0]))
        for bad in [[fake(True), fake(True, "retail")], [[fake(False)], [fake(True)]]]:
            with self.assertRaises(ValueError):
                reward.tau2_reward_post_process(args, bad)
