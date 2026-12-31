import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from tau2_rl_pipeline.policy import (
    advantages,
    response_log_probs,
    token_loss,
    tree_inputs,
    tree_log_probs,
)


class TreePolicyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(137)
        self.model = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=39,
                hidden_size=24,
                intermediate_size=48,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                attention_dropout=0.0,
                attn_implementation="sdpa",
            )
        ).double()
        self.x = torch.tensor(
            [[5, 6, 7, 8, 9, 10], [5, 6, 7, 11, 12, 13], [5, 6, 7, 8, 14, 15]]
        )

    def test_branch_logits_and_gradients(self):
        for r in [1, 3]:
            x = self.x[:, : 3 + r]
            expected = response_log_probs(self.model, x, r, False)
            old = expected.detach() + torch.linspace(-0.4, 0.4, r)
            adv = advantages(torch.tensor([1.0, 0.0, 0.0]))[:, None]
            params = list(self.model.parameters())
            g = torch.autograd.grad(token_loss(expected, old, adv).mean(), params)
            actual = tree_log_probs(self.model, x, r)
            h = torch.autograd.grad(token_loss(actual, old, adv).mean(), params)
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
            for a, b in zip(g, h):
                torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-5)

    def test_no_sibling_or_future_leak(self):
        ids, positions, mask = tree_inputs(self.x, 3, torch.float32)
        self.assertEqual(ids.tolist(), [[5, 6, 7, 8, 9, 11, 12, 8, 14]])
        self.assertEqual(positions.tolist(), [[0, 1, 2, 3, 4, 3, 4, 3, 4]])
        self.assertEqual(torch.where(mask[0, 0, 5] == 0)[0].tolist(), [0, 1, 2, 5])
        self.assertEqual(torch.where(mask[0, 0, 8] == 0)[0].tolist(), [0, 1, 2, 7, 8])
        x = self.x.clone()
        x[0, 3:] = 16
        torch.testing.assert_close(
            tree_log_probs(self.model, x, 3)[1:],
            tree_log_probs(self.model, self.x, 3)[1:],
        )

    def test_invalid_prefix(self):
        self.x[1, 1] += 1
        with self.assertRaises(ValueError):
            tree_inputs(self.x, 3, torch.float32)

    def test_uniform_rewards(self):
        torch.testing.assert_close(advantages(torch.ones(4)), torch.zeros(4))

    def test_ragged_probs_and_gradients(self):
        from tau2_rl_pipeline.ragged import packed_log_probs

        for lengths in ([1, 3, 2], [3, 1, 3], [1, 1, 1], [2, 1, 1]):
            x = self.x.clone()
            mask = torch.arange(3)[None, :] < torch.tensor(lengths)[:, None]
            x[:, 3:][~mask] = 0
            ref = response_log_probs(self.model, x, 3, False)
            actual = packed_log_probs(self.model, x, lengths, 3)
            torch.testing.assert_close(actual[mask], ref[mask], atol=2e-6, rtol=1e-5)
            old = ref.detach() + torch.linspace(-0.39, 0.39, 3)
            adv = advantages(torch.tensor([1.0, 0.0, 1.0]))[:, None]

            def grads(z, old=old, adv=adv, mask=mask):
                loss = token_loss(z, old, adv)
                return torch.autograd.grad(
                    ((loss * mask).sum(1) / mask.sum(1)).mean(),
                    list(self.model.parameters()),
                )

            for a, b in zip(grads(ref), grads(actual)):
                torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-5)

    def test_ragged_isolation(self):
        from tau2_rl_pipeline.ragged import packed_log_probs, packed_tree

        x = self.x.clone()
        p = packed_log_probs(self.model, x, [2, 3, 1], 3)
        x[0, 3:] = 20
        x[2, 4:] = 17
        q = packed_log_probs(self.model, x, [2, 3, 1], 3)
        torch.testing.assert_close(p[1:], q[1:])
        for lengths in ([2, 0, 2], [4, 1, 1], [1, 2]):
            with self.assertRaises(ValueError):
                packed_tree(x, lengths, 3, torch.float32)

    def test_trie_reshares_without_merging_different_histories(self):
        from tau2_rl_pipeline.ragged import trie_layout, trie_log_probs

        x = torch.tensor(
            [
                [1, 2, 3, 4, 5, 6, 7],
                [1, 2, 3, 4, 5, 6, 8],
                [1, 2, 3, 4, 9, 6, 7],
                [1, 2, 3, 8, 0, 0, 0],
            ]
        )
        lengths = [4, 4, 4, 1]
        nodes, depths, paths, parents = trie_layout(
            [r[3 : 3 + n] for r, n in zip(x.tolist(), lengths)]
        )
        self.assertEqual(nodes, [4, 5, 6, 9, 6])
        self.assertEqual(parents, [[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 4, 5], [0]])
        self.assertEqual(paths[-1], [1, 4, 5])
        self.assertEqual(depths, [0, 1, 2, 1, 2])
        live = torch.arange(4)[None, :] < torch.tensor(lengths)[:, None]
        ref = response_log_probs(self.model, x, 4, True)
        actual = trie_log_probs(self.model, x, lengths, 4)
        torch.testing.assert_close(actual[live], ref[live], atol=2e-6, rtol=1e-5)
        old = ref.detach() + torch.linspace(-0.3, 0.3, 4)
        a = advantages(torch.tensor([0.0, 1.0, 0.0, 1.0]))[:, None]

        def grad(z):
            loss = ((token_loss(z, old, a) * live).sum(1) / live.sum(1)).mean()
            return torch.autograd.grad(loss, list(self.model.parameters()))

        for u, v in zip(grad(ref), grad(actual)):
            torch.testing.assert_close(u, v, atol=2e-6, rtol=1e-5)
