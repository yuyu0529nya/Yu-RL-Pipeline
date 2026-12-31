import unittest

import torch

from experiments.long_data import exact
from tau2_rl_pipeline.policy import token_loss


class LongTests(unittest.TestCase):
    def test_first_complete_call(self):
        gold = {"name": "search", "arguments": {"n": 1}}
        ok = 'search", "arguments": {"n": 1}}</tool_call>'
        self.assertEqual(exact(ok + "some more text", gold), 1)
        self.assertEqual(exact(ok.replace("1", "2") + ok, gold), 0)
        self.assertEqual(exact(ok.split("<")[0], gold), 0)

    def test_zero_group_and_global_denominator(self):
        for n in (0, 1, 6, 7, 24):
            rewards = torch.zeros(24, 4)
            rewards[:n, 0] = 1
            adv = (rewards - rewards.mean(1, keepdim=True)) / (
                rewards.std(1, keepdim=True) + 1e-6
            )
            z = torch.randn(24, 4, 8, requires_grad=True)
            mask = torch.arange(8) < (1 + torch.arange(96).view(24, 4, 1) % 8)
            seq = (token_loss(z, z.detach(), adv[..., None]) * mask).sum(2) / mask.sum(2)
            dense = torch.autograd.grad(seq.mean(), z, retain_graph=True)[0]
            loss = sum(seq[r:n:6].sum() / 16 for r in range(6)) / 6
            actual = torch.autograd.grad(loss, z)[0]
            torch.testing.assert_close(actual, dense)
