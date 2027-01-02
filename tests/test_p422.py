"""P4-2.2 validates response order, update counts, scheduler and task adapter."""

import os
import unittest
from unittest.mock import patch

from experiments.p211_route import rate
from experiments.p422_flow import ordered, publications


class Checks(unittest.TestCase):
    def test_order(self):
        batch = [[i, i // 4, None, [11, 151645]] for i in range(96)]
        self.assertEqual(ordered(list(reversed(batch)), 1), batch)
        for slot, val in [
            (0, 1),
            (1, 1),
            (3, [11]),
            (3, [151645, 19, 151645]),
            (3, [7] * 1281),
        ]:
            with self.assertRaises(AssertionError):
                wrong = [list(row) for row in batch]
                wrong[0][slot] = val
                ordered(wrong, 1)

    def test_publications(self):
        rows = [[0, 0, []]] + [
            [i + 1, (i + 1) * 10**9, [rate(i, 24)]] for i in range(24)
        ]
        self.assertEqual(publications(rows, 24), [1] * 24)
        for case in (rows[1:], rows[:-1], rows[::-1], rows[:2] + [rows[1]] + rows[3:]):
            with self.assertRaises(AssertionError):
                publications(case, 24)
        rows[-1][-1] = [8e-5]
        with self.assertRaises(AssertionError):
            publications(rows, 24)

    def test_folding_and_lr(self):
        try:
            import torch

            from experiments.p422_model import QVLinear, folded, schedule
        except ImportError as exc:
            self.skipTest(str(exc))
        generator = torch.Generator().manual_seed(328)

        def rand(*shape):
            return torch.randn(*shape, generator=generator)

        base = torch.nn.Linear(64, 24).requires_grad_(False)
        mod = QVLinear(base, rand(8, 64) * 0.02, rand(24, 8) * 0.01)
        x = rand(2, 3, 64)
        expected = torch.nn.functional.linear(
            x, folded(base.weight, mod.lora_A, mod.lora_B), base.bias
        )
        torch.testing.assert_close(mod(x), expected, atol=1e-6, rtol=1e-5)
        mod(x).square().sum().backward()
        self.assertIsNone(base.weight.grad)
        self.assertTrue(all(p.grad.abs().sum() > 0 for p in [mod.lora_A, mod.lora_B]))
        for n in (2, 24, 200):
            for i in range(n):
                self.assertAlmostEqual(schedule(i, n), rate(i, n), places=13)

    def test_one_optimizer_step(self):
        try:
            import torch

            from experiments.p422_model import install_schedule
        except ImportError as exc:
            self.skipTest(str(exc))
        model = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.tensor([1.0])) for _ in range(112)]
        )
        with patch.dict(os.environ, P422_STEPS="2"):
            install_schedule(model)
        self.addCleanup(model.qv_handle.remove)
        optim = torch.optim.AdamW(model.parameters(), lr=8e-5, weight_decay=0)
        for step in range(2):
            optim.zero_grad()
            sum(model).backward()
            optim.step()
            self.assertEqual(optim.param_groups[0]["lr"], rate(step, 2))
        self.assertEqual(model.qv_step, 2)
