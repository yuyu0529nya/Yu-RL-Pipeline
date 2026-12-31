import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from experiments.p15_air import allowance, eligible
from experiments.p15_order import combine, ordered_sum, stream_seed
from experiments.p15_report import interval
from experiments.p15_sft import itinerary


class OrderTests(unittest.TestCase):
    @patch("experiments.p15_order.dist.all_reduce")
    def test_arrival_order(self, reduce):
        params = [torch.ones(2)]
        parts = {
            5: torch.tensor([1.0, 2.0]),
            0: torch.tensor([1e8, 4.0]),
            3: torch.tensor([-1e8, 6.0]),
        }
        got = combine(parts, [0, 3, 5], params)
        self.assertTrue(torch.equal(got, torch.tensor([1.0, 12.0])))
        self.assertEqual(reduce.call_count, 1)
        self.assertTrue(torch.equal(combine({}, [], params), torch.zeros(2)))

    def test_sampling_streams(self):
        streams = {
            stream_seed(s, k, r)
            for s in (271000, 271041, 271097)
            for k in range(200)
            for r in range(6)
        }
        self.assertEqual(len(streams), 3600)
        for bad in (-1, 64):
            with self.assertRaises(ValueError):
                stream_seed(271000, 0, bad)

    def test_missing_duplicate(self):
        for value in [0, 2]:
            with self.assertRaises(ValueError):
                ordered_sum(torch.tensor([[3.0, value]]))


class FreshTests(unittest.TestCase):
    def test_orders(self):
        order = itinerary(271000)
        self.assertEqual(len(order), 240)
        self.assertEqual(sorted(order), sorted(list(range(120)) * 2))
        self.assertEqual(order, itinerary(271000))
        self.assertNotEqual(order, itinerary(271041))

    def test_total(self):
        user = SimpleNamespace(
            membership="silver", payment_methods={"credit_card_123": True}
        )
        api = SimpleNamespace(db=SimpleNamespace(users={"u": user}))
        r = SimpleNamespace(
            cabin="business",
            passengers=[1, 2],
            user_id="u",
            total_baggages=5,
            nonfree_baggages=0,
        )
        self.assertEqual(allowance(api, r), 6)
        self.assertTrue(eligible(api, r, "bag"))
        r.nonfree_baggages = 1
        self.assertFalse(eligible(api, r, "bag"))

    def test_pairing(self):
        a = [[1] * 24 + [0] * 96] * 3
        b = [[1] * 48 + [0] * 72] * 3
        row = interval(a, b)
        self.assertEqual((row["won"], row["lost"]), (72, 0))
        self.assertEqual((row["delta_pp"], row["lo"], row["hi"]), (20, 20, 20))
