"""Check selection, cache footprint and fallback predicates without CUDA."""

import unittest
from types import SimpleNamespace

from experiments.p24_ops import SHAPES, eligible, layout
from experiments.p24_select import JOBS, PAIRS


class TestP24(unittest.TestCase):
    def test_coverage(self):
        for mode, expected in (("gate", 32), ("both", 32), ("wide", 66), ("down", 28)):
            plan = layout(mode)
            self.assertEqual(len(plan), len(set(plan)))
            n = 0
            for index, projection in plan:
                self.assertIn(index, range(28))
                rows, k = SHAPES[projection]
                n += rows * k
            self.assertEqual(n * 3 // 2, expected * 101842944)
        self.assertNotIn((0, "gate"), layout("wide"))
        self.assertEqual(len(layout("wide")), 39)

    def test_input_guard(self):
        w = SimpleNamespace(dtype="bf16", device=0)
        x = SimpleNamespace(
            shape=(1, 3584),
            dtype="bf16",
            device=0,
            is_contiguous=lambda: True,
            data_ptr=lambda: 32,
        )
        self.assertTrue(eligible(x, w, SHAPES["gate"]))
        self.assertFalse(eligible(x, w, SHAPES["down"]))
        for field, value in (
            ("shape", (2, 3584)),
            ("shape", (3584,)),
            ("dtype", "fp16"),
            ("device", 1),
            ("data_ptr", lambda: 2),
            ("is_contiguous", lambda: False),
        ):
            with self.subTest(field=field):
                bad = SimpleNamespace(**{**vars(x), field: value})
                self.assertFalse(eligible(bad, w, SHAPES["gate"]))

    def test_order_and_ablations(self):
        self.assertEqual(
            [m for n, m in JOBS], ["base", "share", "wide_3", "wide_3", "base"]
        )
        self.assertIn(("share", "wide"), PAIRS)
        self.assertIn(("base", "share"), PAIRS)
        self.assertIn(("base_b", "wide_b"), PAIRS)


if __name__ == "__main__":
    unittest.main()
