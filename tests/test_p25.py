"""CPU checks for idle-team scheduling, decoder eligibility and paired controls."""

import unittest
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

from experiments.p24_ops import SHAPES
from experiments.p25_install import MODES, Tiles
from experiments.p25_route import TEAMS, targets
from experiments.p25_select import JOBS, PAIRS


class TestQueue(unittest.TestCase):
    def test_overlap(self):
        self.assertTrue(all(len(set(t)) == 4 for t in TEAMS))
        for r in range(6):
            self.assertEqual(sum(r in t for t in TEAMS), 2)
            live = [int(i == r) for i in range(6)]
            ranks = targets(r, live, [], 1, False)
            self.assertEqual(len(ranks), 4)
            self.assertNotIn(r, ranks)

    def test_never_preempt(self):
        for state in product(range(3), repeat=6):
            remaining = [int(v == 1) for v in state]
            busy = [i for i, v in enumerate(state) if v == 2]
            idle = {i for i, v in enumerate(state) if v == 0}
            for waiting, used in product((1, 2), (False, True)):
                chosen = targets(3, remaining, busy, waiting, used)
                if idle:
                    self.assertTrue(chosen and set(chosen) <= idle)
                elif any(remaining):
                    self.assertEqual(chosen, [])
                else:
                    self.assertEqual(chosen, [3])
                eligible = (
                    waiting == 1
                    and not used
                    and sum(remaining) <= 1
                    and any(set(t) <= idle for t in TEAMS)
                )
                if eligible:
                    self.assertIn(tuple(chosen), TEAMS)
                else:
                    self.assertLessEqual(len(chosen), 1)

    def test_single_owner(self):
        empty = [0] * 6
        self.assertEqual(targets(3, empty, [], 2, False), [3])
        self.assertEqual(targets(3, empty, [], 1, True), [3])
        self.assertEqual(targets(3, empty, [3], 2, False), [0])
        self.assertEqual(targets(1, empty, [0, 1, 1, 2, 3, 4, 5], 2, True), [0])


class TestTiles(unittest.TestCase):
    def test_captures(self):
        t = Tiles()
        t.layers = 27
        t.captured.update({1: 27, 2: 27, 4: 27, 8: 27})
        with self.assertRaises(RuntimeError):
            t.summary()
        t.captured[16] = 27
        self.assertEqual(t.summary()["modes"], MODES)
        self.assertNotIn(12, t.summary()["captures"])

    def test_capture_only(self):
        fake = SimpleNamespace(
            cuda=SimpleNamespace(is_current_stream_capturing=lambda: True)
        )
        w = SimpleNamespace(
            shape=SHAPES["gate"], requires_grad=False, dtype="bf16", device=0
        )
        layer = SimpleNamespace(
            weight=w,
            bias=None,
            quant_method=SimpleNamespace(apply=lambda *args: "native"),
        )
        state = SimpleNamespace(saved=[], calls=0, escapes=0)
        x = SimpleNamespace(
            shape=(4, 3584),
            ndim=2,
            dtype="bf16",
            device=0,
            is_contiguous=lambda: True,
            data_ptr=lambda: 16,
        )
        tiles = Tiles()
        with (
            patch.dict("sys.modules", {"torch": fake}),
            patch(
                "experiments.p25_install.pack",
                return_value=(SimpleNamespace(nbytes=10), 0),
            ),
            patch("experiments.p25_install.project", return_value="tile") as op,
        ):
            tiles.attach(state, layer)
            for m, mode in MODES.items():
                x.shape = (m, 3584)
                self.assertEqual(layer.quant_method.apply(layer, x), "tile")
                self.assertEqual(op.call_args.args[-1], mode)
            for field, value in (
                ("shape", (3, 3584)),
                ("shape", (24, 3584)),
                ("device", 1),
                ("dtype", "fp16"),
                ("data_ptr", lambda: 1),
                ("is_contiguous", lambda: False),
            ):
                bad = SimpleNamespace(**{**vars(x), field: value})
                self.assertEqual(layer.quant_method.apply(layer, bad), "native")
            self.assertEqual(layer.quant_method.apply(layer, x, 0), "native")
            fake.cuda.is_current_stream_capturing = lambda: False
            self.assertEqual(layer.quant_method.apply(layer, x), "native")
            self.assertEqual(state.calls, len(MODES))
            w.shape = SHAPES["down"]
            with self.assertRaises(ValueError):
                Tiles().attach(state, layer)

    def test_experiment_design(self):
        self.assertEqual(
            [mode for _, mode in JOBS], ["base", "tile", "tail", "both", "both", "base"]
        )
        for pair in [
            ("base", "both"),
            ("base_b", "both_b"),
            ("tail", "both"),
            ("tile", "both"),
        ]:
            self.assertIn(pair, PAIRS)


if __name__ == "__main__":
    unittest.main()
