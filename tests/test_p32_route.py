"""No Ray or GPU dependency for scheduler and padding invariants."""

import unittest
from random import Random

from experiments.p27_task import CAP, WIDTH
from experiments.p32_compact import PAD, TESTED, window
from experiments.p32_route import MODES, Dispatcher


def group(x=800, y=600, mixed=True):
    prompt = [PAD] * (WIDTH - x) + [42] * x
    rows = [prompt + [3] * (y - k) for k in range(4)]
    return rows, ([0, 1, 2, 3] if mixed else [0.25] * 4)


class Scheduling(unittest.TestCase):
    def test_short_padding_and_full_cap(self):
        for x, y in [(312, 540), (736, 1280), (1536, 1280), (1520, 623), (1440, 994)]:
            w = window(group(x, y))
            self.assertIn(w.length, TESTED)
            self.assertLessEqual(w.left, WIDTH - x)
            self.assertGreaterEqual(w.right, WIDTH + y)
            self.assertLessEqual(w.right, WIDTH + CAP)
            self.assertEqual(w.longest, y)
        self.assertEqual(window(group(300, 500)).length, 1216)

    def test_no_guessing_or_truncation(self):
        x = group()
        x[0][0][10] = 1
        with self.assertRaises(AssertionError):
            window(x)
        with self.assertRaises(AssertionError):
            window(group(123, CAP + 1))

    def test_no_backlog_on_assigned_learner(self):
        d = Dispatcher("pool", True)
        d.accept(4, group(850))
        d.accept(5, group(1500))
        self.assertIsNone(d.take())
        for i in range(4):
            d.accept(i, group(mixed=False))
        rank, item = d.take()
        self.assertEqual((rank, item.slot), (0, 5))
        self.assertIsNone(d.take())
        d.release(0)
        self.assertEqual(d.take()[1].slot, 4)

    def test_early_launch_budget(self):
        d = Dispatcher("early", True)
        for i in range(3):
            d.accept(i, group())
        self.assertEqual(d.take()[0], 0)
        d.release(0)
        self.assertIsNone(d.take())
        d.accept(3, group())
        self.assertEqual(d.take()[0], 0)

    def test_random_event_orders(self):
        for seed in range(50):
            for mode in MODES:
                rng = Random(seed)
                d = Dispatcher(mode, bool(seed % 2))
                arrivals = list(range(24))
                rng.shuffle(arrivals)
                mixed = {i for i in arrivals if rng.random() < seed / 49}
                sent = []
                while arrivals or d.busy or d.queue:
                    if d.busy and (not arrivals or rng.random() < 0.35):
                        d.release(rng.choice(sorted(d.busy)))
                    elif arrivals:
                        slot = arrivals.pop()
                        d.accept(slot, group(400 + slot * 40, mixed=slot in mixed))
                    else:
                        self.fail("scheduler stalled")
                    while (answer := d.take()) is not None:
                        rank, task = answer
                        self.assertIn(task.slot, d.seen)
                        sent.append(task.slot)
                        if mode == "barrier":
                            self.assertFalse(arrivals)
                        if mode == "local":
                            self.assertEqual(rank, task.origin)
                        self.assertLessEqual(d.left[rank], int(mode == "early"))
                self.assertEqual(sorted(sent), sorted(mixed))


if __name__ == "__main__":
    unittest.main()
