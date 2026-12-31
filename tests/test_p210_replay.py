"""CPU checks for the offline replacement diagnostic."""

import unittest
from collections import Counter

from experiments.p27_task import SEEDS, STEPS, N, digest
from experiments.p210_replay import (
    ARMS,
    EPOCHS,
    GROUPS,
    OUT,
    PREV,
    SELECTOR,
    _index,
    _plans,
    _read,
    _scores,
    replay,
)
from experiments.r2_inputs import make


def fixture():
    # In epoch 2 the only eligible repeats are 0 and 1. Both selectors agree
    # on 1 only. Order positions differ across seeds.
    mix = []
    for epoch in range(EPOCHS):
        for i in range(N):
            mix.append(
                {
                    "epoch": str(epoch + 1),
                    "case": str(i),
                    "turns": "3" if i == 2 else "2",
                    "mode": "split" if i == 3 else "original",
                    "history": str(i) if i < 4 and epoch < 2 else f"{epoch}/{i}",
                }
            )
    steps = []
    for seed in SEEDS:
        order = make(STEPS, seed)
        for arm in ARMS:
            for step in range(STEPS):
                groups = []
                for slot in range(GROUPS):
                    pos = step * GROUPS + slot
                    case = order[pos]
                    if seed == SELECTOR:
                        value = "8880" if arm == "yu" and case == 0 else "8888"
                    elif case == 1 and pos // N == 1:
                        value = "2222" if arm == "verl" else "0088"
                    else:
                        value = "8888"
                    groups.append(value)
                steps.append(
                    {
                        "seed": str(seed),
                        "arm": arm,
                        "step": str(step + 1),
                        "rewards": "".join(groups),
                    }
                )
    return mix, steps


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mix, cls.steps = fixture()

    def test_seed_alignment_and_denominators(self):
        new = [r.copy() for r in self.mix]
        new[N + 1]["mode"] = "project_long"
        rows = replay(self.mix[::-1], self.steps[::-1], new)
        self.assertEqual(rows, replay(self.mix, self.steps, None))
        self.assertEqual(len(rows), 18)
        by = {(r["plan"], r["arm"], r["seed"]): r for r in rows}
        total = by["selected", "all", "all"]
        self.assertEqual(total["n"], 4)
        self.assertEqual(total["perfect"], 0)
        self.assertEqual(total["other_flat"], 2)
        self.assertEqual(total["mixed_rate"], 0.5)
        self.assertEqual(by["selected", "verl", "271097"]["flat"], 1)
        self.assertEqual(by["selected", "yu", "271041"]["mixed"], 1)
        self.assertEqual(by["repeat", "all", "all"]["n"], 4)
        self.assertTrue(all(r["flat"] + r["mixed"] == r["n"] for r in rows))

    def test_priority_and_cap(self):
        mix = [r.copy() for r in self.mix]
        for epoch in range(3):
            for case in range(15):
                mix[epoch * N + case].update(
                    history=f"key{case}" if epoch or case < 2 else f"once{case}",
                    mode="original",
                    turns="2",
                )
        plans = _plans(_index(mix), _scores(self.steps))
        others = sorted(range(2, 15), key=lambda i: digest(f"p210/2/key{i}"))
        # Case 0 has the most previous visits but is imperfect on one selector.
        self.assertEqual([i for e, i in plans["selected"] if e == 2], [1] + others[:9])
        self.assertEqual({i for e, i in plans["repeat"] if e == 2}, {0, 1, *others[:8]})
        self.assertEqual(
            Counter(e for e, _ in plans["selected"]), Counter({1: 1, 2: 10})
        )

    def test_invalid_inputs(self):
        new = [r.copy() for r in self.mix]
        new[N]["mode"] = "project_long"
        with self.assertRaisesRegex(AssertionError, "project_long"):
            replay(self.mix, self.steps, new)
        with self.assertRaises(AssertionError):
            replay(self.mix, self.steps[:-1], None)
        with self.assertRaises(AssertionError):
            replay(self.mix, [*self.steps, self.steps[-1]], None)
        with self.assertRaises(AssertionError):
            replay(
                self.mix, [dict(self.steps[0], rewards="7" * 96), *self.steps[1:]], None
            )
        with self.assertRaises(AssertionError):
            replay([self.mix[1], *self.mix[1:]], self.steps, None)

    @unittest.skipUnless(
        (PREV / "mix.csv").exists() and (PREV / "steps.csv").exists(),
        "requires the P2-9 portable tables",
    )
    def test_archived_slots(self):
        path = OUT / "mix.csv"
        rows = replay(
            _read(PREV / "mix.csv"),
            _read(PREV / "steps.csv"),
            _read(path) if path.exists() else None,
        )
        totals = {r["plan"]: r for r in rows if r["arm"] == r["seed"] == "all"}
        self.assertEqual(totals["selected"]["n"], 211 * 2 * 2)
        self.assertEqual(totals["selected"]["perfect"], 696)
        self.assertEqual(totals["selected"]["mixed"], 148)
        self.assertEqual(totals["repeat"]["perfect"], 543)
        self.assertEqual(totals["repeat"]["mixed"], 196)


if __name__ == "__main__":
    unittest.main()
