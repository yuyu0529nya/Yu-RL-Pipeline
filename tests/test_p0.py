import unittest
from collections import Counter

from experiments.p0_plan import plan
from tau2_rl_pipeline.online_plan import choose, observe, stratified


class ExtendedTests(unittest.TestCase):
    def test_uniform(self):
        order = plan()
        self.assertEqual(len(order), 2496)
        self.assertEqual(Counter(order), Counter({i: 13 for i in range(192)}))

    def test_priority(self):
        history = {}
        for k in range(104):
            picks = choose(k, 271000, history, True, 52)
            self.assertEqual(len(set(picks)), 24)
            observe(history, [(i, [0, 0, 1, 1] if i < 20 else [0] * 4) for i in picks])
        self.assertLessEqual(max(n for _, n in history.values()), 52)

    def test_inverse_propensity(self):
        history = {i: (0 if i % 2 else 20, 10) for i in range(192)}
        s = w = 0
        for seed in range(1000):
            draw = stratified(seed, 8, history)
            self.assertEqual(len({i for i, q, a in draw}), 24)
            for i, q, a in draw:
                self.assertAlmostEqual(a * q, 1 / 8)
                self.assertGreater(q, 1 / 16)
                s += int(i % 2 == 0)
                w += int(i % 2 == 0) * a
        self.assertGreater(s / 24000, 0.65)
        self.assertAlmostEqual(w / 24000, 0.5, delta=0.02)
