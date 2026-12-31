import unittest

from tau2_rl_pipeline.online_plan import choose, observe


class PlannerTests(unittest.TestCase):
    def test_equal_coverage_budget_and_cap(self):
        for adaptive in (False, True):
            history = {}
            for step in range(24):
                picks = choose(step, 11000, history, adaptive)
                self.assertEqual(len(set(picks)), 24)
                self.assertEqual(len(picks), 24)
                if step < 8:
                    self.assertEqual(picks, list(range(24 * step, 24 * step + 24)))
                observe(
                    history, [(i, [i % 2, 0, 1 if i % 5 == 0 else 0, 0]) for i in picks]
                )
            visits = [n for _, n in history.values()]
            self.assertEqual(len(visits), 192)
            self.assertEqual(sum(visits), 576)
            self.assertLessEqual(max(visits), 12)
            if not adaptive:
                self.assertEqual(set(visits), {3})

    def test_priority_uses_past_hits(self):
        past = {i: (2 if i < 16 else 0, 1) for i in range(192)}
        copy = past.copy()
        idx = choose(8, 1, past, True)
        self.assertTrue(set(range(16)) <= set(idx))
        self.assertEqual(past, copy)
        self.assertEqual(idx, choose(8, 1, past, True))

    def test_reject_missing_data(self):
        with self.assertRaises(ValueError):
            choose(8, 10, {}, True)
        with self.assertRaises(ValueError):
            observe({}, [(4, [1, 0, 1])])
