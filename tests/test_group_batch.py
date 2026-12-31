import unittest

from tau2_rl_pipeline.group_batch import windows


class GroupBatchTests(unittest.TestCase):
    def test_all_tails(self):
        for n in range(1, 26):
            for world in (1, 2, 3, 6):
                batches = [list(windows(n, world, r)) for r in range(world)]
                seen = []
                for step, ranks in enumerate(zip(*batches)):
                    active = min(6, n - 6 * step)
                    self.assertTrue(all(len(x) == 6 // world for x in ranks))
                    for rank in ranks:
                        for i, w in rank:
                            self.assertLess(i, n)
                            if w:
                                seen.append(i)
                                self.assertAlmostEqual(w / world, 1 / active)
                self.assertEqual(sorted(seen), list(range(n)))

    def test_bad_topology(self):
        for args in [(4, 4, 1), (4, 3, 3), (4, 1, -1), (4, 0, 0)]:
            with self.assertRaises(ValueError):
                list(windows(*args))
