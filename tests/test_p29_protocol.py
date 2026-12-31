"""P2-9 training inputs, replay integrity, and evaluation pairing."""

import unittest

from experiments.p29_data import split_message
from experiments.p29_export import probe_scores
from experiments.p29_plan import EVALS, JOBS, evaluations


class Protocol(unittest.TestCase):
    def test_split(self):
        a = "USER: Please check for my flight. My preferred date is tomorrow.\nCALL: ok\nTOOL: Today, tomorrow. Thanks for your help."
        b = split_message(a, "seed")
        self.assertEqual(a, b.replace("\nUSER: ", " "))
        self.assertEqual(b.count("USER: "), 2)
        self.assertEqual(b, split_message(a, "seed"))
        self.assertIsNone(
            split_message("USER: a b, c d\nTOOL: One two three. Four five six.", "seed")
        )

    def test_jobs(self):
        self.assertEqual(len(set(JOBS)), 15)
        for mode in ("primary", "controls"):
            a = evaluations(mode)
            self.assertEqual(a, evaluations(mode + "_stress"))
            self.assertEqual(a[::-1], evaluations(mode + "_cold"))
        self.assertEqual(sum(len(evaluations(m)) for m in EVALS), 87)

    def test_probes(self):
        data = [
            {
                "mode": "probe_single",
                "pass": p,
                "case": i,
                "task": 3,
                "arm": "yu",
                "seed": 271000,
                "step": 200,
                "sha": str(i),
                "adapter": "same",
                "joint": 1,
                "call": 1,
                "prediction": 2,
            }
            for p in [1, 2]
            for i in range(770)
        ]
        self.assertEqual(probe_scores(data)[0]["equal"], 770)
        data[-1]["sha"] = "different"
        self.assertEqual(probe_scores(data)[0]["equal"], 769)
        data[-1]["case"] = 0
        with self.assertRaises(AssertionError):
            probe_scores(data)
