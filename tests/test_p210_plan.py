"""P2-10 input integrity, message preservation and schedule guards."""

import unittest

from experiments.p27_task import HEAD, TAIL, compact, digest, encode
from experiments.p210_data import project, short_version, visible
from experiments.p210_plan import JOBS, checkpoint, evaluations
from experiments.p210_source import reference


class PlanTest(unittest.TestCase):
    def test_projection(self):
        payload = compact(
            {
                "reservation_id": "ABC",
                "passengers": ["unknown"] * 20,
                "flights": [
                    {"flight_number": "XYZ", "date": "2024-03-12", "price": 111}
                ],
            }
        )
        z = project(payload)
        self.assertTrue(z.startswith("[selected fields] "))
        self.assertIn("ABC", z)
        self.assertIn("XYZ", z)
        self.assertNotIn("price", z)
        self.assertNotIn("passengers", z)
        self.assertEqual(project("status unknown"), "status unknown")
        self.assertFalse(
            visible(
                {"name": "get_user_details", "arguments": {"user_id": "MISSING"}}, z
            )
        )

    def test_message_boundaries(self):
        api = {"name": "get_user_details", "arguments": {"user_id": "ABC"}}
        nxt = {
            "name": "get_reservation_details",
            "arguments": {"reservation_id": "RSV"},
        }
        data = {
            "messages": [
                {"role": "user", "content": "Account ABC"},
                {"role": "assistant", "tool_calls": [api]},
                {
                    "role": "tool",
                    "content": compact({"reservations": ["RSV"], "address": "x" * 300}),
                },
                {"role": "user", "content": "Help me\nwith this\n"},
                {"role": "assistant", "tool_calls": [nxt]},
            ]
        }
        raw, alt, gold = reference(data, 1)
        self.assertEqual(
            gold,
            {
                "call": nxt,
                "evidence": {"user_turns": 2, "prior_calls": ["get_user_details"]},
            },
        )
        self.assertTrue(alt.endswith("Help me\nwith this\n"))
        self.assertNotIn("get_reservation_details", alt)

        class Words:
            def decode(self, ids):
                return HEAD + raw + TAIL

            def encode(self, text, add_special_tokens=False):
                return [1] if alt in text else [2]

        row = {"x": encode(Words(), raw), "gold": gold, "history": digest(raw)}
        self.assertEqual(short_version(Words(), row, data)["x"], [1])
        with self.assertRaises(ValueError):
            reference(data, 2)

    def test_six_jobs(self):
        self.assertEqual(len(JOBS), 6)
        self.assertEqual(evaluations("primary")[::-1], evaluations("primary_cold"))
        self.assertEqual(evaluations("primary"), evaluations("primary_stress"))
        self.assertEqual(len(evaluations("curve")), 36)
        for name, k in evaluations("primary"):
            self.assertEqual(k, 200)
            self.assertEqual(checkpoint(name, k).parts[:3], ("results", "p210", name))
        for mode in ("controls", "prior"):
            with self.assertRaises(AssertionError):
                evaluations(mode)
        with self.assertRaises(AssertionError):
            checkpoint("data_271000", 200)
