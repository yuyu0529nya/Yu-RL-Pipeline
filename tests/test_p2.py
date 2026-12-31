import json
import unittest

from experiments.framework_export import score
from experiments.p2_gate import Group, certificate, replay, uniform
from experiments.p2_matrix import CAPS, MATRIX
from experiments.r2_inputs import make

GOLD = {"name": "lookup", "arguments": {"id": "abc"}}
GOOD = 'lookup", "arguments": {"id": "abc"}}'
BAD = GOOD.replace("abc", "def")
END = "</tool_call>"


class CertificateTests(unittest.TestCase):
    def test_incomplete(self):
        for i in range(len(GOOD + END)):
            self.assertIsNone(certificate((GOOD + END)[:i], GOLD))
        self.assertIsNone(certificate(GOOD + " \n\t</tool_c", GOLD))
        self.assertIsNone(certificate(BAD + "\ufffd", GOLD))
        self.assertIsNone(certificate(GOOD[:-1], GOLD))
        self.assertEqual(certificate(GOOD, GOLD, True), 0)
        self.assertEqual(certificate(GOOD + "\n " + END + "tail", GOLD), 1)
        self.assertEqual(certificate(GOOD + "abc", GOLD), 0)

    def test_invalid_bytes_after_closed_call(self):
        for prefix, expected in [(GOOD, 1), (BAD, 0)]:
            suffix = "extra" + "\ufffd" + GOOD + END
            self.assertEqual(certificate(prefix + END + suffix, GOLD), expected)
            self.assertIsNone(certificate(prefix + "\ufffd" + END, GOLD))
            self.assertIsNone(certificate(prefix + "</tool_" + "\ufffd", GOLD))
        self.assertEqual(score(GOOD + END + "\ufffd", GOLD), 1)

    def test_defer_cancellation_until_prefix_is_verifiable(self):
        from experiments.p2_gate import can_retire

        g = Group(GOLD)
        for k in range(4):
            g.update(k, list(BAD), False, "".join)
        self.assertTrue(can_retire([g], "".join))
        g.update(1, list(BAD + "\ufffd"), False, "".join)
        self.assertFalse(can_retire([g], "".join))
        g.update(1, list(BAD + "字"), False, "".join)
        self.assertTrue(can_retire([g], "".join))

    def test_duplicate_keys(self):
        incomplete = 'wrong", "arguments": {"id":"zzz"}, '
        self.assertIsNone(certificate(incomplete, GOLD))
        corrected = incomplete + '"name": "lookup", "arguments": {"id":"abc"}}' + END
        self.assertEqual(certificate(corrected, GOLD), 1)

    def test_suffix_invariance(self):
        for pre in [
            GOOD + END,
            GOOD + " x",
            BAD,
            BAD + END,
            GOOD + " \n</toXX",
            GOOD + "\t\n" + END,
            "junk" + END,
        ]:
            self.assertIsNotNone(certificate(pre, GOLD))
            for suffix in [
                "",
                " ",
                GOOD,
                END,
                END + END,
                '"' + END,
                "}",
                "\u00a0" + END,
            ]:
                self.assertEqual(certificate(pre, GOLD), score(pre + suffix, GOLD))

    def test_group_requires_every_answer(self):
        self.assertFalse(uniform([0, 0, 0, None]))
        self.assertFalse(uniform([0, 1, 0, 0]))
        g = Group(GOLD)
        for i in range(3):
            g.update(i, list(BAD + "a" * 12), False, "".join)
        self.assertIsNone(g.collect())
        g.update(3, list(GOOD + END), False, "".join)
        self.assertIsNone(g.collect())
        for i in range(4):
            g.update(i, list((GOOD if i == 3 else BAD) + END + "tail"), True, "".join)
        self.assertEqual(g.collect()[1:], ([0, 0, 0, 1], []))
        self.assertIsNone(g.collect())

    def test_replay(self):
        for yes in range(5):
            group = [
                list((GOOD if i < yes else BAD) + END + "tail" * 60) for i in range(4)
            ]
            kept, rewards = replay(group, GOLD, "".join)
            self.assertEqual(rewards, [int(i < yes) for i in range(4)])
            self.assertEqual(kept == group, 0 < yes < 4)

    def test_matrix(self):
        self.assertEqual(
            set(MATRIX), {(a, c) for a in ("base", "tuned", "yu") for c in CAPS}
        )
        self.assertEqual(len(MATRIX), 12)
        self.assertEqual(sorted(make(24, 271000)), sorted(list(range(192)) * 3))
        self.assertEqual(json.loads('{"name": "' + GOOD), GOLD)


class EngineTests(unittest.TestCase):
    def test_abort_scope(self):
        from types import SimpleNamespace

        from experiments.p2_gate import drain

        class Engine:
            def __init__(self):
                self.active = set(range(8))
                self.iteration = 0
                self.aborted = {}

            def has_unfinished_requests(self):
                return bool(self.active)

            def step(self):
                self.iteration += 1
                result = []
                for i in sorted(self.active):
                    body = GOOD if i != 7 else BAD
                    ids = list(body + END + "x" * self.iteration)
                    finished = (i >= 4 and self.iteration == 2) or self.iteration == 3
                    if finished:
                        self.active.remove(i)
                    result.append(
                        SimpleNamespace(
                            request_id=str(i),
                            finished=finished,
                            outputs=[SimpleNamespace(token_ids=ids)],
                        )
                    )
                return result

            def abort_request(self, ids):
                for item in ids:
                    self.aborted[int(item)] = self.iteration
                    self.active.remove(int(item))

        tok = SimpleNamespace(decode=lambda x, **kwargs: "".join(x))
        for rank_only in [True, False]:
            engine = Engine()
            found = list(
                drain(
                    engine,
                    [(i, {"gold": GOLD}) for i in [0, 1]],
                    0,
                    tok,
                    1024,
                    rank_only,
                )
            )
            self.assertEqual(len(found), 2)
            self.assertEqual(
                engine.aborted, {i: 2 if rank_only else 1 for i in range(4)}
            )
            self.assertEqual(found[1][2], [1, 1, 1, 0])
            self.assertFalse(found[1][-1])
