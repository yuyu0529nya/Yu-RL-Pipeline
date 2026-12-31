import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from experiments.p1_air_stats import interval
from experiments.p1_session import Session, acknowledged, parse, proposal
from experiments.p1_share import split_mlp, validate_links


class SharingTests(unittest.TestCase):
    def test_packed_gate_up_preserves_storage(self):
        pair = torch.arange(24, dtype=torch.bfloat16).reshape(8, 3)
        down = torch.zeros((3, 4), dtype=pair.dtype)
        gate, up, original = split_mlp(pair, down)
        self.assertTrue(torch.equal(gate, pair[:4]))
        self.assertTrue(torch.equal(up, pair[4:]))
        self.assertEqual(pair.data_ptr(), gate.data_ptr())
        self.assertEqual(up.data_ptr(), pair[4].data_ptr())
        self.assertIs(original, down)
        for wrong in (down.T, down.float()):
            with self.assertRaises(ValueError):
                split_mlp(pair, wrong)

    def test_detect_rebinding_or_inplace_update(self):
        m = torch.nn.Linear(3, 4, bias=False)
        m.requires_grad_(False)
        ref = (m, m.weight.data_ptr(), m.weight._version)
        rep = SimpleNamespace(shared_refs=[ref] * 84)
        m.weight.add_(1)
        with self.assertRaises(AssertionError):
            validate_links(rep)
        m.weight = torch.nn.Parameter(torch.ones_like(m.weight), requires_grad=False)
        with self.assertRaises(AssertionError):
            validate_links(rep)


def call(name, **args):
    return (
        "<tool_call>" + json.dumps({"name": name, "arguments": args}) + "</tool_call>"
    )


class SandboxTests(unittest.TestCase):
    def test_exactly_one_tool(self):
        s = call("get_reservation_details", reservation_id="XYZ")
        self.assertEqual(parse(s)[1], {"reservation_id": "XYZ"})
        self.assertIsNone(parse("Do you confirm?"))
        for x in (
            s + s,
            s + " extra",
            s[:-1],
            '<tool_call>{"name":"x","name":"y","arguments":{}}</tool_call>',
        ):
            with self.assertRaises(ValueError):
                parse(x)

    def test_proposal_and_receipt(self):
        self.assertFalse(proposal("bag", "Add a bag on XYZ?", "XYZ"))
        self.assertFalse(proposal("bag", "Add a bag for $50 on XYZ1?", "XYZ"))
        self.assertTrue(proposal("bag", "Add a bag for $50 on XYZ?", "XYZ"))
        self.assertFalse(acknowledged("cancel", "XYZ has not been cancelled", "XYZ"))
        self.assertTrue(acknowledged("decline", "XYZ has not been cancelled", "XYZ"))
        self.assertTrue(acknowledged("cancel", "XYZ was cancelled", "XYZ"))
        self.assertFalse(acknowledged("decline", "XYZ cancellation confirmed", "XYZ"))

    @patch("experiments.p1_session.private_copy")
    def test_refusal_protects_db(self, copy):
        r = SimpleNamespace(
            flights=[SimpleNamespace(flight_number="FL01", date="2024-05-20")]
        )
        api = SimpleNamespace(db=SimpleNamespace(reservations={"XYZ": r}))
        case = {"kind": "decline", "rid": "XYZ", "uid": "user", "target": "same"}
        copy.return_value.db.get_hash.return_value = "same"
        for final, reason in (
            ("XYZ remains active", "success"),
            (call("cancel_reservation", reservation_id="XYZ"), "unapproved_write"),
        ):
            s = Session(api, case)
            s.receive(call("get_reservation_details", reservation_id="XYZ"))
            s.receive("FL01 on 2024-05-20")
            s.receive("Please confirm cancellation of XYZ?")
            self.assertFalse(s.approved)
            s.receive(final)
            self.assertEqual(s.reason, reason)
            self.assertFalse(s.changed)
        self.assertEqual(copy.return_value.use_tool.call_count, 2)

    def test_stratified_interval(self):
        a = [[0] * 240] * 3
        b = [[1] * 48 + [0] * 192] * 3
        x = interval(a, b)
        self.assertEqual((x["won"], x["lost"]), (144, 0))
        self.assertEqual((x["delta_pp"], x["lo"], x["hi"]), (20, 20, 20))
