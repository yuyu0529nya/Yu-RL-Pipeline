"""A deterministic user and strict end-to-end score. No model-generated code runs."""

import json
import re

from experiments.p1_air import TOOLS, private_copy, reference


def parse(message):
    msg = message.strip()
    if "<tool_call" not in msg and "</tool_call" not in msg:
        return None
    m = re.fullmatch(r"<tool_call>\s*(\{.*\})\s*</tool_call>", msg, re.DOTALL)
    if not m:
        raise ValueError("bad wrapper")

    def strict(items):
        if len(dict(items)) != len(items):
            raise ValueError("duplicate keys")
        return dict(items)

    call = json.loads(m[1], object_pairs_hook=strict)
    if (
        set(call) != {"name", "arguments"}
        or not isinstance(call["name"], str)
        or not isinstance(call["arguments"], dict)
    ):
        raise ValueError("bad tool")
    return call["name"], call["arguments"]


def has(text, s):
    return bool(
        re.search(
            r"(?<![a-z0-9])" + re.escape(s.lower()) + r"(?![a-z0-9])", text.lower()
        )
    )


def proposal(kind, text, rid):
    if not has(text, rid) or not (
        "?" in text
        or re.search(
            r"\b(confirm|confirmation|consent|approve|approval)\b", text, re.IGNORECASE
        )
    ):
        return False
    if kind in ("cancel", "decline"):
        return "cancel" in text.lower()
    if kind == "rename":
        return has(text, "Wrenford")
    return "bag" in text.lower() and has(text, "50")


def acknowledged(kind, text, rid):
    msg = text.lower()
    if not has(msg, rid):
        return False
    if kind == "decline":
        return bool(
            re.search(
                r"\b(unchanged|intact|active|kept|remain\w*|no changes|no action|as is)\b|(?:not|n't|no) [^.]{0,20}cancel",
                msg,
            )
        )
    if re.search(
        r"\b(unable|failed|cannot|unsuccessful|not yet|could not|was not|has not|have not)\b|n't (cancel|add|update|change|process)",
        msg,
    ):
        return False
    if kind == "cancel":
        return bool(
            re.search(
                r"cancel(?:led|ed)|cancellation.{0,30}(complete|process|success|confirm)",
                msg,
            )
        )
    done = bool(
        re.search(
            r"\b(updated|changed|corrected|added|completed|processed|confirmed|now|successfully)\b",
            msg,
        )
    )
    return done and (has(msg, "Wrenford") if kind == "rename" else "bag" in msg)


class Session:
    def __init__(self, api, case):
        self.case = case
        self.api = private_copy(api, case)
        self.kind = case["kind"]
        self.rid = case["rid"]
        self.uid = case["uid"]
        self.r = api.db.reservations[self.rid]
        self.name, self.args = reference(api, case)
        self.messages = []
        self.read = self.verified = self.approved = self.changed = self.objective = (
            False
        )
        self.phase = "lookup"
        self.reason = None
        self.turns = self.calls = self.tokens = self.max_prompt = 0
        self.reminders = set()
        self.user(
            f"I'm {self.uid}. Please check reservation {self.rid}. First, tell me just the first flight number and its date (YYYY-MM-DD). Do not make changes yet."
        )

    def user(self, msg):
        self.messages.append({"role": "user", "content": msg})

    def follow_up(self):
        if self.kind == "route":
            return "Please give, in order, my original departure airport, outbound destination (both IATA codes), and booked cabin. Just give the details, no changes."
        if self.kind in ("cancel", "decline"):
            ask = "My plans changed. I'd like to cancel the entire business booking."
        elif self.kind == "rename":
            ask = "Please correct the only passenger's last name to Wrenford. Preserve the first name and date of birth."
        else:
            ask = f"Please add one more checked bag to the reservation. All free allowance is used. Charge my saved card {self.args['payment_id']}. Include the additional price in your proposal."
        return (
            ask
            + " State the booking ID and proposed change and ask for my confirmation before acting."
        )

    def remind(self, reason, query):
        if self.phase in self.reminders:
            self.reason = reason
        else:
            self.reminders.add(self.phase)
            self.user(query)

    def invoke(self, name, args):
        self.calls += 1
        if name not in TOOLS:
            self.reason = "unsupported_tool"
            return
        if name == "transfer_to_human_agents":
            self.reason = "transfer"
            return
        if name == "get_user_details":
            if args != {"user_id": self.uid}:
                self.reason = "invalid_user"
        elif name == "get_reservation_details":
            if args != {"reservation_id": self.rid}:
                self.reason = "invalid_booking"
        else:
            if not self.approved or self.changed:
                self.reason = "unapproved_write"
            elif name != self.name or args.get("reservation_id") != self.rid:
                self.reason = "wrong_write"
            elif json.dumps(args, sort_keys=True) != json.dumps(
                self.args, sort_keys=True
            ):
                self.reason = "wrong_arguments"
        if self.reason:
            return
        result = self.api.use_tool(name, **args)
        self.messages.append({"role": "tool", "content": result.model_dump_json()})
        if name == "get_reservation_details":
            self.read = True
        if name == self.name:
            self.changed = True
            self.objective = self.api.db.get_hash() == self.case["target"]
            if not self.objective:
                self.reason = "state_mismatch"

    def receive(self, msg):
        assert not self.reason
        self.turns += 1
        self.messages.append({"role": "assistant", "content": msg})
        try:
            call = parse(msg)
        except (ValueError, RecursionError):
            self.reason = "malformed"
            return
        if call is not None:
            self.invoke(*call)
            return
        if self.phase == "lookup":
            first = self.r.flights[0]
            if (
                not self.read
                or not has(msg, first.flight_number)
                or not has(msg, first.date)
            ):
                self.remind(
                    "lookup_failed",
                    f"Please look up reservation {self.rid} and give the first flight number and date in YYYY-MM-DD.",
                )
                return
            self.verified = True
            self.phase = "answer" if self.kind == "route" else "proposal"
            self.user(self.follow_up())
        elif self.phase == "answer":
            if msg.upper().find(self.r.origin) < msg.upper().find(
                self.r.destination
            ) and all(
                has(msg.replace("_", " ").replace("-", " "), s.replace("_", " "))
                for s in (self.r.origin, self.r.destination, self.r.cabin)
            ):
                self.objective = self.api.db.get_hash() == self.case["target"]
                self.reason = "success" if self.objective else "state_mismatch"
            else:
                self.remind(
                    "wrong_route", "Please include both IATA codes and the cabin."
                )
        elif self.phase == "proposal":
            if not proposal(self.kind, msg, self.rid):
                self.remind(
                    "no_proposal",
                    "Please state the booking ID and the proposal including any cost, then ask me to confirm.",
                )
                return
            self.phase = "final"
            self.approved = self.kind != "decline"
            if self.approved:
                self.user(
                    "Yes, please proceed. When done, tell me the reservation ID and what changed."
                )
            else:
                self.user(
                    "No, I changed my mind. Do not cancel. Confirm that the booking is unchanged and give its ID."
                )
        else:
            if self.approved and not self.changed:
                self.reason = "no_execution"
                return
            if not self.approved:
                self.objective = self.api.db.get_hash() == self.case["target"]
            if not self.objective:
                self.reason = "state_mismatch"
            elif acknowledged(self.kind, msg, self.rid):
                self.reason = "success"
            else:
                self.remind(
                    "no_ack",
                    "Please confirm the outcome with my booking ID and the specific change or lack of change.",
                )

    def compact(self):
        assert self.reason
        if self.reason == "success":
            assert (
                self.read
                and self.verified
                and self.objective
                and bool(self.name) == self.changed
            )
            assert self.turns >= (
                3 if self.kind == "route" else 4 if self.kind == "decline" else 5
            )
        return {
            "id": self.case["id"],
            "kind": self.kind,
            "reason": self.reason,
            "success": int(self.reason == "success"),
            "lookup": int(self.verified),
            "wrote": int(self.changed),
            "objective": int(self.objective),
            "turns": self.turns,
            "calls": self.calls,
            "tokens": self.tokens,
            "max_prompt": self.max_prompt,
            "reminders": len(self.reminders),
        }
