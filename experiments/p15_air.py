"""New user-disjoint tasks plus independent teacher conversations. No P1 test reuse."""

import json
import os
import re
from pathlib import Path

from experiments import p1_air as world
from experiments.p1_session import Session
from experiments.p15_stats import LOG, OUT, digest

N = 24
KINDS = ("cancel", "decline", "rename", "bag", "route")
TEST = LOG / "holdout.json"
DEMOS = LOG / "teacher.json"
PLAN = OUT / "protocol.json"
EPOCHS = 2
LR = 1e-4
ARMS = ("initial", "base", "tuned", "new", "mix", "det", "bat")
EXTRA = ("yu", "ipc")


def allowance(api, r):
    status = api.db.users[r.user_id].membership
    return len(r.passengers) * (
        {"regular": 0, "silver": 1, "gold": 2}[status]
        + {"basic_economy": 0, "economy": 1, "business": 2}[r.cabin]
    )


def eligible(api, r, kind):
    if kind == "bag":
        return (
            bool(world.card(api, r))
            and not r.nonfree_baggages
            and r.total_baggages <= allowance(api, r)
        )
    return world.eligible(api, r, kind)


class FlightSession(Session):
    def __init__(self, api, case):
        super().__init__(api, case)
        if self.kind == "bag":
            self.args["total_baggages"] = allowance(api, self.r) + 1
        if case["split"] == "test":
            self.messages[0]["content"] = (
                f"Account {self.uid}, booking {self.rid}. Before we do anything else, could you look up the flight code and departure date (YYYY-MM-DD) of my very first leg? No edits for now."
            )

    def follow_up(self):
        if self.kind == "bag":
            count = self.args["total_baggages"]
            card = self.args["payment_id"]
            if self.case["split"] == "train":
                return f"Increase my checked bags to {count} total, of which one is paid. Please charge {card}. State the booking ID and the cost, and ask before proceeding."
            return f"Make the new checked luggage total {count} (one non-free item). Use my stored card {card}. Before the update please quote the fee and request my approval, naming my reservation."
        if self.case["split"] == "train":
            return super().follow_up()
        if self.kind == "route":
            return "For the outbound trip please list the original airport, the final destination (IATA codes, in this order), and my cabin. No edits."
        if self.kind == "rename":
            action = "The only traveler needs a surname correction to Wrenford. Keep the given name and birthdate as they are."
        else:
            action = "I have a change of plans and want to cancel the whole business class booking."
        return (
            action
            + " Please recap the action with the confirmation number and ask for my permission first."
        )


def select(api):
    from tokenizers import Tokenizer

    prior = json.loads(world.BANK.read_text())
    banned = {c["uid"] for c in prior}
    p0 = Path("long/p0/eval_bank.json")
    tok = Tokenizer.from_file(os.environ["MODEL"] + "/tokenizer.json")
    corpus = "\n".join(
        p.read_text()
        for p in [
            world.DATA / "tasks.json",
            *sorted(Path(os.environ["P0_DATA"]).glob("*.jsonl")),
        ]
    )
    corpus += "\n" + "\n".join(
        tok.decode(x["x"]) + str(x["gold"]) for x in json.loads(p0.read_text())
    )
    corpus = corpus.lower()
    mentions = set(re.findall(r"[a-z0-9_]+", corpus))
    usable = [
        r
        for r in api.db.reservations.values()
        if r.user_id not in banned
        and r.created_at[:10] <= "2024-05-15"
        and all(
            x.date > "2024-05-15"
            and api._get_flight_instance(x.flight_number, x.date).status == "available"
            for x in r.flights
        )
    ]
    test_users = set()
    orders = set()
    cases = []
    initial = api.db.get_hash()
    for split in ("test", "train"):
        for kind in KINDS:
            if split == "train" and kind == "decline":
                # Mirror the same proposal with a different customer decision.
                for j, original in enumerate(cases[-N:]):
                    assert original["kind"] == "cancel" and original["split"] == "train"
                    cases.append(
                        {
                            **original,
                            "kind": kind,
                            "id": f"train-decline-{j:02}",
                            "target": initial,
                        }
                    )
                continue
            choices = sorted(
                (r for r in usable if eligible(api, r, kind)),
                key=lambda r: world.sha(
                    f"p15-v1/{split}/{kind}/{r.reservation_id}".encode()
                ),
            )
            count = 0
            for r in choices:
                uid, rid = r.user_id, r.reservation_id
                if uid in test_users or rid in orders:
                    continue
                if split == "test":
                    if (
                        uid.lower() in mentions
                        or rid.lower() in mentions
                        or uid.lower() in corpus
                        or rid.lower() in corpus
                    ):
                        continue
                    test_users.add(uid)
                orders.add(rid)
                case = {
                    "id": f"{split}-{kind}-{count:02}",
                    "split": split,
                    "kind": kind,
                    "uid": uid,
                    "rid": rid,
                }
                s = FlightSession(api, case)
                if s.name:
                    s.api.use_tool(s.name, **s.args)
                case["target"] = s.api.db.get_hash() if s.name else initial
                assert (case["target"] != initial) == bool(s.name)
                cases.append(case)
                count += 1
                if count == N:
                    break
            if count != N:
                raise RuntimeError((split, kind, count))
    assert api.db.get_hash() == initial
    test, train = cases[: 5 * N], cases[5 * N :]
    assert len({c["uid"] for c in test}) == 5 * N
    assert not {c["uid"] for c in train} & test_users
    assert len(orders) == 9 * N
    return train, test


def teacher(api, c):
    s = FlightSession(api, c)

    def tool(name, args):
        return (
            "<tool_call>\n"
            + json.dumps({"name": name, "arguments": args})
            + "\n</tool_call>"
        )

    rid = s.rid
    s.receive(tool("get_reservation_details", {"reservation_id": rid}))
    f = s.r.flights[0]
    s.receive(f"Your first flight is {f.flight_number} on {f.date}.")
    if s.kind == "route":
        s.receive(
            f"Departure: {s.r.origin}. Outbound destination: {s.r.destination}. Cabin: {s.r.cabin.replace('_', ' ')}."
        )
    else:
        if s.kind == "rename":
            what = "correct the passenger's last name to Wrenford without changing the first name or birthdate"
        elif s.kind == "bag":
            what = f"update checked bags to {s.args['total_baggages']} total, with one paid bag at $50 on {s.args['payment_id']}"
        else:
            what = "cancel all flights and refund the original payment methods within 5 to 7 business days"
        s.receive(f"For reservation {rid}, I can {what}. Do you confirm?")
        if s.name:
            s.receive(tool(s.name, s.args))
        ack = {
            "cancel": "cancelled, with refunds to the original payment methods within 5 to 7 business days",
            "decline": "unchanged, as requested",
            "bag": f"updated to {s.args.get('total_baggages')} checked bags with a $50 fee",
            "rename": "updated with the corrected surname Wrenford",
        }[s.kind]
        s.receive(f"Reservation {rid} is {ack}.")
    assert s.compact()["success"] and s.reason == "success"
    if c["split"] == "train" and s.kind == "rename":
        # Vary supervised surnames and leave the test surname unseen in these demonstrations.
        new = ["Northwell", "Lane", "Harker", "Alcott", "Orton", "Kingsley"][
            int(c["id"][-2:]) % 6
        ]
        return json.loads(json.dumps(s.messages).replace("Wrenford", new))
    return s.messages


def encode(tok, api, messages):
    system = {
        "role": "system",
        "content": (world.DATA / "policy.md").read_text() + "\n" + world.GUIDE,
    }
    tools = world.schemas(api)

    def ids(msgs, gen=False):
        return tok.apply_chat_template(
            [system, *msgs], tools=tools, tokenize=True, add_generation_prompt=gen
        )

    full = ids(messages)
    labels = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        prefix = ids(messages[:i], True)
        assert full[: len(prefix)] == prefix
        end = full.index(tok.eos_token_id, len(prefix))
        assert end - len(prefix) < world.MAX_REPLY
        labels.extend(range(len(prefix), end + 1))
    assert len(full) < world.LIMIT and labels and len(set(labels)) == len(labels)
    return {"ids": full, "labels": labels}


def save_once(path, value):
    data = json.dumps(value, indent=2 if path == PLAN else None)
    if path.exists():
        assert path.read_text() == data
    else:
        with path.open("x") as f:
            f.write(data)


def freeze():
    from transformers import AutoTokenizer

    OUT.mkdir(parents=True, exist_ok=True)
    api = world.load_world()
    tok = AutoTokenizer.from_pretrained(os.environ["MODEL"])
    train, test = select(api)
    for c in test:
        teacher(api, c)
    messages = [teacher(api, c) for c in train]
    blob = json.dumps(messages).lower()
    assert not any(c["uid"].lower() in blob or c["rid"].lower() in blob for c in test)
    demos = [encode(tok, api, msgs) for msgs in messages]
    save_once(TEST, test)
    save_once(DEMOS, demos)
    inputs = [
        TEST,
        DEMOS,
        world.BANK,
        world.DATA / "db.json",
        world.DATA / "policy.md",
        world.ROOT / "src/tau2/domains/airline/tools.py",
        Path("long/p0/eval_bank.json"),
        *sorted(Path(os.environ["P0_DATA"]).glob("*.jsonl")),
    ]
    src = [
        Path("experiments") / (f + ".py")
        for f in [
            "p15_air",
            "p15_sft",
            "p15_eval",
            "p15_report",
            "p15_prefix",
            "p15_gemv",
            "p15_shrink",
            "p1_session",
            "p1_eval",
            "p1_air",
        ]
    ]
    save_once(
        PLAN,
        {
            "n": len(test),
            "per_kind": N,
            "kinds": KINDS,
            "oracle_success": len(test),
            "demos": len(train),
            "demo_users": len({c["uid"] for c in train}),
            "unique_test_users": len({c["uid"] for c in test}),
            "user_overlap": 0,
            "order_overlap": 0,
            "epochs": EPOCHS,
            "lr": LR,
            "seeds": [271000, 271041, 271097],
            "scored_before_and_after": ARMS,
            "without_sft": EXTRA,
            "step": 200,
            "main_comparison": [
                "det",
                "post_det",
                "post_base",
                "post_tuned",
                "post_initial",
            ],
            "inference": "greedy-deterministic-gemv",
            "temperature": 0,
            "max_turns": world.TURNS,
            "max_reply": world.MAX_REPLY,
            "sha256": {f.name: digest(f) for f in inputs + src},
        },
    )
    print(PLAN, len(test), len(train), max(len(d["ids"]) for d in demos))


if __name__ == "__main__":
    freeze()
