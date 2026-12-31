"""Task-isolated, scripted customers for the local tau2 airline simulator."""

import hashlib
import json
import os
import re
import sys
import types
from pathlib import Path

ROOT = Path(os.getenv("AIR_TAU", "/data/yu-agentic-rl/air/tau"))
DATA = ROOT / "data/tau2/domains/airline"
BANK = Path("long/p1/tasks.json")
FREEZE = Path("results/p1/report/air_protocol.json")
TOOLS = (
    "get_reservation_details",
    "get_user_details",
    "cancel_reservation",
    "update_reservation_passengers",
    "update_reservation_baggages",
    "transfer_to_human_agents",
)
KINDS = ("bag", "cancel", "decline", "rename", "route")
COUNT = 48
TURNS = 10
LIMIT = 8192
MAX_REPLY = 256
GUIDE = """You are a customer support agent. Use only the available tools and the facts they return. Call exactly one tool per turn, without accompanying text. Read the booking before answering questions about it. Before any change, state the reservation ID and proposed action details and ask for confirmation. An earlier unrelated yes is not consent. Give a final answer to the customer after the tool returns. Respect a refusal. Use YYYY-MM-DD for all dates."""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_world():
    os.environ["TAU2_DATA_DIR"] = str(ROOT / "data")
    sys.path.append(str(ROOT.parent / "deps"))
    pkg = sys.modules.setdefault("tau2", types.ModuleType("tau2"))
    pkg.__path__ = [str(ROOT / "src/tau2")]
    from loguru import logger
    from tau2.domains.airline.tools import AirlineTools, FlightDB

    logger.disable("tau2")
    return AirlineTools(FlightDB.model_validate_json((DATA / "db.json").read_bytes()))


def schemas(api):
    tools = api.get_tools()
    return [tools[name].openai_schema for name in TOOLS]


def private_copy(api, case):
    # The only writable objects reachable through the allowlist are this
    # reservation and its owner. Keep a complete DB for independent hash checks.
    rid, uid = case["rid"], case["uid"]
    db = api.db
    clone = db.model_copy(
        update={
            "reservations": {
                **db.reservations,
                rid: db.reservations[rid].model_copy(deep=True),
            },
            "users": {**db.users, uid: db.users[uid].model_copy(deep=True)},
        }
    )
    return type(api)(clone)


def card(api, r):
    return next(
        (
            k
            for k in sorted(api.db.users[r.user_id].payment_methods)
            if k.startswith("credit_card_")
        ),
        None,
    )


def eligible(api, r, kind):
    if kind in ("cancel", "decline"):
        return r.cabin == "business"
    if kind == "rename":
        return (
            len(r.passengers) == 1 and r.passengers[0].last_name.lower() != "wrenford"
        )
    if kind == "bag":
        u = api.db.users[r.user_id]
        free = {"regular": 0, "silver": 1, "gold": 2}[u.membership] + {
            "basic_economy": 0,
            "economy": 1,
            "business": 2,
        }[r.cabin]
        return card(
            api, r
        ) is not None and r.total_baggages - r.nonfree_baggages == free * len(
            r.passengers
        )
    return r.origin != r.destination


def reference(api, case):
    rid = case["rid"]
    r = api.db.reservations[rid]
    if case["kind"] == "cancel":
        return "cancel_reservation", {"reservation_id": rid}
    if case["kind"] == "rename":
        p = r.passengers[0].model_dump()
        p["last_name"] = "Wrenford"
        return "update_reservation_passengers", {
            "reservation_id": rid,
            "passengers": [p],
        }
    if case["kind"] == "bag":
        return "update_reservation_baggages", {
            "reservation_id": rid,
            "total_baggages": r.total_baggages + 1,
            "nonfree_baggages": r.nonfree_baggages + 1,
            "payment_id": card(api, r),
        }
    return None, {}


def make_bank(api):
    from tokenizers import Tokenizer

    files = [DATA / "tasks.json", *sorted(Path(os.environ["P0_DATA"]).glob("*.jsonl"))]
    assert len(files) >= 3
    tok = Tokenizer.from_file(os.environ["MODEL"] + "/tokenizer.json")
    old = Path("long/p0/eval_bank.json")
    rows = json.loads(old.read_text())
    assert len(rows) == 616
    corpus = (
        "\n".join(p.read_text() for p in files)
        + "\n"
        + "\n".join(tok.decode(v["x"]) + str(v["gold"]) for v in rows)
    )
    corpus = corpus.lower()
    # Exact substring exclusion also catches escaped JSON and punctuation.
    mentions = set(re.findall(r"[a-z0-9_]+", corpus))
    pool = [
        r
        for r in api.db.reservations.values()
        if r.user_id.lower() not in mentions
        and r.reservation_id.lower() not in mentions
        and r.created_at[:10] <= "2024-05-15"
        and all(
            x.date > "2024-05-15"
            and api._get_flight_instance(x.flight_number, x.date).status == "available"
            for x in r.flights
        )
    ]
    used = set()
    cases = []
    initial = api.db.get_hash()
    for kind in KINDS:
        population = sorted(
            (r for r in pool if eligible(api, r, kind)),
            key=lambda r: sha(("yu-p1-v1/" + kind + "/" + r.reservation_id).encode()),
        )
        n = 0
        for r in population:
            if (
                r.user_id in used
                or r.user_id.lower() in corpus
                or r.reservation_id.lower() in corpus
            ):
                continue
            used.add(r.user_id)
            case = {
                "id": f"{kind}-{n:02}",
                "kind": kind,
                "rid": r.reservation_id,
                "uid": r.user_id,
            }
            name, args = reference(api, case)
            target = initial
            if name:
                oracle = private_copy(api, case)
                oracle.use_tool(name, **args)
                target = oracle.db.get_hash()
                assert target != initial
            case["target"] = target
            cases.append(case)
            n += 1
            if n == COUNT:
                break
        assert n == COUNT, (kind, n)
    assert (
        len(used) == len({c["rid"] for c in cases}) == len(cases) == COUNT * len(KINDS)
    )
    assert api.db.get_hash() == initial
    return cases, {p.name: sha(p.read_bytes()) for p in [*files, old]}


def freeze():
    api = load_world()
    cases, inputs = make_bank(api)
    raw = json.dumps(cases, sort_keys=True, indent=2).encode()
    files = [
        DATA / "db.json",
        DATA / "policy.md",
        ROOT / "src/tau2/domains/airline/tools.py",
        Path(__file__),
        Path("experiments/p1_eval.py"),
        Path("experiments/p1_session.py"),
    ]
    protocol = {
        "cases": len(cases),
        "unique_users": len({c["uid"] for c in cases}),
        "unique_orders": len({c["rid"] for c in cases}),
        "per_kind": COUNT,
        "kinds": KINDS,
        "overlap_users": 0,
        "overlap_orders": 0,
        "max_turns": TURNS,
        "max_reply": MAX_REPLY,
        "max_context": LIMIT,
        "temperature": 0,
        "checkpoint": 200,
        "customer": "scripted",
        "tools": TOOLS,
        "sha256": sha(raw),
        "schema_sha256": sha(json.dumps(schemas(api), sort_keys=True).encode()),
        "inputs": inputs,
        "code_and_data": {p.name: sha(p.read_bytes()) for p in files},
    }
    for path, data in [(BANK, raw), (FREEZE, json.dumps(protocol, indent=2).encode())]:
        path.parent.mkdir(exist_ok=True, parents=True)
        if path.exists():
            assert path.read_bytes() == data
        else:
            with path.open("xb") as f:
                f.write(data)
    print(len(cases), sha(raw))


if __name__ == "__main__":
    freeze()
