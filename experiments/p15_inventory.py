"""Count eligible users left after all exclusions. No model inference."""

import json
import os
from pathlib import Path

from tokenizers import Tokenizer

from experiments.p15_air import KINDS, eligible, select, world
from experiments.p15_stats import OUT


def main():
    api = world.load_world()
    train, test = select(api)
    users = {c["uid"] for c in train + test + json.loads(world.BANK.read_text())}
    tok = Tokenizer.from_file(os.environ["MODEL"] + "/tokenizer.json")
    corpus = (
        "\n".join(
            p.read_text()
            for p in [
                world.DATA / "tasks.json",
                *Path(os.environ["P0_DATA"]).glob("*.jsonl"),
            ]
        )
        + "\n"
        + "\n".join(
            tok.decode(x["x"]) + str(x["gold"])
            for x in json.loads(Path("long/p0/eval_bank.json").read_text())
        )
    ).lower()
    rs = [
        r
        for r in api.db.reservations.values()
        if r.user_id not in users
        and r.created_at[:10] <= "2024-05-15"
        and all(
            x.date > "2024-05-15"
            and api._get_flight_instance(x.flight_number, x.date).status == "available"
            for x in r.flights
        )
        and r.user_id.lower() not in corpus
        and r.reservation_id.lower() not in corpus
    ]
    inventory = {
        "orders": len(rs),
        "users": len({r.user_id for r in rs}),
        "available_users_by_kind": {
            k: len({r.user_id for r in rs if eligible(api, r, k)}) for k in KINDS
        },
    }
    (OUT / "inventory.json").write_text(json.dumps(inventory, indent=2))
    print(inventory)


if __name__ == "__main__":
    main()
