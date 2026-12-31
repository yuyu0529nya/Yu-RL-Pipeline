"""Two real updates from a common snapshot. Commit the second, alternating order."""

import json
from pathlib import Path

import ray


def compare_step(step, args, bank, history, producers, learners, run_step):
    out = Path(args.out)
    prev = str(out / f"v{step}") if step else args.adapter
    checks = ray.get([actor.snapshot.remote(step) for actor in learners])
    assert len(set(checks)) == 1
    order = ["logs", "ids"] if step % 2 == 0 else ["ids", "logs"]
    records = {}
    initial = None
    for i, arm in enumerate(order):
        if i:
            pending = [p.rewind.remote(step, prev) for p in producers]
            restored = ray.get([actor.rewind.remote(step) for actor in learners])
            assert restored == checks and ray.get(pending) == [step] * len(producers)
        states = ray.get(
            [p.pair_rng.remote(step, arm == "logs", bool(i)) for p in producers]
        )
        if i:
            assert states == initial
        else:
            initial = states
        local = history.copy()
        rec = run_step(step, args, bank, local, producers, learners)
        records[arm] = rec
        print("PAIR", step + 1, arm, round(rec["seconds"], 3), flush=True)
    assert [x[0] for x in records["logs"]["samples"]] == [
        x[0] for x in records["ids"]["samples"]
    ]
    with (out / "pairs.jsonl").open("a") as f:
        print(
            json.dumps(
                {
                    "step": step + 1,
                    "order": order,
                    "start_state": checks[0],
                    "rng": initial,
                    "records": records,
                },
                separators=(",", ":"),
            ),
            file=f,
        )
    history.update(local)
    return records[order[-1]]
