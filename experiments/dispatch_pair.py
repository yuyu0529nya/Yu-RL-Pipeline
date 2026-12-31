"""One committed update per step, plus two timed counterfactual updates."""

import json
from pathlib import Path

import ray


def crossover(step, args, bank, history, producers, learners, run_step):
    # Rotate which arm is committed; do not select the fastest one.
    orders = (
        ("sync", "async", "pool"),
        ("async", "pool", "sync"),
        ("pool", "sync", "async"),
        ("sync", "pool", "async"),
        ("pool", "async", "sync"),
        ("async", "sync", "pool"),
    )
    order = orders[(step - 8) % len(orders)]
    out = Path(args.out)
    prev = str(out / f"v{step}")
    assert (Path(prev) / "adapter_model.safetensors").exists()
    checks = ray.get([l.snapshot.remote(step) for l in learners])
    assert len(set(checks)) == 1
    records = {}
    for pos, mode in enumerate(order):
        if pos:
            pending = [p.rewind.remote(step, prev) for p in producers]
            rewound = ray.get([l.rewind.remote(step) for l in learners])
            assert rewound == checks and ray.get(pending) == [step] * len(producers)
        local_history = history.copy()
        args.mode = mode
        r = run_step(step, args, bank, local_history, producers, learners)
        records[mode] = r
        print("TRIAL", step + 1, mode, round(r["seconds"], 3), flush=True)
    assert len({tuple(s[0] for s in r["samples"]) for r in records.values()}) == 1
    history.update(local_history)
    with (out / "trials.jsonl").open("a") as f:
        print(
            json.dumps(
                {
                    "step": step + 1,
                    "order": order,
                    "start_state": checks[0],
                    "records": records,
                },
                separators=(",", ":"),
            ),
            file=f,
        )
    return records[order[-1]]
