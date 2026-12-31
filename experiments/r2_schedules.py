"""Balanced orders of four real policy updates. Only the last is committed."""

import itertools
import json
from pathlib import Path

import ray


def compare(step, args, bank, history, producers, learners, run_step):
    orders = list(itertools.permutations(("sync", "async", "pool", "frontier")))
    # Cover every permutation once in 24 steps. Vary the first arm every step.
    order = orders[(step % 4) * 6 + step // 4]
    out = Path(args.out)
    prev = str(out / f"v{step}") if step else args.adapter
    checks = ray.get([actor.snapshot.remote(step) for actor in learners])
    assert len(set(checks)) == 1
    records = {}
    initial = None
    for i, mode in enumerate(order):
        if i:
            pending = [p.rewind.remote(step, prev) for p in producers]
            assert ray.get([l.rewind.remote(step) for l in learners]) == checks
            assert ray.get(pending) == [step] * 6
        states = ray.get([p.pair_rng.remote(step, True, bool(i)) for p in producers])
        if i:
            assert states == initial
        else:
            initial = states
        local = history.copy()
        args.mode = mode
        r = run_step(step, args, bank, local, producers, learners)
        records[mode] = r
        print("SCHED", step + 1, mode, round(r["seconds"], 3), flush=True)
    assert len({tuple(s[0] for s in r["samples"]) for r in records.values()}) == 1
    with (out / "trials.jsonl").open("a") as f:
        print(
            json.dumps(
                {
                    "step": step + 1,
                    "order": order,
                    "start": checks[0],
                    "rng": initial,
                    "records": records,
                },
                separators=(",", ":"),
            ),
            file=f,
        )
    history.update(local)
    return records[order[-1]]
