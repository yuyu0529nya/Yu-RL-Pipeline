"""Trace-level sampler diagnostics. Preserve IDs as hashes, never export raw text."""

import csv
import json
from itertools import islice
from pathlib import Path

from experiments.p27_task import SEEDS, compact, digest, fields, read
from experiments.p28_data import LOG, OUT, ROOT
from experiments.p28_metrics import distributions
from experiments.r2_stats import save


def native(d, seed):
    with (d / f"verl_{seed}" / "scores.jsonl").open() as f:
        first = [json.loads(l) for l in islice(f, 96)]
    assert [r[0] for r in first] == [i // 4 for i in range(96)]
    return [r[2] for r in first]


def common(a, b):
    return next(
        (i for i, (j, k) in enumerate(zip(a, b)) if j != k), min(len(a), len(b))
    )


def probes(t):
    prior = Path("results/p27")
    bank = read(Path("long/p27/bank.json"))
    table = []
    values = []
    for seed, step in [(s, 0) for s in SEEDS] + [(SEEDS[0], 180)]:
        order = read(LOG / f"{seed}.order")[24 * step : 24 * step + 24]
        if not step:
            raw = native(prior, seed)
            with (prior / f"yu_{seed}" / "steps.jsonl").open() as f:
                old = [y for r in json.loads(next(f))["samples"] for y in r[2]]
        for rank in range(6):
            name = f"{rank}-{step}-{seed}"
            for loc in ("history", "call"):
                with (LOG / f"distrib-{name}-{loc}.csv").open() as f:
                    scores = list(csv.DictReader(f))
                assert len(scores) == 32 * 16
                values.extend(scores)
            ref = read(LOG / f"stock-{name}.json")[0]
            for label in ["stock", "request", "fast", "engine"]:
                ys, stats = read(LOG / f"{label}-{name}.json")
                assert len(ys) == len(stats) == 16
                for j, (y, score) in enumerate(zip(ys, stats)):
                    slot = 16 * rank + j
                    case = order[slot // 4]
                    decoded = t.decode(y, skip_special_tokens=True)
                    assert fields(decoded, bank[case]["gold"], t) == score
                    table.append(
                        {
                            "step": step,
                            "seed": seed,
                            "slot": slot,
                            "case": case,
                            "mode": label,
                            "n": len(y),
                            "match_stock": int(y == ref[j]),
                            "prefix": common(y, ref[j]),
                            "match_native": int(raw[slot] == decoded)
                            if not step
                            else "",
                            "match_previous": int(old[slot] == y) if not step else "",
                            "joint": score["joint"],
                            "call": score["call"],
                            "history": score["facts"],
                            "sha": digest(compact(y)),
                        }
                    )
    save(OUT / "positions.csv", values)
    save(OUT / "distribution.csv", distributions(values))
    save(OUT / "draws.csv", table)
    for label in ["stock", "request", "fast", "engine"]:
        rows = [r for r in table if r["mode"] == label and not r["step"]]
        print(
            label,
            len(rows),
            *[
                sum(t[k] for t in rows)
                for k in ("match_stock", "match_native", "match_previous")
            ],
        )


def first_batch(t):
    rows = []
    for s in SEEDS:
        raw = native(ROOT, s)
        with (ROOT / f"yu_{s}" / "steps.jsonl").open() as f:
            b = json.loads(next(f))["samples"]
        for slot, v in enumerate(raw):
            y = b[slot // 4][2][slot % 4]
            text = t.decode(y, skip_special_tokens=True)
            rows.append(
                {
                    "seed": s,
                    "slot": slot,
                    "case": b[slot // 4][0],
                    "chars": len(v),
                    "prefix_chars": common(v, text),
                    "native": digest(v),
                    "yu": digest(text),
                    "equal": int(v == text),
                }
            )
    save(OUT / "initial_draws.csv", rows)
