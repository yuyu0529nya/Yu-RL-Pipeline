"""Matched draws, fixed-prefix distributions and first-step pilot trace diagnostics."""

import csv
import json
from pathlib import Path

from experiments.p27_task import SEEDS, compact, digest, read, tokenizer
from experiments.p28_bias import common, native
from experiments.p28_data import LOG, OUT
from experiments.p28_metrics import distributions
from experiments.r2_stats import save


def trace():
    logs = []

    def load(folder):
        return [
            [json.loads(l) for l in p.read_text().splitlines()]
            for p in sorted((LOG / folder).glob("*.trace"))
        ]

    a, b = load("trace"), load("trace_yu")
    assert len(a) == len(b) == 6

    def lengths(r):
        return [v[1] for v in r[0][4]]

    assert len({tuple(lengths(z)) for z in a}) == 6
    for i, x in enumerate(a):
        y = next(r for r in b if lengths(r) == lengths(x))
        assert len(x) == len(y) == 48
        for v, u in zip(x, y):
            assert v[0] == u[0]
            logs.append(
                {
                    "rank": i,
                    "pass": v[0],
                    "n": v[3][0],
                    "before": int(v[1] == u[1]),
                    "after": int(v[2] == u[2]),
                    "shape": int(v[3] == u[3]),
                    "order": int(v[4] == u[4]),
                    "top3": int(v[5:7] == u[5:7]),
                    "output": int(v[7] == u[7]),
                    "seed": int.from_bytes(bytes(v[1][:8]), "little"),
                    "offset": int.from_bytes(bytes(v[1][8:]), "little"),
                }
            )
    print(
        "trace",
        len(logs),
        {
            k: sum(r[k] for r in logs)
            for k in ("before", "after", "shape", "order", "top3", "output")
        },
    )
    save(OUT / "pilot_trace.csv", logs)


def experiments(t):
    first = []
    for s in SEEDS:
        raw = native(Path("results/p27"), s)
        for mode in ["request", "engine", "align"]:
            seqs = [
                y for i in range(6) for y in read(LOG / f"{mode}-{i}-0-{s}.json")[0]
            ]
            for j, (x, y) in enumerate(zip(raw, seqs, strict=True)):
                text = t.decode(y, skip_special_tokens=True)
                first.append(
                    {
                        "seed": s,
                        "mode": mode,
                        "slot": j,
                        "chars": len(x),
                        "prefix_chars": common(x, text),
                        "native": digest(x),
                        "yu": digest(text),
                        "equal": int(x == text),
                    }
                )
            print("initial", s, mode, sum(r["equal"] for r in first[-96:]))
    save(OUT / "counter.csv", first)
    late = []
    positions = []
    for mode in ["fast", "align", "repeat"]:
        z = []
        for rank in range(6):
            name = f"{rank}-180-271000"
            ys, stats = read(LOG / f"{mode}-{name}.json")
            ref, gold = read(LOG / f"stock-{name}.json")
            for j, (a, b) in enumerate(zip(ref, ys, strict=True)):
                late.append(
                    {
                        "rank": rank,
                        "row": j,
                        "mode": mode,
                        "n": len(b),
                        "ref_n": len(a),
                        "prefix": common(a, b),
                        "same": int(a == b),
                        "ref": digest(compact(a)),
                        "sha": digest(compact(b)),
                        "joint": stats[j]["joint"],
                        "stock_joint": gold[j]["joint"],
                        "call": stats[j]["call"],
                        "stock_call": gold[j]["call"],
                    }
                )
            for loc in ("history", "call"):
                prefix = "distrib" if mode == "fast" else mode
                with (LOG / f"{prefix}-{name}-{loc}.csv").open() as f:
                    z.extend(csv.DictReader(f))
        positions.extend({"mode": mode, **r} for r in z)
        print(mode, "match", sum(t["same"] for t in late[-96:]), distributions(z))
    save(OUT / "late_draws.csv", late)
    save(OUT / "late_positions.csv", positions)
    save(
        OUT / "late_distribution.csv",
        [
            {"mode": k, **r}
            for k in ["fast", "align", "repeat"]
            for r in distributions([v for v in positions if v["mode"] == k])
        ],
    )


if __name__ == "__main__":
    trace()
    experiments(tokenizer())
