"""Offline six-GPU performance, paired checks and held-out quality replay."""

import argparse
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

from experiments.p23_plan import sha
from experiments.p27_task import SEEDS, read
from experiments.p32_plan import GPUS
from experiments.p32_report import (
    by,
    gpu_summary,
    hashed,
    pair,
    summary,
    tail_lanes,
    timeline,
)
from experiments.p34_eval import PRIMARY, schedule
from experiments.p34_plan import CONTROL, DIAGNOSTICS, TRAIN, jobs, manifest
from experiments.p211_data import orders, rows
from experiments.p211_report import aggregate, check_block, frozen, render

OUT = Path("results/p34/report")


def performance():
    frozen(True)
    assert read(OUT / "protocol.json") == manifest()
    workers = by(rows("workers", OUT), "job")
    assert set(workers) == {
        name for name, (_, dec, _) in DIAGNOSTICS.items() if dec != "none"
    }
    for traces in workers.values():
        assert len(traces) == 6 and {r["gpu"] for r in traces} == set(GPUS.split(","))
        for r in traces:
            assert int(r["gate16"]) >= 27 and int(r["requests"]) == 24 * 16
            assert int(r["m1"]) == 0 and int(r["m16"]) > 0 and int(r["fallback"]) > 0
    waves = rows("waves", OUT)
    assert len(waves) == 24 and all(0 <= int(r["waves"]) <= 3 for r in waves)
    names = jobs()
    yu = [k for k in names if not k.startswith("verl_")]
    data = {}
    for k in (
        "steps",
        "train_groups",
        "monitors",
        "hashes",
        "snapshots",
        "strata",
        "telemetry",
        "clocks",
        "answers",
        "tasks",
        "variants",
    ):
        tab = data[k] = by(rows(k, OUT), "job")
        assert set(tab) == set(
            names
            if k in {"steps", "train_groups", "monitors", "hashes", "snapshots"}
            else yu
        )
    data["timeline"] = defaultdict(list)
    data["lanes"] = defaultdict(list)
    mix = rows("mix")
    sequence = orders()
    gpus = []
    for name in names:
        seed = SEEDS["abc".index(name[-1])]
        (mon,) = data["monitors"][name]
        assert (
            mon["devices"] == GPUS
            and -1 < int(mon["end"]) - int(mon["start"]) - float(mon["monitor_s"]) < 20
        )
        assert all(hashed(r["sha"]) for r in data["hashes"][name])
        block = data["steps"][name]
        assert all(int(r["seed"]) == seed and int(r["world"]) == 6 for r in block)
        order = sequence[seed]
        check_block(block, mon, data["train_groups"][name], order, mix, 24)
        checks = by(data["snapshots"][name], "step")
        assert set(checks) == {"20", "24"}
        if name not in yu:
            assert all(r["arm"] == "verl" for r in block)
            continue
        (v,) = data["variants"][name]
        assert (v["comm"], v["decode"], v["train"]) == DIAGNOSTICS.get(
            name, ("dense", "none", "mlp")
        )
        assert v["projection"] == ("stable" if name in CONTROL else "native")
        assert v["scheduler"] == "pool" and v["kernel"] == "mlp"
        gpus.extend(gpu_summary(name, data["telemetry"][name], mon))
        tasks = by(data["tasks"][name], "step")
        answers = by(data["answers"][name], "step")
        assert set(tasks) <= set(answers) == {str(k) for k in range(1, 25)}
        for r, t, q in zip(
            block, data["clocks"][name], data["strata"][name], strict=True
        ):
            k = r["step"]
            assert (
                k == t["step"] == q["step"]
                and int(q["requests"]) == 96
                and 0 <= int(q["changed"]) <= int(q["applied"]) <= 96
            )
            if k in checks:
                assert checks[k][0]["adapter"] == t["adapter"]
            data["timeline"][name].append(timeline(r, t, tasks[k], "pool"))
            data["lanes"][name].extend(tail_lanes(r, tasks[k]))
            assert len(answers[k]) == 96 and sum(
                int(a["tokens"]) for a in answers[k]
            ) == int(r["tokens"])
            for n, a in enumerate(answers[k]):
                assert (int(a["slot"]), int(a["answer"])) == divmod(n, 4) and hashed(
                    a["sha"]
                )
                assert (
                    int(a["idx"]) == order[24 * (int(k) - 1) + n // 4]
                    and 0 < int(a["tokens"]) <= 1280
                )

    def result(tag, subset):
        if tag.startswith("verl"):
            return {
                "job": tag,
                **aggregate(
                    [r for name in subset for r in data["steps"][name]],
                    [data["monitors"][name][0] for name in subset],
                    SEEDS["abc".index(tag[-1])] if len(subset) == 1 else "all",
                ),
            }
        info = summary(tag, subset, data)
        peaks = [
            max(int(a["tokens"]) for a in step)
            for j in subset
            for step in by(data["answers"][j], "step").values()
        ]
        assert len(peaks) == info["steps"]
        return {
            **info,
            "mean_max_response": mean(peaks),
            "gen_ms_per_max_token": info["gen"] * 1000 / mean(peaks),
        }

    metrics = {n: result(n, [n]) for n in names}
    for k in ("base", "fast", "verl"):
        metrics[k] = result(k, [f"{k}_{i}" for i in "abc"])
    layout = list(metrics["fast"])
    summaries = [{k: r.get(k, "") for k in layout} for r in metrics.values()]
    checks = [pair(data, "ref_a", v) for v in CONTROL if v != "ref_a"]
    for r in checks:
        assert r["answers"] == r["same_answer"] == r["same_rewards"] == 2304, r
        assert (
            r["steps"]
            == r["same_grad_norm"]
            == r["same_weights"]
            == r["same_file"]
            == 24
        ), r
    checks.extend(pair(data, f"base_{i}", f"fast_{i}") for i in "abc")
    comparisons = []
    for x, y in [
        ("base", "fast"),
        ("verl", "fast"),
        ("verl", "base"),
        *[(f"{k}_{i}", f"fast_{i}") for k in ("base", "verl") for i in "abc"],
        *[("ref_a", v) for v in CONTROL[1:]],
    ]:
        a, b = metrics[x], metrics[y]
        comparisons.append(
            dict(
                before=x,
                after=y,
                **{
                    k + "_ratio": b[k] / a[k]
                    for k in [
                        "gen_tok_s",
                        "tok_s",
                        "effective_s",
                        "answers_s",
                        "mean",
                        "gen",
                        "p95",
                        "gpu_h",
                        "job_tok_s",
                        "job_gpu_h",
                    ]
                },
                busy_pp=b["job_busy"] - a["job_busy"],
                peak_delta=b["peak_gib"] - a["peak_gib"],
            )
        )
    return {
        "performance": summaries,
        "comparisons": comparisons,
        "pairs": checks,
        "devices": gpus,
        "lanes": [r for name in yu for r in data["lanes"][name]],
        "timeline": [r for name in yu for r in data["timeline"][name]],
    }


def uncertainty(old, new, metric, draws=20000):
    # Same crossed cluster bootstrap as P2-6. Resample tasks as whole blocks
    # and training seeds in pairs, keeping repeated prefixes together.
    paired = defaultdict(lambda: [0, 0, 0])
    sizes = defaultdict(int)
    for seed, (a, b) in enumerate(zip(old, new, strict=True)):
        for x, y in zip(a, b, strict=True):
            assert x["task"] == y["task"] and x["case"] == y["case"]
            paired[x["task"]][seed] += int(y[metric]) - int(x[metric])
            if seed == 0:
                sizes[x["task"]] += 1
    assert len(old) == 3 and len(sizes) == 19 and sum(sizes.values()) == 770
    rng = random.Random(271000)
    vals = []
    keys = sorted(paired)
    for _ in range(draws):
        seeds = rng.choices(range(3), k=3)
        tasks = rng.choices(keys, k=len(keys))
        vals.append(
            100
            * sum(paired[t][k] for k in seeds for t in tasks)
            / (3 * sum(sizes[t] for t in tasks))
        )
    vals.sort()
    return vals[math.ceil(draws * 0.025) - 1], vals[math.ceil(draws * 0.975) - 1]


def quality():
    rows_by_mode = by(rows("eval", OUT), "mode")
    assert set(rows_by_mode) == {"quality", "reverse"}
    snap = {(r["job"], r["step"]): r["adapter"] for r in rows("snapshots", OUT)}
    outputs = {}
    for mode, items in rows_by_mode.items():
        d = by(items, "job")
        assert list(d) == [n for n, _ in schedule(mode)]
        for name, part in d.items():
            assert len(part) == 770 and {int(t["case"]) for t in part} == set(
                range(192, 962)
            )
            assert len({t["task"] for t in part}) == 19
            assert all(
                t["step"] == "24"
                and snap[name, "24"] == t["adapter"]
                and hashed(t["sha"])
                and 0 < int(t["tokens"]) <= 1280
                for t in part
            )
            for t in part:
                assert int(t["joint"]) == int(t["call"]) * int(t["facts"]) * int(
                    t["format"]
                )
            outputs[mode, name] = sorted(part, key=lambda r: int(r["case"]))

    def merged(name):
        return [name] if name in PRIMARY else [f"{name}_{s}" for s in "abc"]

    stats = []
    for n in [*PRIMARY, "verl", "base", "fast"]:
        seq = [
            [r for j in merged(n) for r in outputs[m, j]]
            for m in ("quality", "reverse")
        ]
        matches = sum(a["sha"] == b["sha"] for a, b in zip(*seq, strict=True))
        stats.append(
            dict(
                job=n,
                count=len(seq[0]),
                repeated=matches,
                length=mean(int(r["tokens"]) for r in seq[0]),
                **{
                    k: sum(int(r[k]) for r in seq[0])
                    for k in ("joint", "call", "facts", "format")
                },
            )
        )
    paired = []
    for n in ("verl", "base"):
        for metric in ("joint", "call"):
            for suffix in ["_a", "_b", "_c", ""]:
                v1, v2 = n + suffix, "fast" + suffix

                def valued(x, key=metric):
                    return [
                        int(r[key]) for j in merged(x) for r in outputs["quality", j]
                    ]

                a, b = valued(v1), valued(v2)
                lo, hi = (
                    ("", "")
                    if suffix
                    else uncertainty(
                        [outputs["quality", j] for j in merged(v1)],
                        [outputs["quality", j] for j in merged(v2)],
                        metric,
                    )
                )
                paired.append(
                    {
                        "before": v1,
                        "after": v2,
                        "metric": metric,
                        "total": len(a),
                        "old": sum(a),
                        "new": sum(b),
                        "rescued": sum(x < y for x, y in zip(a, b, strict=True)),
                        "lost": sum(x > y for x, y in zip(a, b, strict=True)),
                        "lo_pp": lo,
                        "hi_pp": hi,
                        "delta_pp": 100 * (sum(b) - sum(a)) / len(a),
                    }
                )
    return {"quality": stats, "held_pairs": paired}


def report(verify):
    from experiments.p33_report import diagnostics

    def emit(name, text):
        p = OUT / name
        if verify:
            assert p.read_bytes() == text.encode(), name
        else:
            p.write_text(text)

    profile = diagnostics(OUT)
    selected = [
        row
        for row in profile["gradient_summary"]
        if row["source"] == "replay" and row["mode"] == TRAIN
    ]
    assert (
        len(selected) == 1
        and selected[0]["groups"] == 477
        and selected[0]["changed"] == 0
    )
    for group in (performance(), quality(), profile):
        for k, table in group.items():
            emit(k + ".csv", render(table))
    emit(
        "checks.sha256",
        "".join(
            f"{sha(p)}  {p.name}\n"
            for p in sorted(OUT.iterdir())
            if p.suffix in (".csv", ".json")
        ),
    )
    print("P3-3 and P3-4 replayed", OUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    report(parser.parse_args().verify)
