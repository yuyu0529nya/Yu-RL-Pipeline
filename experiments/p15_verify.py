"""Offline verification of P1.5 compact exports. Standard library, no model needed."""

import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

OUT = Path("results/p15/report")
SEEDS = (271000, 271041, 271097)


def read(name):
    with (OUT / (name + ".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def close(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1e-8, abs_tol=1e-10), (a, b)


def groups(rows, field="arm"):
    result = defaultdict(list)
    for r in rows:
        result[r[field]].append(r)
    return result


def steps(rows, n):
    assert [int(r["step"]) for r in rows] == list(range(1, n + 1))


def training():
    for prefix, n in [("", 3), ("det_", 4), ("bat_", 4)]:
        logs = groups(read(prefix + "steps"))
        selections = groups(read(prefix + "selections"))
        stats = read(prefix + "training")
        assert len(logs) == len(stats) == n
        assert set(logs) == set(selections) == {r["arm"] for r in stats}
        for run in stats:
            name = run["arm"]
            data = logs[name]
            steps(data, 200)
            picks = selections[name]
            assert len(picks) == 4800
            weighted = Counter()
            for j, step in enumerate(data):
                block = picks[24 * j : 24 * (j + 1)]
                assert {r["step"] for r in block} == {step["step"]}
                assert len({r["idx"] for r in block}) == 24
                for r in block:
                    assert 0 < float(r["weight"]) <= 2 and 0 <= int(r["hits"]) <= 4
                    weighted[int(r["idx"])] += float(r["weight"])
                assert sum(0 < int(r["hits"]) < 4 for r in block) == int(step["mixed"])
                assert sum(int(r["hits"]) for r in block) == int(step["hits"])
            assert set(weighted) == set(range(192))
            total = sum(weighted.values())
            close(
                sum(abs(w / total - 1 / 192) for w in weighted.values()) / 2,
                run["weighted_tv"],
            )
            close(
                total**2 / (4800 * sum(float(r["weight"]) ** 2 for r in picks)),
                run["ess"],
            )
            seconds = sum(float(r["seconds"]) for r in data)
            close(seconds, run["seconds"])
            for key in ("mixed", "tokens"):
                value = sum(int(r[key]) for r in data)
                close(value, run[key])
                close(value / seconds, run[key + "_s"])
            assert (
                float(run["peak_GiB"]) <= 28
                and float(run["ess"]) >= 0.8
                and float(run["weighted_tv"]) <= 0.15
            )
        print(prefix or "mix", n * 200, "training steps checked")
    locked = read("locked")[0]
    control = read("locked_steps")
    steps(control, 200)
    close(
        sum(int(r["tokens"]) for r in control)
        / sum(float(r["seconds"]) for r in control),
        locked["control_tokens_s"],
    )
    close(
        float(locked["mix_tokens_s"]) / float(locked["control_tokens_s"]),
        locked["speed"],
    )
    assert min(float(r["speed"]) for r in [locked, *read("paired")]) >= 0.95


def probes():
    for name in ("order", "atomicfree", "gemv"):
        logs = groups(read(name + "_steps"), "label")
        hashes = groups(read(name + "_hashes"), "step")
        assert len(hashes) == 32
        for records in hashes.values():
            assert len({r["branch"] for r in records}) == 8
            assert len({r["initial"] for r in records}) == 1
        for summary in read(name):
            label = summary["label"]
            rows = logs[label]
            steps(rows, 32)
            for key in (
                "grad_exact",
                "weight_exact",
                "state_exact",
                "delta_exact",
                "diff_seq",
                "diff_reward",
            ):
                if summary[key]:
                    assert int(summary[key]) == sum(int(r[key]) for r in rows)
            if label == "fixed_ordered" or (name != "order" and label == "live_seeded"):
                assert all(
                    int(summary[k + "_exact"]) == 32
                    for k in ("weight", "state", "grad", "delta")
                )
                if label == "live_seeded":
                    assert int(summary["diff_seq"]) == int(summary["diff_reward"]) == 0
    for fname, prefix, ref in (("cold", "det", "syn"), ("bat_cold", "bat", "bsy")):
        rows = read(fname)
        steps(rows, 200)
        for r in rows:
            assert r["pool_sha"] == r["sync_sha"] and len(r["pool_sha"]) == 64
            assert all(int(v) == 0 for k, v in r.items() if k.startswith("diff_"))
        stats = {r["arm"]: r for r in read(prefix + "_training")}
        for method, timing in ((prefix, "pool_s"), (ref, "sync_s")):
            close(stats[method + "0"]["seconds"], sum(float(r[timing]) for r in rows))
    print("32 paired snapshots per kernel and two independent 200-step pairs checked")


def quality():
    plan = json.loads((OUT / "protocol.json").read_text())
    for file, sha in plan["sha256"].items():
        if file.endswith(".py") and file != "tools.py":
            assert (
                hashlib.sha256((Path("experiments") / file).read_bytes()).hexdigest()
                == sha
            ), file
    assert plan["user_overlap"] == plan["order_overlap"] == 0
    assert plan["oracle_success"] == plan["unique_test_users"] == plan["n"] == 120
    runs = read("sft_runs")
    audit = groups(read("sft_steps"), "name")
    assert len(runs) == len(audit) == 21
    fingerprints = {}
    for r in runs:
        name = r["arm"] + "_" + r["seed"]
        rows = audit[name]
        steps(rows, 40)
        close(rows[0]["loss"], r["first_loss"])
        close(rows[-1]["loss"], r["last_loss"])
        close(float(r["seconds"]) / 600, r["gpu_h"])
        assert r["start"] != r["final"]
        fingerprints["post_" + name] = r["final"]
        key = "initial" if r["arm"] == "initial" else name
        assert fingerprints.setdefault(key, r["start"]) == r["start"]
    traces = groups(read("trace_hashes"), "name")
    data = groups(read("episodes"), "name")
    assert set(data) == set(traces) and len(data) == 46
    observations = {}
    for name, rows in data.items():
        assert {int(r["rank"]) for r in traces[name]} == set(range(6))
        assert len({r["adapter"] for r in traces[name]}) == 1
        if name in fingerprints:
            assert traces[name][0]["adapter"] == fingerprints[name]
        assert len(rows) == len({r["id"] for r in rows}) == 120
        assert Counter(r["kind"] for r in rows) == {k: 24 for k in plan["kinds"]}
        observations[name] = {r["id"]: int(r["success"]) for r in rows}

    def keys(a):
        return ["initial"] if a == "initial" else [f"{a}_{s}" for s in SEEDS]

    perrun = {r["name"]: r for r in read("eval_runs")}
    assert set(perrun) == set(data)
    times = {"initial": 0.0}
    for folder, prefix, label in (
        (Path("results/r2/p4"), "", ""),
        (Path("results/p1/report"), "", "ipc"),
        (OUT, "", "mix"),
        (OUT, "det_", "det"),
        (OUT, "bat_", "bat"),
    ):
        with (folder / (prefix + "training.csv")).open() as f:
            for run in csv.DictReader(f):
                name = run["arm"]
                if not name.startswith(label):
                    continue
                if label:
                    name = f"{label}_{271000 + int(name[3:])}"
                times[name] = float(run["seconds"]) / 600
    continuation = {
        "post_" + r["arm"] + "_" + r["seed"]: float(r["gpu_h"]) for r in runs
    }
    for name, r in perrun.items():
        origin = name.removeprefix("post_")
        base = times["initial" if origin.startswith("initial") else origin]
        close(base, r["grpo_h"])
        close(continuation.get(name, 0), r["sft_h"])
        close(base + continuation.get(name, 0), r["train_h"])
        close(sum(observations[name].values()), r["hits"])
        close(
            (
                max(float(t["end"]) for t in traces[name])
                - min(float(t["start"]) for t in traces[name])
            )
            / 600,
            r["eval_h"],
        )
    via = {r["id"] for r in read("routes") if int(r["via"])}
    comparison = {r["arm"]: r for r in read("comparison")}
    assert len(comparison) == 16
    for r in read("eval_summary"):
        arm = r["arm"]
        rows = [v for name in keys(arm) for v in data[name]]
        hits = sum(int(v["success"]) for v in rows)
        assert int(r["hits"]) == hits and len(rows) == int(r["n"])
        close(r["pct"], 100 * hits / len(rows))
        close(r["train_h"], mean(float(perrun[name]["train_h"]) for name in keys(arm)))
        line = comparison[arm]
        close(line["training_gpu_h"], r["train_h"])
        close(line["multiturn_pct"], r["pct"])
        assert (
            sum(int(v["early"]) for v in rows) == int(r["early"]) == int(line["early"])
        )
        assert sum(int(v["success"]) for v in rows if v["id"] in via) == int(
            line["transit_hits"]
        )
        assert sum(int(v["wrong_hop"]) for v in rows if v["id"] in via) == int(
            line["wrong_hop"]
        )
        assert sum(int(v["lookup"]) for v in rows if v["kind"] != "route") == int(
            line["proposals"]
        )
        for kind in plan["kinds"]:
            assert int(r[kind]) == sum(
                int(v["success"]) for v in rows if v["kind"] == kind
            )

    def paired(arm):
        names = keys(arm)
        return [observations[n] for n in (names * 3 if arm == "initial" else names)]

    for r in read("effects"):
        diffs = [
            b[i] - a[i]
            for a, b in zip(paired(r["reference"]), paired(r["candidate"]))
            for i in a
        ]
        assert len(diffs) == 360
        assert diffs.count(1) == int(r["won"]) and diffs.count(-1) == int(r["lost"])
        close(100 * mean(diffs), r["delta_pp"])
    sizes = [r[2] for r in json.loads(Path("results/p0/tasks.json").read_text())[192:]]
    for mode, result in (("greedy", "prefix"), ("nll", "nll")):
        table = {r["arm"]: r for r in read(result)}
        with gzip.open(OUT / (mode + ".json.gz"), "rt") as f:
            raw = {a: v[192:] for a, k, v in json.load(f)}
        assert set(raw) == set(data) == set(table)
        for a, v in raw.items():
            assert len(v) == len(sizes) == 424
            if mode == "greedy":
                close(sum(i[0] for i in v), table[a]["hits"])
            else:
                close(
                    sum(n * x for n, x in zip(sizes, v)) / sum(sizes), table[a]["nll"]
                )
    print(
        "840 SFT steps, 5520 episodes, paired effects and 46 prefix evaluations checked"
    )


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable validation")
    for row in (OUT / "checks.sha256").read_text().splitlines():
        sha, file = row.split()
        assert hashlib.sha256((OUT / file).read_bytes()).hexdigest() == sha, file
    training()
    probes()
    quality()


if __name__ == "__main__":
    main()
