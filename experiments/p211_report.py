"""Replay P2-11 and P3-1 from portable anonymized tables, without GPUs."""

import argparse
import csv
import io
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from experiments.p23_plan import sha
from experiments.p26_stats import group
from experiments.p27_metrics import different, totals
from experiments.p27_task import SEEDS, read
from experiments.p29_metrics import verdict
from experiments.p29_train_signal import band
from experiments.p31_devices import mapping
from experiments.p31_summary import summarize
from experiments.p210_training import count_signal
from experiments.p211_data import orders, rows, verify_inputs
from experiments.p211_diagnostics import summaries
from experiments.p211_plan import ARMS, JOBS, OUT, PREV, protocol
from experiments.p211_quality import tables
from experiments.p211_queue import SCALE, SCALING, SCRIPTS
from experiments.p211_route import rate


def frozen(scale):
    verify_inputs()
    p = read(OUT / "protocol.json")
    assert protocol() == p
    impl = read(OUT / "implementation.json")
    assert impl["protocol"] == sha(OUT / "protocol.json")
    assert set(impl["scripts"]) == set(SCRIPTS)
    for k, h in {**p["scripts"], **impl["scripts"]}.items():
        assert sha(Path("experiments") / k) == h, k
    if scale:
        q = read(SCALE / "report/protocol.json")
        assert q["implementation"] == sha(OUT / "implementation.json")
        assert q["jobs"] == list(map(list, SCALING))
        assert (
            q["seed"] == SEEDS[0] and q["steps"] == 24 and q["global_batch"] == [24, 4]
        )
        assert q["model"] == p["model"] and q["max_tokens"] == p["cap"]


def check_block(block, mon, gg, order, mix, n):
    assert len(block) == n and len(gg) == 24 * n
    for j, r in enumerate(block):
        assert int(r["step"]) == j + 1
        assert math.isclose(float(r["lr"]), rate(j, n), rel_tol=1e-6)
        assert 0 <= float(r["grad"]) < math.inf
        assert 0 < float(r["gen"]) <= float(r["seconds"]) < math.inf
        assert 96 <= int(r["tokens"]) <= 96 * 1280 and 0 <= int(r["capped"]) <= 96
        for name, counts, total in [
            ("rewards", "mixed", "points"),
            ("calls", "mixed_call", "correct"),
            ("strict", "mixed_joint", "joint"),
        ]:
            values = list(map(int, r[name]))
            assert (
                len(values) == 96
                and different(values) == int(r[counts])
                and sum(values) == int(r[total])
            )
        for slot, g in enumerate(gg[j * 24 : (j + 1) * 24]):
            i = order[j * 24 + slot]
            assert (int(g["step"]), int(g["idx"]), int(g["slot"])) == (j + 1, i, slot)
            assert (
                g["actual"] == mix[i]["turns"]
                and g["rewards"] == r["rewards"][4 * slot : 4 * slot + 4]
            )
            c = count_signal(g["actual"], [g[f"p{k}"] for k in range(4)], g["rewards"])
            assert all(int(g[k]) == v for k, v in c.items())
    seconds = (
        datetime.fromisoformat(mon["last"]) - datetime.fromisoformat(mon["first"])
    ).total_seconds()
    assert seconds == float(mon["monitor_s"]) and 0 < float(mon["peak_gib"]) < 48
    assert 0 <= float(mon["job_busy"]) <= 100
    assert seconds >= sum(float(r["seconds"]) for r in block)


def aggregate(block, monitors, seed):
    s = totals(block)
    w = int(block[0]["world"])
    assert all(int(r["world"]) == w and r["arm"] == block[0]["arm"] for r in block)
    t = sum(float(m["monitor_s"]) for m in monitors)
    s["gpu_h"] = s["seconds"] * w / 3600
    return {
        "arm": block[0]["arm"],
        "seed": seed,
        "world": w,
        **s,
        "monitor_s": t,
        "job_gpu_h": t * w / 3600,
        "job_tok_s": s["tokens"] / t,
        "peak_gib": max(float(m["peak_gib"]) for m in monitors),
        "job_busy": sum(float(m["job_busy"]) * float(m["monitor_s"]) for m in monitors)
        / t,
        "gen_tok_s": s["tokens"] / (s["gen"] * len(block)),
    }


def budget(jobs):
    costs = []
    for ref, arm in [("verl", "yu"), ("verl", "iid"), ("iid", "yu")]:
        for seed in [*SEEDS, "all"]:
            pair = {r["arm"]: r for r in jobs if r["seed"] == seed}
            for scope, k in [("steps", "gpu_h"), ("job", "job_gpu_h")]:
                x, y = pair[ref][k], pair[arm][k]
                costs.append(
                    {
                        "reference": ref,
                        "candidate": arm,
                        "seed": seed,
                        "scope": scope,
                        "ref_gpu_h": x,
                        "candidate_gpu_h": y,
                        "saved_h": x - y,
                        "fraction": 1 - y / x,
                        "speedup": x / y,
                    }
                )
    return costs


def signals(groups, n):
    data = defaultdict(Counter)
    for g in groups:
        vals = count_signal(g["actual"], [g[f"p{k}"] for k in range(4)], g["rewards"])
        vals["perfect"] = int(g["rewards"] == "8888")
        win = (int(g["step"]) - 1) // 40
        for s in (g["seed"], "all") if n == 200 else (g["seed"],):
            for b in (band(g["actual"]), "all"):
                for first, last in (
                    [(1, 200), (win * 40 + 1, win * 40 + 40)] if n == 200 else [(1, n)]
                ):
                    data[g["arm"], int(g["world"]), s, b, first, last].update(vals)
    result = []
    for (a, w, s, b, first, last), c in sorted(data.items()):
        assert c["flat"] + c["effective"] == c["groups"]
        result.append(
            {
                "arm": a,
                "world": w,
                "seed": s,
                "turns": b,
                "start": first,
                "end": last,
                **c,
                "count_rate": c["count_hits"] / c["answers"],
                "nonflat_rate": c["effective"] / c["groups"],
                "mixed_count_rate": c["mixed_count"] / c["groups"],
            }
        )
    return result


def train(scale):
    folder = SCALE / "report" if scale else OUT
    n = 24 if scale else 200
    plan = (
        [(a, str(SEEDS[0]), str(w)) for a, w in SCALING]
        if scale
        else [(a, str(s), "8") for a, s in JOBS]
    )

    def by(key):
        return group(rows(key, folder), "arm", "seed", "world")

    steps = rows("steps", folder)
    groups = rows("train_groups", folder)
    keys = ("arm", "seed", "world")
    blocks = group(steps, *keys)
    gg = group(groups, *keys)
    monitors = by("monitors")
    if scale and not any(key[2] == "8" for key in blocks):
        plan = [k for k in plan if k[2] != "8"]
    snapshots = by("snapshots")
    hashes = by("hashes")
    strata = by("strata")
    assert (
        set(plan)
        == set(blocks)
        == set(gg)
        == set(monitors)
        == set(snapshots)
        == set(hashes)
    )
    assert set(strata) == {k for k in plan if k[0] == "yu"}
    mix = rows("mix")
    sequence = orders()
    jobs = []
    for key in plan:
        a, s, _w = key
        (m,) = monitors[key]
        check_block(blocks[key], m, gg[key], sequence[int(s)], mix, n)
        if scale:
            assert m["devices"] == ",".join(map(str, mapping(int(_w))))
            assert -1 < int(m["end"]) - int(m["start"]) - float(m["monitor_s"]) < 20
        jobs.append(aggregate(blocks[key], [m], int(s)))
        assert sorted({*range(20, n + 1, 20), n}) == [
            int(r["step"]) for r in snapshots[key]
        ]
        assert all(re.fullmatch("[0-9a-f]{64}", r["adapter"]) for r in snapshots[key])
        files = {r["file"] for r in hashes[key]}
        assert len(files) == len(hashes[key]) and {"gpu.csv", "console.log"} <= files
        assert all(re.fullmatch("[0-9a-f]{64}", r["sha"]) for r in hashes[key])
        if a == "yu":
            assert [int(r["step"]) for r in strata[key]] == list(range(1, n + 1))
            for r in strata[key]:
                assert (
                    int(r["requests"]) == 96
                    and 0 <= int(r["changed"]) <= int(r["applied"]) <= 96
                )
                assert 0 <= int(r["digits"]) <= int(r["applied"])
                assert (
                    0
                    <= 4 * int(r["full_groups"])
                    <= int(r["applied"])
                    <= 72 + int(r["full_groups"])
                )
    out = {"training": jobs, "signal": signals(groups, n)}
    if scale:
        out.update(summarize(steps, jobs))
    else:
        pooled = [
            aggregate(
                [r for r in steps if r["arm"] == a],
                [m for m in jobs if m["arm"] == a],
                "all",
            )
            for a in ARMS
        ]
        costs = budget([*jobs, *pooled])
        out.update(pooled=pooled, cost=costs[:8], secondary_cost=costs[8:])
    return out


def quality():
    def fingerprint(rows_):
        return {(r["arm"], r["seed"], r["step"]): r["adapter"] for r in rows_}

    new = fingerprint(rows("snapshots"))
    old = fingerprint(rows("snapshots", PREV))
    cases = {r["case"]: r for r in rows("cases")}
    stress = {**cases, **{r["case"]: r for r in rows("stress_cases")}}
    batches = []
    for name in ("eval", "repeat", "stress_eval", "prior"):
        batch = rows(name)
        batches.append(batch)
        lookup = old if name == "prior" else new
        meta = stress if name == "stress_eval" else cases
        for r in batch:
            assert lookup[r["arm"], r["seed"], r["step"]] == r["adapter"]
            case = meta[r["case"]]
            assert case["turns"] == r["turns"] and case["task"] == r["task"]
    return tables(*batches)


def render(data):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    return f.getvalue()


def report(scale, verify):
    assert __debug__
    folder = SCALE / "report" if scale else OUT
    frozen(scale)
    result = train(scale)
    result.update(summaries(folder))
    if not scale:
        result.update(quality())
        decision = verdict(result["intervals"], result["cost"], result["determinism"])
        print(decision)

    def emit(name, txt):
        p = folder / name
        if verify:
            assert p.read_bytes() == txt.encode(), name
        else:
            p.write_text(txt)

    for name, data in result.items():
        emit(name + ".csv", render(data))
    if not scale:
        emit("verdict.json", json.dumps(decision, indent=2) + "\n")
    emit(
        "checks.sha256",
        "".join(
            f"{sha(p)}  {p.name}\n"
            for p in sorted(folder.iterdir())
            if p.suffix in (".csv", ".json")
        ),
    )
    print(folder, len(result), "tables replayed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["p211", "p31"])
    parser.add_argument("--verify", action="store_true")
    opt = parser.parse_args()
    report(opt.phase == "p31", opt.verify)
