"""Offline replay of the six-card slime and AReaL comparisons."""

import argparse
import hashlib
import json
import math
import re
import statistics

from experiments.p27_metrics import different
from experiments.p42_external_eval import compare, jobs, paths
from experiments.p421_plan import REPORT, SEEDS, read, seal, sha
from experiments.p421_replay import load_csv, verify, verify_totals
from experiments.p421_stats import save
from experiments.p422_flow import metrics


def areal_rows(log, count):
    """Parse the fixed synchronous barriers recorded on rank zero."""
    rows = []
    for line in log.splitlines():
        if not line.startswith("P423_STEP "):
            continue
        _, k, generate, train, step = line.split()
        assert int(k) == len(rows) + 1
        generate, train, step = map(float, (generate, train, step))
        assert 0 < generate and 0 < train and generate + train < step < 3600
        rows.append(dict(rollout_and_split=generate, train=train, step=step))
    assert len(rows) == count
    return rows


def areal_stages(extract=False):
    root, logs = paths("areal")
    report = root / "report"
    records = report / "timers.json"
    if extract:
        out = {}
        for name in jobs("areal"):
            path = logs / (name + ".log")
            assert sha(path) == read(report / (name + "_audit.json"))["hashes"]["log"]
            text = path.read_text(errors="replace")
            assert text.count(f"P423_TRAINER_EXIT_VERIFIED {name} 24") == 1
            assert "Computing reward timeout" not in text
            out[name] = areal_rows(text, 24)
        seal(records, out)
    out = read(records)
    assert set(out) == set(jobs("areal"))
    rows = []
    for name, block in out.items():
        assert len(block) == 24
        record = read(report / f"{name}_audit.json")
        assert sum(r["step"] for r in block) < record["wall"]
        for r in block:
            assert 0 < r["rollout_and_split"] and 0 < r["train"]
            assert r["rollout_and_split"] + r["train"] < r["step"] < 3600
            rows.append(
                dict(**r, publish=r["step"] - r["rollout_and_split"] - r["train"])
            )
    return {k: statistics.mean(s[k] for s in rows) for k in rows[0]}


def slime_stages(extract=False):
    """Primary-rank timers are nested and must not be added to rollout time."""
    root, logs = paths("slime")
    report = root / "report"
    records = report / "timers.json"
    keys = ("rollout", "train_wait", "train", "log_probs", "actor_train", "step")
    if extract:
        out = {}
        for name in jobs("slime"):
            file = logs / (name + ".log")
            assert sha(file) == read(report / (name + "_audit.json"))["hashes"]["log"]
            rows = [{} for _ in range(24)]
            for line in file.read_text(errors="replace").splitlines():
                match = re.search(r" - perf (\d+): \{", line)
                if not match:
                    continue
                row = rows[int(match[1])]
                for key in keys:
                    v = re.search(r"'perf/" + key + r"_time': ([\d.eE+-]+)", line)
                    if v:
                        assert key not in row
                        row[key] = float(v[1])
            out[name] = rows
        seal(records, out)
    out = read(records)
    assert set(out) == set(jobs("slime"))
    times = []
    for rows in out.values():
        assert len(rows) == 24
        for s in rows:
            assert set(s) == set(keys)
            assert all(math.isfinite(v) and v > 0 for v in s.values())
            assert math.isclose(s["step"], s["train_wait"] + s["train"])
            assert s["train"] >= s["log_probs"] + s["actor_train"]
            times.append(s)
    return {k: statistics.mean(s[k] for s in times) for k in keys}


def check_block(row, job, seed):
    assert row["name"] == job and row["seed"] == seed
    assert len(row["steps"]) == 24 and 0 < row["changed"] <= 112
    assert 0 < row["wall"] <= row["outer"] + 1.2
    assert 0 < row["peak_gib"] < 50 and 0 < row["job_busy"] <= 100
    assert {"log", "checkpoint_24"} <= row["hashes"].keys()
    assert all(re.fullmatch("[0-9a-f]{64}", h) for h in row["hashes"].values())
    if job.startswith("areal_"):
        assert row["hashes"]["torchrun"] == hashlib.sha256(b"0\n").hexdigest()
        for rank in range(3):
            ack = json.dumps(dict(rank=rank, version=24, updates=24)).encode()
            assert row["hashes"][f"rank{rank}"] == hashlib.sha256(ack).hexdigest()
    assert sum(s["export_interval_s"] for s in row["steps"]) < row["wall"]
    for j, s in enumerate(row["steps"], 1):
        assert s["step"] == j and s["export_interval_s"] > 0
        assert 0 <= s["capped"] <= 96
        assert 96 + 1279 * s["capped"] <= s["tokens"] <= 96 * 1279 + s["capped"]
        for sequence, count, groups, alphabet in (
            ("rewards", "points", "mixed", "012345678"),
            ("calls", "correct", "mixed_call", "01"),
            ("strict", "joint", "mixed_joint", "01"),
        ):
            v = s[sequence]
            assert len(v) == 96 and set(v) <= set(alphabet)
            assert sum(map(int, v)) == s[count] and different(v) == s[groups]
        assert all(a <= b for a, b in zip(s["strict"], s["calls"], strict=True))
        assert (
            s["points"] == 4 * s["correct"] + 2 * s["facts"] + s["format"] + s["joint"]
        )


def check_csv(rows, calculated):
    for actual, expected in zip(rows, calculated, strict=True):
        assert actual.keys() == expected.keys()
        for k, v in expected.items():
            if isinstance(v, float):
                assert math.isclose(float(actual[k]), v, rel_tol=0, abs_tol=1e-12), k
            else:
                assert actual[k] == str(v), k


def performance(arm, partial=False):
    dest = paths(arm)[0] / "report"
    proto = read(dest / "protocol.json")
    previous = REPORT if arm == "slime" else paths("slime")[0] / "report"
    assert proto["previous"] == sha(previous / "complete.json")
    assert proto["seeds"] == list(SEEDS) and proto["steps"] == 24
    rows = load_csv(dest, "performance")
    assert 2 <= len(rows) <= 4 and (partial or len(rows) == 4)
    blocks = []
    calculated = []
    for name, seed in list(zip(jobs(arm), SEEDS, strict=True))[: len(rows) - 1]:
        plan = read(dest / f"{name}_plan.json")
        assert plan == dict(seed=seed, n=24, protocol=proto)
        data = read(dest / f"{name}_audit.json")
        check_block(data, name, seed)
        blocks.append(data)
        calculated.append(metrics(name, [data]))
    totals = metrics(arm, blocks)
    check_csv(rows, [*calculated, totals])
    if not partial:
        verify_totals(totals, read(dest / "trained.json"))
    return totals


def replay(arm):
    verify_totals(verify(), read(REPORT / "complete.json"))
    totals = performance(arm)
    dest = paths(arm)[0] / "report"
    intervals, same, n = compare(arm, dest)
    check_csv(load_csv(dest, "intervals"), intervals)
    yu = next(r for r in load_csv(REPORT, "performance") if r["job"] == "fast_all")
    outcome = dict(
        framework=arm,
        job_tps=totals["job_tps"],
        gpu_hours=totals["job_gpu_h"],
        yu_job_ratio=float(yu["job_tps"]) / totals["job_tps"],
        yu_fixed_saving=1 - float(yu["job_gpu_h"]) / totals["job_gpu_h"],
        repeat_identical=same,
        repeat_count=n,
        intervals=intervals,
    )
    verify_totals(outcome, read(dest / "complete.json"))
    return outcome


def combined():
    """Keep the tuned baseline and both integration configurations distinct."""
    reports = {arm: paths(arm)[0] / "report" for arm in ("slime", "areal")}
    reports.update(verl=REPORT, fast=REPORT)
    table = []
    for arm, dest in reports.items():
        name = arm + "_all" if dest == REPORT else arm
        perf = next(r for r in load_csv(dest, "performance") if r["job"] == name)
        rows = [
            r
            for r in load_csv(dest, "eval")
            if r["mode"] == "quality" and r["job"].startswith(arm + "_")
        ]
        keys = {(r["job"], r["case"]) for r in rows}
        assert len(rows) == len(keys) == 2310 and int(perf["steps"]) == 72
        table.append(
            dict(
                configuration=dict(
                    slime="slime_qv_micro1",
                    areal="areal_sync_3plus3",
                    verl="verl_tuned",
                    fast="yu_p34",
                )[arm],
                tokens=int(perf["tokens"]),
                job_s=float(perf["job_s"]),
                gpu_hours=float(perf["job_gpu_h"]),
                tps=float(perf["job_tps"]),
                peak_gib=float(perf["peak_gib"]),
                job_busy=float(perf["job_busy"]),
                cases=len(rows),
                call=sum(int(r["call"]) for r in rows),
                joint=sum(int(r["joint"]) for r in rows),
            )
        )
    for r in table:
        r["yu_tps_ratio"] = table[-1]["tps"] / r["tps"]
        r["yu_fixed_saving"] = 1 - table[-1]["gpu_hours"] / r["gpu_hours"]
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=("slime", "areal"))
    group = p.add_mutually_exclusive_group()
    group.add_argument("--verify", action="store_true")
    group.add_argument("--extract-timers", action="store_true")
    group.add_argument("--write-comparison", action="store_true")
    group.add_argument(
        "--partial", action="store_true", help="Check finished seeds only"
    )
    args = p.parse_args()
    timers = slime_stages if args.arm == "slime" else areal_stages
    if args.extract_timers:
        print(json.dumps(timers(extract=True)))
    elif args.partial:
        r = performance(args.arm, partial=True)
        print(
            json.dumps(
                dict(stage="training only", steps=r["steps"], tokens=r["tokens"])
            )
        )
    else:
        print(json.dumps(timers()))
        print(json.dumps(replay(args.arm)))
        if args.arm == "areal":
            dest = paths("areal")[0] / "report"
            rows = combined()
            if args.write_comparison:
                replay("slime")
                save("comparison", rows, dest)
            check_csv(load_csv(dest, "comparison"), rows)
