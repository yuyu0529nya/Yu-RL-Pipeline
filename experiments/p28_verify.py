"""Recompute the paired endpoints, GPU costs, sampling and split diagnostics offline."""

import csv
from datetime import datetime
from xml.etree import ElementTree

from experiments.p23_plan import sha
from experiments.p25_plan import check_codes
from experiments.p26_stats import group
from experiments.p26_verify import match
from experiments.p27_metrics import different, totals
from experiments.p27_task import CAP, GPUS, SEEDS, STEPS, WIDTH, read
from experiments.p28_data import OUT
from experiments.p28_metrics import (
    cost,
    curves,
    distributions,
    paired,
    training_tables,
    user_counts,
    verdict,
)
from experiments.p28_plan import JOBS, method, policies, rate
from experiments.r2_inputs import make


def rows(name):
    with (OUT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def audit(name, expected):
    actual = rows(name)
    assert len(actual) == len(expected), (name, len(actual), len(expected))
    for a, b in zip(expected, actual):
        match(a, b)


def protocol():
    p = read(OUT / "protocol.json")
    assert all(p[k] == v for k, v in method().items())
    check_codes(p["scripts"])
    for k in ("cases", "changes", "source"):
        assert sha(OUT / f"{k}.csv") == p[k]
    cases = rows("cases")
    assert len(cases) == len({r["history"] for r in cases}) == 962
    blocks = group(cases, "split")
    seen = set()
    for name, n, ntasks in [("train", 192, 23), ("old", 245, 7), ("new", 525, 12)]:
        part = blocks[name,]
        tasks = {r["task"] for r in part}
        assert len(part) == n and len(tasks) == ntasks and not tasks.intersection(seen)
        seen |= tasks
    for j, r in enumerate(cases):
        assert int(r["case"]) == j and 0 < int(r["prompt_tokens"]) <= WIDTH
    assert sum(r["turns"] == "2" for r in cases[:192]) == 128
    assert len({r["case"] for r in rows("changes")}) == 32
    for r in rows("changes"):
        c = cases[int(r["case"])]
        assert r["old_turns"] == "2" and c["turns"] == r["new_turns"] != "2"
        assert (r["task"], r["tool"], r["new_key"]) == (
            c["task"],
            c["target"],
            c["history"],
        )
    assert sum(int(t["eligible"]) for t in rows("source")) == 525
    return cases


def training():
    steps = rows("steps")
    jobs = rows("training")
    assert (
        len(steps) == 6 * STEPS and [(t["arm"], int(t["seed"])) for t in jobs] == JOBS
    )
    runs = group(steps, "arm", "seed")
    stop = None
    for job in jobs:
        b = runs[job["arm"], job["seed"]]
        assert len(b) == STEPS
        for i, r in enumerate(b):
            assert int(r["step"]) == i + 1 and abs(float(r["lr"]) - rate(i)) < 1e-11
            assert (
                0 < float(r["gen"]) <= float(r["seconds"])
                and 96 <= int(r["tokens"]) <= 96 * CAP
            )
            for k, total, mixed in [
                ("calls", "correct", "mixed_call"),
                ("strict", "joint", "mixed_joint"),
                ("rewards", "points", "mixed"),
            ]:
                scores = list(map(int, r[k]))
                assert (
                    len(scores) == 96
                    and sum(scores) == int(r[total])
                    and different(scores) == int(r[mixed])
                )
            vals = list(map(int, r["rewards"]))
            assert set(vals) <= set(range(7)) | {8}
            assert r["calls"] == "".join(str(int(v >= 4)) for v in vals)
            assert r["strict"] == "".join(str(int(v == 8)) for v in vals)
            assert sum((min(v, 7) >> 1) & 1 for v in vals) == int(r["facts"])
            assert sum(min(v, 7) & 1 for v in vals) == int(r["format"])
        match(totals(b), job)
        a, z = map(datetime.fromisoformat, (job["first"], job["last"]))
        assert stop is None or a >= stop
        stop = z
        assert (
            (z - a).total_seconds() == float(job["monitor_s"]) >= float(job["seconds"])
        )
        assert 0 < float(job["peak_gib"]) < 48 and 0 <= float(job["job_busy"]) <= 100
    for key, table in zip(("pooled", "windows"), training_tables(steps)):
        audit(key, table)
    audit("cost", cost(jobs))
    streams = group(rows("streams"), "seed", "gpu")
    assert set(streams) == {(str(s), g) for s in SEEDS for g in GPUS.split(",")}
    for b in streams.values():
        assert len(b) == STEPS
        for j, r in enumerate(b):
            assert int(r["step"]) == j + 1 and int(r["end"]) > int(r["start"])
            assert j == 0 or r["start"] == b[j - 1]["end"]
    first = rows("initial_draws")
    assert len(first) == len(group(first, "seed", "slot")) == 288
    for r in first:
        assert int(r["equal"]) == int(r["yu"] == r["native"])
        assert int(r["case"]) == make(1, int(r["seed"]))[int(r["slot"]) // 4]
    return steps


def evaluation(cases, steps):
    table = rows("eval")
    assert len(table) == 61 * 770
    snaps = rows("checkpoints")
    assert [(t["name"], int(t["step"])) for t in snaps] == list(policies())
    p = read(OUT / "protocol.json")
    assert snaps[0]["adapter"] == p["adapter"]
    saves = {
        (t["arm"] + "_" + t["seed"], t["step"]): t["adapter"] for t in rows("snapshots")
    }
    assert len(saves) == 60
    for r in snaps[1:]:
        name, k = r["name"], r["step"]
        assert r["adapter"] == (
            p["prior"][name + "_" + k] if name.startswith("prior_") else saves[name, k]
        )
    blocks = group(table, "version", "arm", "seed", "step")
    assert len(blocks) == 61
    for name, k in policies():
        version = "initial" if not k else "p27" if name.startswith("prior_") else "p28"
        arm, _, s = name.removeprefix("prior_").partition("_")
        block = blocks[version, arm, s or "0", str(k)]
        assert sorted(int(r["case"]) for r in block) == list(range(192, 962))
        for r in block:
            c = cases[int(r["case"])]
            assert (r["task"], r["split"]) == (c["task"], c["split"])
            assert 0 < int(r["tokens"]) <= CAP and int(r["long"]) == int(
                int(r["body"]) >= 512
            )
            assert int(r["facts"]) == int(r["history_check"] == "ok")
            assert 0 <= int(r["call"]) <= int(r["tool"]) <= int(r["valid"]) <= 1
            assert int(r["format"]) == int(r["long"]) * int(r["sections"])
            assert int(r["joint"]) == int(r["facts"]) * int(r["call"]) * int(
                r["format"]
            )
    audit("curve", curves(table, steps))
    audit("history", user_counts(table))
    stats, blocks = paired(table)
    audit("intervals", stats)
    audit("paired_tasks", blocks)
    decision = verdict(stats, cost(rows("training")))
    assert read(OUT / "verdict.json") == decision
    print(
        "Validated", len(steps), "training steps,", len(table), "evaluations", decision
    )


def probes():
    pos = rows("positions")
    assert (
        len(pos)
        == len(group(pos, "step", "seed", "rank", "loc", "token", "row"))
        == 24576
    )
    assert all(0 <= float(t["tv"]) <= 1 and int(t["vocab"]) > 150000 for t in pos)
    audit("distribution", distributions(pos))
    d = rows("draws")
    assert len(d) == 4 * 384
    for b in group(d, "step", "seed", "slot").values():
        by = {r["mode"]: r["sha"] for r in b}
        assert set(by) == {"stock", "fast", "engine", "request"}
        assert all(int(r["match_stock"]) == int(r["sha"] == by["stock"]) for r in b)


def controls():
    pilot = rows("pilot_trace")
    assert len(pilot) == len(group(pilot, "rank", "pass")) == 6 * 48
    assert all(
        t[k] in ("1", "0")
        for t in pilot
        for k in ("before", "after", "shape", "order", "top3", "output")
    )
    results = rows("counter")
    assert len(results) == len(group(results, "mode", "seed", "slot")) == 864
    for b in group(results, "seed", "slot").values():
        assert {r["mode"] for r in b} == {"request", "engine", "align"} and len(
            {r["native"] for r in b}
        ) == 1
        assert all(int(t["equal"]) == int(t["native"] == t["yu"]) for t in b)
    by_mode = group(rows("late_positions"), "mode")
    summaries = []
    for name in ("fast", "align", "repeat"):
        z = by_mode[name,]
        assert len(z) == len(group(z, "rank", "loc", "token", "row")) == 6144
        assert all(0 <= float(r["tv"]) <= 1.0 and int(r["step"]) == 180 for r in z)
        summaries.extend({"mode": name, **r} for r in distributions(z))
    audit("late_distribution", summaries)
    late = rows("late_draws")
    assert len(late) == len(group(late, "mode", "rank", "row")) == 288
    assert all(int(r["same"]) == int(r["sha"] == r["ref"]) for r in late)


def main():
    assert __debug__
    checks = {
        k: v
        for v, k in [
            l.split() for l in (OUT / "checks.sha256").read_text().splitlines()
        ]
    }
    assert checks == {
        p.name: sha(p) for p in OUT.iterdir() if p.suffix in (".csv", ".json", ".svg")
    }
    for p in OUT.glob("*.svg"):
        assert ElementTree.parse(p).getroot().attrib["role"] == "img"
    probes()
    controls()
    evaluation(protocol(), training())
    if "counts.csv" in checks:
        from experiments.p28_counts import audit_counts

        audit_counts(rows("counts"), rows("cases"), rows("eval"))
    if {"trajectory.csv", "trajectory_windows.csv"}.intersection(checks):
        from experiments.p28_trajectory import audit_trajectory, overlap, summarize

        trajectory = rows("trajectory")
        audit_trajectory(rows("steps"), trajectory, rows("initial_draws"))
        audit("trajectory_windows", summarize(trajectory))
        audit("overlap", overlap(rows("steps")))
    extra = {"attribution.csv", "retest.csv", "retest_summary.csv"}
    if extra.intersection(checks):
        from experiments.p28_diagnostics import attribution, repeats

        assert extra <= checks.keys()
        table = rows("eval")
        audit("attribution", attribution(table, rows("cases")))
        audit("retest_summary", repeats(table, rows("retest"), rows("checkpoints")))
        print("Validated", len(rows("retest")), "additional greedy evaluations")


if __name__ == "__main__":
    main()
