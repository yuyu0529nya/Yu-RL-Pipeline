"""Rebuild the P2-7 portable metrics using the standard library only."""

import csv
import math
from collections import Counter
from datetime import datetime
from xml.etree import ElementTree

from experiments.p23_plan import sha
from experiments.p25_plan import check_codes
from experiments.p26_stats import group
from experiments.p26_verify import match
from experiments.p27_eval import policies
from experiments.p27_metrics import costs, curves, different, intervals, signal, totals
from experiments.p27_plan import GAINS, JOBS, check_grad
from experiments.p27_task import (
    CAP,
    CHECKS,
    GPUS,
    LR,
    OUT,
    SEEDS,
    STEPS,
    WIDTH,
    N,
    read,
)
from experiments.r2_inputs import make


def rows(name):
    with (OUT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def audit(expected, key):
    observed = rows(key)
    assert len(expected) == len(observed)
    for t, u in zip(expected, observed):
        match(t, u)


def protocol():
    p = read(OUT / "protocol.json")
    check_codes(p["scripts"])
    assert p["model"] == "Qwen2.5-7B-Instruct" and p["gpus"] == GPUS
    assert (p["lr"], p["width"], p["cap"], p["steps"]) == (LR, WIDTH, CAP, STEPS)
    assert p["jobs"] == list(map(list, JOBS)) and p["seeds"] == list(SEEDS)
    assert (
        p["checks"] == [0, *CHECKS]
        and p["primary_pp"] == 5
        and p["sensitivity_pp"] == list(GAINS)
    )
    assert (
        sha(OUT / "gradient.csv") == p["gradient_sha"]
        and p["grad_steps"] == check_grad()
    )
    for t in rows("gradient"):
        assert (
            int(t["elements"]) == 2523136
            and float(t["adv_error"]) < 1e-5
            and 0 <= int(t["mixed"]) <= 24
        )
        assert 96 <= int(t["tokens"]) <= 96 * CAP
    cases = rows("cases")
    assert sha(OUT / "cases.csv") == p["cases"]
    assert [int(t["case"]) for t in cases] == list(range(len(cases)))
    assert len(cases) == len({r["history"] for r in cases}) > N
    assert all(
        0 < int(t["prompt_tokens"]) <= WIDTH and (j < N) == (t["split"] == "train")
        for j, t in enumerate(cases)
    )
    held = {t["task"] for t in cases[N:]}
    assert not held & {t["task"] for t in cases[:N]} and len(held) == 7
    pilot = rows("pilot")
    assert len(pilot) == 768 and len(group(pilot, "prompt", "case", "sample")) == 768
    for mode in ("legacy", "full"):
        b = [t for t in pilot if t["prompt"] == mode]
        assert Counter(int(t["case"]) for t in b) == {j: 4 for j in range(96)}
        for part in group(b, "case").values():
            assert [int(t["sample"]) for t in part] == list(range(4))
        z = signal(
            [
                {
                    k: int(r[k])
                    for k in (
                        "call",
                        "facts",
                        "format",
                        "joint",
                        "long",
                        "valid",
                        "body",
                        "sections",
                    )
                }
                for r in b
            ]
        )
        print(mode, z["correct"], z["mixed_call"], z["mixed"])
    return cases


def training():
    data = rows("steps")
    assert len(data) == 6 * STEPS
    blocks = group(data, "arm", "seed")
    jobs = rows("training")
    assert [(t["arm"], int(t["seed"])) for t in jobs] == JOBS
    last = None
    windows = []
    for job in jobs:
        a, s = job["arm"], job["seed"]
        order = make(STEPS, int(s))
        assert Counter(order) == {j: 25 for j in range(N)}
        assert all(len(set(order[i : i + 24])) == 24 for i in range(0, len(order), 24))
        b = blocks[a, s]
        assert [int(r["step"]) for r in b] == list(range(1, STEPS + 1))
        for t in b:
            assert (
                0 < float(t["gen"]) <= float(t["seconds"])
                and 0 <= float(t["grad"]) < math.inf
            )
            assert 96 <= int(t["tokens"]) <= 96 * CAP
            for trace, metric, count in [
                ("rewards", "mixed", "points"),
                ("calls", "mixed_call", "correct"),
                ("strict", "mixed_joint", "joint"),
            ]:
                vals = list(map(int, t[trace]))
                assert len(vals) == 96 and max(vals) <= (8 if trace == "rewards" else 1)
                assert different(vals) == int(t[metric]) and sum(vals) == int(t[count])
            # Score 8 encodes all three checks passing plus the joint bonus.
            codes = [int(x) for x in t["rewards"]]
            assert 7 not in codes
            assert t["calls"] == "".join(str(int(v >= 4)) for v in codes)
            assert t["strict"] == "".join(str(int(v == 8)) for v in codes)
            bits = [min(v, 7) for v in codes]
            assert sum((v >> 1) & 1 for v in bits) == int(t["facts"])
            assert sum(v & 1 for v in bits) == int(t["format"])
            assert int(t["points"]) == 4 * int(t["correct"]) + 2 * int(
                t["facts"]
            ) + int(t["format"]) + int(t["joint"])
            assert int(t["joint"]) <= min(
                int(t[k]) for k in ("correct", "facts", "format")
            )
            if a == "verl":
                assert float(t["old"]) > 0 and float(t["update"]) > 0 and not t["tail"]
            else:
                assert (
                    0
                    <= float(t["tail"])
                    <= float(t["seconds"]) - float(t["gen"]) + 1e-5
                )
        match(totals(b), job)
        start, end = [datetime.fromisoformat(job[k]) for k in ("first", "last")]
        assert last is None or start >= last
        last = end
        dt = (end - start).total_seconds()
        assert dt >= float(job["seconds"]) and 0 < float(job["peak_gib"]) < 48
        match({"monitor_s": dt, "job_tok_s": int(job["tokens"]) / dt}, job)
        for i in range(0, STEPS, 20):
            windows.append(
                {"arm": a, "seed": s, "end": i + 20, **totals(b[i : i + 20])}
            )
        print(
            a,
            s,
            *(
                round(float(job[k]), 4)
                for k in ("tok_s", "p95", "effective", "joint_mixed")
            ),
        )
    audit(windows, "windows")
    audit(
        [
            {"arm": a, **totals([r for r in data if r["arm"] == a])}
            for a in ("verl", "yu")
        ],
        "pooled",
    )
    assert len(rows("hashes")) == len(group(rows("hashes"), "name", "file")) == 30
    return data


def evaluation(cases, steps):
    snaps = rows("checkpoints")
    assert [(t["name"], int(t["step"])) for t in snaps] == list(policies())
    assert len({r["adapter"] for r in snaps}) == len(snaps)
    assert snaps[0]["adapter"] == read(OUT / "protocol.json")["adapter"]
    assert all((float(t["delta"]) == 0) == (int(t["step"]) == 0) for t in snaps)
    assert {(t["name"], t["step"], t["adapter"]) for t in snaps[1:]} == {
        (r["arm"] + "_" + r["seed"], r["step"], r["adapter"]) for r in rows("snapshots")
    }
    data = rows("eval")
    blocks = group(data, "arm", "seed", "step")
    assert len(blocks) == len(snaps)
    for name, k in policies():
        a, _, s = name.partition("_")
        part = blocks[a, s or "0", str(k)]
        assert sorted(int(r["case"]) for r in part) == list(range(N, len(cases)))
        for t in part:
            assert (
                t["task"] == cases[int(t["case"])]["task"]
                and 0 < int(t["tokens"]) <= CAP
            )
            assert int(t["long"]) == int(int(t["body"]) >= 512)
            assert t["history_check"] in ("ok", "invalid", "turns", "calls", "both")
            assert int(t["facts"]) == int(t["history_check"] == "ok")
            assert 0 <= int(t["call"]) <= int(t["tool"]) <= int(t["valid"]) <= 1
            assert int(t["format"]) == int(t["long"]) * int(t["sections"])
            assert int(t["joint"]) == int(t["format"]) * int(t["facts"]) * int(
                t["call"]
            )
    curve, gates = curves(steps, data)
    audit(curve, "curve")
    audit(gates, "gates")
    audit(costs(gates), "costs")
    from experiments.p27_diagnostics import (
        absolute_targets,
        endpoint,
        history_by_task,
        measured_costs,
        near_final,
        sampling,
    )

    groups, coverage = sampling(steps)
    audit(groups, "sampling")
    audit(coverage, "coverage")
    audit(near_final(curve), "near_final")
    audit(absolute_targets(curve), "absolute_targets")
    audit(endpoint(data, cases), "endpoint")
    audit(history_by_task(data), "history")
    audit(measured_costs(gates, rows("snapshots")), "job_costs")
    audit(intervals(data), "intervals")
    print("P2-7 verified", len(steps), "steps", len(data), "evaluations")


def main():
    manifest = {
        k: v
        for v, k in [
            line.split() for line in (OUT / "checks.sha256").read_text().splitlines()
        ]
    }
    assert manifest == {
        p.name: sha(p) for p in OUT.iterdir() if p.suffix in (".json", ".csv", ".svg")
    }
    for p in OUT.glob("*.svg"):
        assert ElementTree.parse(p).getroot().attrib["role"] == "img"
    cases = protocol()
    evaluation(cases, training())


if __name__ == "__main__":
    main()
