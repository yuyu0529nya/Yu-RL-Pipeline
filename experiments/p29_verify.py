"""Recompute the P2-9 decision from portable anonymous measurements on Python 3.9+."""

from collections import Counter
from datetime import datetime
from xml.etree import ElementTree

from experiments.p23_plan import sha
from experiments.p25_plan import check_codes
from experiments.p26_stats import group
from experiments.p26_verify import match
from experiments.p27_metrics import different, totals
from experiments.p27_task import CAP, GPUS, LR, STEPS, WIDTH, N, read
from experiments.p28_plan import rate
from experiments.p29_eval import OUT
from experiments.p29_export import probe_scores, rows, stress_pairs
from experiments.p29_metrics import ARMS, tables
from experiments.p29_plan import EVALS, JOBS, evaluations, method
from experiments.r2_inputs import make


def audit(key, expected):
    actual = rows(key)
    assert len(actual) == len(expected), key
    for x, y in zip(actual, expected):
        match(y, x)


def sources():
    p = read(OUT / "protocol.json")
    for k, v in method().items():
        assert p[k] == v, k
    check_codes(p["scripts"])
    assert all(sha(OUT / f) == h for f, h in p["indexes"].items())
    cases = rows("cases")
    modified = {int(r["case"]): r for r in rows("stress_cases")}
    assert len(cases) == 962 and len(modified) == 748
    held = {t["task"] for t in cases[N:]}
    assert len(held) == 19 and all(r["task"] not in held for r in cases[:N])
    mix = rows("mix")
    assert len(mix) == 4800
    assert not {r["history"] for r in mix} & {
        r["history"] for r in cases[N:] + list(modified.values())
    }
    for j, r in enumerate(mix):
        i = j % N
        assert int(r["epoch"]) == 1 + j // N and int(r["case"]) == i
        assert r["tool"] == cases[i]["target"] and r["task"] == cases[i]["task"]
        assert (r["mode"] == "original") == (r["history"] == cases[i]["history"])
        assert 0 < int(r["length"]) <= WIDTH
    for i, r in modified.items():
        assert N <= i < 962 and (r["task"], int(r["turns"])) == (
            cases[i]["task"],
            int(cases[i]["turns"]) + 1,
        )
    return cases, mix, modified


def training(cases, mix):
    jobs = rows("training")
    assert [(r["arm"], int(r["seed"])) for r in jobs] == JOBS
    raw = rows("steps")
    assert len(raw) == len(jobs) * STEPS
    blocks = group(raw, "arm", "seed")
    counts = group(rows("train_counts"), "arm", "seed", "end")
    windows = []
    prev = None
    for job in jobs:
        a, s = job["arm"], job["seed"]
        b = blocks[a, s]
        assert len(b) == 200
        t0, t1 = (datetime.fromisoformat(job[k]) for k in ("first", "last"))
        assert prev is None or t0 >= prev
        prev = t1
        assert (
            (t1 - t0).total_seconds()
            == float(job["monitor_s"])
            >= float(job["seconds"])
        )
        assert 0 < float(job["peak_gib"]) < 48 and 0 <= float(job["job_busy"]) <= 100
        match(totals(b), job)
        order = make(STEPS, int(s))
        labels = [
            cases[i]["turns"] if a == "data" else mix[j // N * N + i]["turns"]
            for j, i in enumerate(order)
        ]
        for j, r in enumerate(b):
            assert (
                int(r["step"]) == j + 1
                and abs(float(r["lr"]) - (LR if a == "lr" else rate(j))) < 1e-11
            )
            assert (
                0 < float(r["gen"]) <= float(r["seconds"])
                and 96 <= int(r["tokens"]) <= CAP * 96
            )
            for values, summary, mixed in [
                ("rewards", "points", "mixed"),
                ("calls", "correct", "mixed_call"),
                ("strict", "joint", "mixed_joint"),
            ]:
                scores = list(map(int, r[values]))
                assert (
                    len(scores) == 96
                    and sum(scores) == int(r[summary])
                    and different(scores) == int(r[mixed])
                )
            vals = list(map(int, r["rewards"]))
            assert set(vals) <= set(range(7)) | {8}
            assert r["calls"] == "".join(str(int(v >= 4)) for v in vals)
            assert r["strict"] == "".join(str(int(v == 8)) for v in vals)
        for j in range(0, STEPS, 20):
            windows.append(
                {"arm": a, "seed": s, "end": j + 20, **totals(b[j : j + 20])}
            )
            dist = Counter()
            for r in counts[a, s, str(j + 20)]:
                assert int(r["n"]) > 0
                dist[r["actual"]] += int(r["n"])
            assert dist == Counter(
                x for x in labels[24 * j : 24 * (j + 20)] for _ in range(4)
            )
    audit("windows", windows)
    audit(
        "pooled",
        [{"arm": a, **totals([z for z in raw if z["arm"] == a])} for a in ARMS],
    )
    streams = group(rows("streams"), "arm", "seed", "gpu")
    assert len(streams) == 72
    logs = rows("samplers")
    assert len(logs) == len(group(logs, "arm", "seed", "gpu")) == 75
    for r in logs:
        a, s, g = r["arm"], r["seed"], r["gpu"]
        if a == "verl":
            assert g == "all" and r["mode"] == "vllm"
            continue
        assert g in GPUS.split(",") and (a, int(s)) in JOBS
        assert (int(r["calls"]) == 0) == (a == "stock")
        assert r["mode"] == ("expand" if a == "stock" else "fast")
        b = streams[a, s, g]
        assert len(b) == STEPS
        for j, z in enumerate(b):
            assert int(z["step"]) == j + 1 and int(z["start"]) < int(z["end"])
            assert not j or z["start"] == b[j - 1]["end"]
    return jobs


def evaluate(cases, modified, jobs):
    snaps = rows("snapshots")
    adapters = {
        (r["arm"] + "_" + r["seed"], int(r["step"])): r["adapter"] for r in snaps
    }
    assert len(snaps) == len(adapters) == 150
    adapters.update(
        {(k, 200): v for k, v in read(OUT / "protocol.json")["prior"].items()}
    )
    all_rows = {
        key: rows(key) for key in ["eval", "repeat", "stress_eval", "prior", "probes"]
    }
    mapped = group([x for b in all_rows.values() for x in b], "mode")
    for m in EVALS:
        data = mapped[m,]
        planned = evaluations(m)
        assert len(data) == 770 * len(planned)
        by_job = group(data, "arm", "seed", "step")
        for name, k in planned:
            arm, s = name.removeprefix("prior_").split("_")
            block = by_job[arm, s, str(k)]
            assert sorted(int(r["case"]) for r in block) == list(range(N, 962))
            for r in block:
                i = int(r["case"])
                c = modified.get(i, cases[i]) if m.endswith("_stress") else cases[i]
                assert c["task"] == r["task"] and c["turns"] == r["turns"]
                assert r["adapter"] == adapters[name, k]
                assert (r["turns"] == r["prediction"]) == (
                    r["history_check"] in ("ok", "calls")
                )
                assert int(r["joint"]) == int(r["call"]) * int(r["facts"]) * int(
                    r["format"]
                )
                assert 0 < int(r["tokens"]) <= CAP
    probes = all_rows["probes"]
    assert len(probes) == 3080 and all(
        t["adapter"] == adapters["prior_yu_271000", 200] for t in probes
    )
    audit("probe_summary", probe_scores(probes))
    pairs = stress_pairs(
        all_rows["eval"], all_rows["stress_eval"], rows("stress_cases")
    )
    audit("stress", pairs)
    report, decision = tables(all_rows["eval"], jobs, all_rows["repeat"], pairs)
    for key, b in report.items():
        audit(key, b)
    assert read(OUT / "verdict.json") == decision
    print(
        "Verified",
        len(jobs) * STEPS,
        "training steps and",
        sum(len(b) for b in all_rows.values()),
        "generations incl. probes",
        decision,
    )


def main():
    assert __debug__
    checks = {
        k: v
        for v, k in (
            line.split() for line in (OUT / "checks.sha256").read_text().splitlines()
        )
    }
    assert checks == {
        p.name: sha(p) for p in OUT.iterdir() if p.suffix in {".json", ".svg", ".csv"}
    }
    for p in OUT.glob("*.svg"):
        assert ElementTree.parse(p).getroot().attrib["role"] == "img"
    cases, mix, modified = sources()
    evaluate(cases, modified, training(cases, mix))
    from experiments.p29_breakdown import grouped

    for name, table in grouped().items():
        audit(name, table)


if __name__ == "__main__":
    main()
