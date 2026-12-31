"""Check all compact P2-3 evidence without a GPU, raw prompts, or torch."""

import csv
import json
import math
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

from experiments.p23_plan import OUT, sha


def read(name):
    with (OUT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def group(rows, key):
    d = defaultdict(list)
    for r in rows:
        d[r[key]].append(r)
    return d


def near(x, y):
    assert math.isclose(float(x), float(y), rel_tol=1e-8, abs_tol=1e-8), (x, y)


def probes():
    times = defaultdict(list)
    for r in read("operator"):
        times[int(r["m"]), int(r["bn"])].append(float(r["us"]))
    assert len(times) == 24 and all(len(v) == 20 and min(v) > 0 for v in times.values())
    checks = json.loads((OUT / "operator_check.json").read_text())["checks"]
    assert len(checks) == 44 and all(row[-1] == 0 for row in checks)
    for r in read("operator_median"):
        m = int(r["m"])
        a, b = [st.median(times[m, k]) for k in (0, 64)]
        near(a, r["native_us"])
        near(b, r["qv_us"])
        near(a / b, r["ratio"])
    events = defaultdict(list)
    for row in read("decode"):
        events[row["mode"], row["step"]].append(row)
    info = read("profiles")
    assert len(info) == len(events) == 12
    for step, rows in group(info, "step").items():
        assert len(rows) == 6 and len({r["digest"] for r in rows}) == 1
        for r in rows:
            assert r["diffs"] == "0" and r["requests"] == "16"
            assert (int(r["fast_calls"]) > 0) == (
                r["mode"] in ("fast", "sample", "trim_sample")
            )
            assert int(r["layers"]) == (112 if r["mode"] in ("base", "sample") else 28)
            pre1, pre2, *decode = events[r["mode"], step]
            near(float(pre1["prefill"]) + float(pre2["prefill"]), r["prefill_ms"])
            assert [int(t["cursor"]) for t in decode] == list(range(1830, 2031))
            assert all(int(t["returned"]) == 1 for t in decode)
            for key in ("elapsed", "decoder", "head", "sampler"):
                near(st.mean(float(t[key]) for t in decode), r[key + "_ms"])
    kernels = read("kernels")
    for r in kernels:
        n = int(r["to"]) - int(r["from"]) + 1
        near(float(r["total_us"]) / 1000 / n, r["ms_per_token"])
        near(float(r["launches"]) / n, r["calls_per_token"])
    paths = {(r["mode"], r["operator"]): int(r["launches"]) for r in kernels}
    assert paths["base", "_lora_expand_kernel"] == 9 * 112
    assert paths["fast", "_qv"] == 9 * 28
    assert ("fast", "_lora_expand_kernel") not in paths
    print("480 graph timing samples, 44 output checks, 12 slow-rank probes")


def online(cfg, selection, *, read=read):
    runs = {r["name"]: r for r in read("training")}
    traces = group(read("steps"), "arm")
    evidence = {r["name"]: r for r in read("hashes")}
    workers = group(read("workers"), "name")
    assert set(runs) == set(traces) == set(evidence) == set(dict(selection["jobs"]))
    assert len({r["config_common"] for r in evidence.values()}) == 1
    for name, mode in selection["jobs"]:
        r = runs[name]
        assert mode == r["method"] and r["cap"] == "2048"
        if mode != "base":
            assert len(workers[name]) == 6 and {w["gpu"] for w in workers[name]} == set(
                cfg["gpus"].split(",")
            )
            assert all(
                w["mode"] == mode
                and int(w["layers"]) == 28
                and (int(w["fast_calls"]) > 0) == (mode == "fast")
                for w in workers[name]
            )
        s = traces[name]
        assert [int(v["step"]) for v in s] == list(range(1, 25))
        wall = [float(t["seconds"]) for t in s]
        for v in s:
            near(
                sum(float(v[k]) for k in ["gen", "tail", "reduce", "publish"]),
                v["seconds"],
            )
            assert 0 < float(v["slow_s"]) <= float(v["gen"])
            assert 0 < int(v["longest"]) <= 2048
        near(sum(wall), r["seconds"])
        near(st.median(wall), r["median"])
        near(sorted(wall)[22], r["p95"])
        near(max(wall), r["worst"])
        near(sum(wall) / 600, r["gpu_h"])
        near(sum(wall) / 24, r["s_step"])
        near(st.mean(float(v["gen"]) for v in s), r["gen"])
        for key in ("hits", "tokens", "mixed", "pruned", "canceled"):
            near(sum(int(v[key]) for v in s), r[key])
        for key in ("tokens", "mixed", "active_tokens"):
            near(sum(int(v[key]) for v in s) / sum(wall), r[key + "_s"])
    answers = defaultdict(list)
    for row in read("answers"):
        answers[row["reference"], row["trial"]].append(row)
    pairs = read("paired")
    assert sorted([p["reference"], p["trial"]] for p in pairs) == sorted(
        selection["pairs"]
    )
    for pair in pairs:
        x, y = pair["reference"], pair["trial"]
        a, b = runs[x], runs[y]
        first, last = traces[x], traces[y]
        near(pair["p95_before"], a["p95"])
        near(pair["p95_after"], b["p95"])
        for field, metric in (
            ("p95_reduction", "p95"),
            ("gen_reduction", "gen"),
            ("step_reduction", "seconds"),
        ):
            near(1 - float(b[metric]) / float(a[metric]), pair[field])
        for field, metric in (("throughput", "tokens_s"), ("mixed_ratio", "mixed_s")):
            near(float(b[metric]) / float(a[metric]), pair[field])
        near(float(a["gpu_h"]) - float(b["gpu_h"]), pair["gpu_h_saved"])
        near(
            sum(float(u["seconds"]) > float(v["seconds"]) for u, v in zip(first, last)),
            pair["faster"],
        )
        rows = answers[x, y]
        assert (
            len(rows)
            == len({(t["step"], t["slot"], t["branch"]) for t in rows})
            == 2304
        )
        for t in rows:
            i, j, k = [int(t[key]) for key in ["step", "slot", "branch"]]
            assert 1 <= i <= 24 and 0 <= j < 24 and 0 <= k < 4
            assert (
                t["reference"] == x
                and int(t["prompt"]) == cfg["order"][(i - 1) * 24 + j]
            )
        for side, ss in (("before", first), ("after", last)):
            for num, chunk in group(rows, "step").items():
                raw = ss[int(num) - 1]
                for key, field in (
                    ("len", "tokens"),
                    ("hit", "hits"),
                    ("cut", "canceled"),
                ):
                    near(sum(int(t[side + "_" + key]) for t in chunk), raw[field])
                mixed = [
                    g
                    for g in group(chunk, "slot").values()
                    if 0 < sum(int(t[side + "_hit"]) for t in g) < 4
                ]
                near(len(mixed), raw["mixed"])
                assert all(t[side + "_cut"] == "0" for g in mixed for t in g)
                near(
                    sum(int(t[side + "_len"]) for g in mixed for t in g),
                    raw["active_tokens"],
                )
        for key in ("len", "hit", "cut", "hash"):
            near(
                sum(t["before_" + key] != t["after_" + key] for t in rows),
                pair[key + "_diff"],
            )
        for key in ("grad", "weights", "adapter"):
            near(
                sum(u[key] != v[key] for u, v in zip(first, last)), pair[key + "_diff"]
            )
        near(evidence[x]["valid"] != evidence[y]["valid"], pair["valid_diff"])
        equal = all(int(v) == 0 for k, v in pair.items() if k.endswith("_diff"))
        assert equal == bool(int(pair["identical"]))
        if equal:
            assert all(
                u[key] == v[key]
                for key in ("answers_sha", "stops_sha")
                for u, v in zip(first, last)
            )
        print(
            x,
            y,
            "P95",
            round(float(b["p95"]), 3),
            "identical",
            equal,
            "under goal",
            float(b["p95"]) <= cfg.get("goal_s", float(a["p95"])),
        )
    print(
        len(runs) * 24, "steps,", sum(map(len, answers.values())), "request comparisons"
    )


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    lines = (OUT / "checks.sha256").read_text().splitlines()
    assert {line.split()[1] for line in lines} == {
        p.name for p in OUT.iterdir() if p.suffix in (".csv", ".json", ".svg")
    }
    for line in lines:
        digest, file = line.split()
        assert digest == sha(OUT / file), file
    cfg, selection = [
        json.loads((OUT / name).read_text())
        for name in ("protocol.json", "selection.json")
    ]
    assert Counter(cfg["order"]) == Counter(list(range(192)) * 3)
    for file, digest in {**cfg["scripts"], **selection["code"]}.items():
        assert sha(Path("experiments") / file) == digest, file
    probes()
    online(cfg, selection)


if __name__ == "__main__":
    main()
