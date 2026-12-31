"""Recalculate P2-10 training, stress, cold replay and the registered decision on CPU."""

import csv
import math
import re
from datetime import datetime
from itertools import product
from xml.etree import ElementTree

from experiments.p23_plan import sha
from experiments.p25_plan import check_codes
from experiments.p26_stats import group
from experiments.p26_verify import match
from experiments.p27_metrics import different, totals
from experiments.p27_task import CAP, CHECKS, GPUS, SEEDS, STEPS, read
from experiments.p28_plan import rate
from experiments.p29_export import stress_pairs
from experiments.p29_metrics import CASES, HISTORY
from experiments.p29_training import settings
from experiments.p210_metrics import ARMS, tables
from experiments.p210_plan import EVALS, JOBS, OUT, evaluations, protocol, verify_inputs
from experiments.p210_training import verify_groups

GPU_IDS = GPUS.split(",")
EVAL_FILES = {
    "eval": {"primary", "curve"},
    "repeat": {"primary_cold"},
    "stress_eval": {"primary_stress"},
}


def rows(key):
    with (OUT / f"{key}.csv").open() as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        assert fields and len(fields) == len(set(fields)), key
        records = list(reader)
    assert records and all(None not in r and None not in r.values() for r in records), (
        key
    )
    return records


def audit(key, expected):
    observed = rows(key)
    assert len(observed) == len(expected), key
    for a, b in zip(expected, observed):
        assert a.keys() == b.keys(), key
        match(a, b)


def verify_files(out):
    checks = {}
    for line in (out / "checks.sha256").read_text().splitlines():
        digest, name = line.split()
        assert name not in checks, name
        checks[name] = digest
    assert checks and checks == {
        f.name: sha(f) for f in out.iterdir() if f.suffix in {".csv", ".json", ".svg"}
    }
    for path in out.glob("*.svg"):
        assert ElementTree.parse(path).getroot().attrib["role"] == "img"


def step(r, k):
    assert int(r["step"]) == k and math.isclose(
        float(r["lr"]), rate(k - 1), rel_tol=1e-9
    )
    seconds, gen = float(r["seconds"]), float(r["gen"])
    assert 0 < gen <= seconds < math.inf and 0 <= float(r["grad"]) < math.inf
    assert 96 <= int(r["tokens"]) <= CAP * 96 and 0 <= int(r["capped"]) <= 96
    if r["arm"] == "verl":
        assert r["tail"] == "" and int(r["splits"]) == 0
        assert 0 < float(r["old"]) <= seconds and 0 < float(r["update"]) <= seconds
    else:
        assert r["arm"] == "yu" and r["old"] == r["update"] == ""
        assert 0 <= float(r["tail"]) <= seconds - gen and 0 <= int(r["splits"]) <= 1
    for key, total, mixed in (
        ("rewards", "points", "mixed"),
        ("calls", "correct", "mixed_call"),
        ("strict", "joint", "mixed_joint"),
    ):
        values = list(map(int, r[key]))
        assert len(values) == 96 and sum(values) == int(r[total])
        assert different(values) == int(r[mixed])
    rewards = r["rewards"]
    assert set(rewards) <= set("01234568")
    assert r["calls"] == "".join("1" if v in "4568" else "0" for v in rewards)
    assert r["strict"] == "".join("1" if v == "8" else "0" for v in rewards)
    assert sum(v in "2368" for v in rewards) == int(r["facts"])
    assert sum(v in "1358" for v in rewards) == int(r["format"])
    assert int(r["correct"]) <= int(r["valid"]) <= 96
    assert int(r["format"]) <= int(r["long"]) <= 96
    assert int(r["format"]) <= int(r["sections"]) <= 96
    assert int(r["body"]) >= 512 * int(r["long"])


def sampler_check(samplers, streams):
    expected = {
        (a, str(s), g)
        for a, s in product(ARMS, SEEDS)
        for g in (["all"] if a == "verl" else GPU_IDS)
    }
    assert len(samplers) == len(expected)
    blocks = group(streams, "arm", "seed", "gpu")
    assert set(blocks) == {k for k in expected if k[0] == "yu"}
    for r in samplers:
        key = (r["arm"], r["seed"], r["gpu"])
        assert key in expected
        expected.remove(key)
        match(settings(r["arm"]), r)
        if r["arm"] == "verl":
            assert r["mode"] == "vllm" and r["calls"] == ""
            continue
        assert r["mode"] == "fast" and int(r["calls"]) > 0
        b = blocks[key]
        assert len(b) == STEPS
        for i, rng in enumerate(b):
            assert int(rng["step"]) == i + 1 and 0 <= int(rng["start"]) < int(
                rng["end"]
            )
            assert i == 0 or rng["start"] == b[i - 1]["end"]


def fingerprints(records, expected):
    """Raw files remain on the server. Check the exported hash inventory."""
    assert len(records) == len(expected)
    assert {(r[0], r[1]) for r in records} == expected
    assert all(re.fullmatch("[0-9a-f]{64}", r[2]) for r in records)


def training(mix, planned):
    jobs = rows("training")
    assert [(j["arm"], int(j["seed"])) for j in jobs] == list(planned)
    assert len(jobs) == 6 and set(planned) == set(product(ARMS, SEEDS))
    raw = rows("steps")
    assert len(raw) == len(jobs) * STEPS
    by_job = group(raw, "arm", "seed")
    windows = []
    expected_hashes = set()
    previous = None
    for job in jobs:
        arm, s = job["arm"], job["seed"]
        records = by_job[arm, s]
        assert len(records) == STEPS
        start, end = map(datetime.fromisoformat, (job["first"], job["last"]))
        assert previous is None or start >= previous
        previous = end
        assert (
            (end - start).total_seconds()
            == float(job["monitor_s"])
            >= float(job["seconds"])
        )
        assert 0 < float(job["peak_gib"]) < 48 and 0 <= float(job["job_busy"]) <= 100
        for i, r in enumerate(records, 1):
            step(r, i)
        summary = totals(records)
        match(
            {**summary, "job_tok_s": summary["tokens"] / float(job["monitor_s"])}, job
        )
        for j in range(0, STEPS, 20):
            windows.append(
                {"arm": arm, "seed": s, "end": j + 20, **totals(records[j : j + 20])}
            )
        names = ["console.log", "gpu.csv"]
        if arm == "verl":
            names.extend(["scores.jsonl", "steps.txt", "overrides.yaml"])
        else:
            names.extend(
                ["config.json", "steps.jsonl", "shared_start.json", "shared_end.json"]
            )
            for gpu in GPU_IDS:
                names.extend([f"sampler_{gpu}.json", f"draws_{gpu}.jsonl"])
        expected_hashes.update((f"{arm}_{s}", file) for file in names)
    fingerprints(
        [(r["name"], r["file"], r["sha"]) for r in rows("hashes")], expected_hashes
    )
    sampler_check(rows("samplers"), rows("streams"))
    audit("windows", windows)
    audit(
        "pooled",
        [{"arm": a, **totals([r for r in raw if r["arm"] == a])} for a in ARMS],
    )
    audit(
        "train_signal",
        verify_groups(
            raw,
            rows("train_counts"),
            [int(r["turns"]) for r in mix],
            rows("train_groups"),
        ),
    )
    return jobs


def adapters(snapshots, jobs):
    expected = {(r["arm"] + "_" + r["seed"], k) for r in jobs for k in CHECKS}
    names = [
        (r["arm"] + "_" + r["seed"], int(r["step"]), r["adapter"]) for r in snapshots
    ]
    fingerprints(names, expected)
    times = {
        (r["arm"] + "_" + r["seed"], int(r["step"])): float(r["job_h_at_save"])
        for r in snapshots
    }
    for job in jobs:
        name = job["arm"] + "_" + job["seed"]
        prev = 0
        for k in CHECKS:
            now = times[name, k]
            assert prev < now <= float(job["monitor_s"]) / 600
            prev = now
    return {(name, k): h for name, k, h in names}


def prediction(r, c, adapter):
    assert r["adapter"] == adapter and int(r["pass"]) == 1
    assert r["task"] == str(c["task"]) and r["turns"] == str(c["turns"])
    assert r["history_check"] in HISTORY and re.fullmatch("[0-9a-f]{64}", r["sha"])
    assert r["prediction"] == "invalid" or str(int(r["prediction"])) == r["prediction"]
    assert (r["turns"] == r["prediction"]) == (r["history_check"] in ("ok", "calls"))
    assert r["history_check"] != "invalid" or r["prediction"] == "invalid"
    assert int(r["facts"]) == int(r["history_check"] == "ok")
    assert 0 < int(r["tokens"]) <= CAP and int(r["body"]) >= 0
    assert int(r["long"]) == int(int(r["body"]) >= 512) and int(r["sections"]) in (0, 1)
    assert int(r["format"]) == int(r["long"]) * int(r["sections"])
    assert 0 <= int(r["call"]) <= int(r["tool"]) <= int(r["valid"]) <= 1
    assert int(r["joint"]) == int(r["call"]) * int(r["facts"]) * int(r["format"])


def mode_check(data, planned, cases, modified, weights):
    # p29_export.extract preserves shard, adapter and case order. This also
    # checks the reversed adapter order of the cold replay.
    assert len(data) == len(planned) * len(CASES)
    cursor = iter(data)
    for rank in range(6):
        for name, k in planned:
            arm, s = name.split("_")
            for i in CASES[rank::6]:
                r = next(cursor)
                assert (r["arm"], r["seed"], int(r["step"]), int(r["case"])) == (
                    arm,
                    s,
                    k,
                    i,
                )
                assert r["split"] == cases[i]["split"]
                prediction(r, modified.get(i, cases[i]), weights[name, k])


def evaluate(cases, modified, jobs):
    weights = adapters(rows("snapshots"), jobs)
    fingerprints(
        [(r["mode"], int(r["rank"]), r["sha"]) for r in rows("eval_hashes")],
        set(product(EVALS, range(6))),
    )
    batches = {key: rows(key) for key in EVAL_FILES}
    assert set(EVALS) == set().union(*EVAL_FILES.values())
    for key, modes in EVAL_FILES.items():
        by_mode = group(batches[key], "mode")
        assert set(by_mode) == {(m,) for m in modes}
        for m in modes:
            plan = list(evaluations(m))
            mode_check(
                by_mode[m,],
                plan,
                cases,
                modified if m.endswith("_stress") else {},
                weights,
            )
    pairs = stress_pairs(batches["eval"], batches["stress_eval"], rows("stress_cases"))
    audit("stress", pairs)
    report, decision = tables(batches["eval"], jobs, batches["repeat"], pairs)
    for name, b in report.items():
        audit(name, b)
    assert read(OUT / "verdict.json") == decision
    print(
        "Verified",
        len(jobs) * STEPS,
        "steps,",
        sum(len(b) for b in batches.values()),
        "evaluations and",
        len(pairs),
        "paired stress cases",
        decision,
    )
    return decision


def main():
    assert __debug__
    verify_files(OUT)
    p = read(OUT / "protocol.json")
    assert p["inputs_sha"] == sha(OUT / "inputs.json")
    check_codes(p["scripts"])
    assert p == protocol()
    cases, mix, modified = verify_inputs()
    evaluate(cases, modified, training(mix, JOBS))


if __name__ == "__main__":
    main()
