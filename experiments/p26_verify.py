"""Verify the portable P2-6 evidence with the Python standard library."""

import math
import re
from collections import Counter
from datetime import datetime
from xml.etree import ElementTree

from experiments.p23_plan import sha
from experiments.p25_plan import check_codes
from experiments.p26_plan import JOBS
from experiments.p26_stats import (
    compare,
    coverage,
    eval_totals,
    group,
    paired_eval,
    read_csv,
    totals,
)
from experiments.p26_task import CHECKS, GPUS, OUT, SEEDS, read
from experiments.r2_inputs import make


def match(expected, actual):
    for key, value in expected.items():
        if isinstance(value, float):
            assert math.isclose(
                value, float(actual[key]), rel_tol=1e-9, abs_tol=1e-10
            ), (key, value, actual[key])
        else:
            assert str(actual[key]) == str(value), (key, value, actual[key])


def manifest():
    checks = {}
    for line in (OUT / "checks.sha256").read_text().splitlines():
        digest, file = line.split()
        assert file not in checks
        checks[file] = digest
    assert checks == {
        p.name: sha(p) for p in OUT.iterdir() if p.suffix in (".json", ".svg", ".csv")
    }
    for p in OUT.glob("*.svg"):
        assert ElementTree.parse(p).getroot().attrib["role"] == "img"


def protocol():
    cfg = read(OUT / "protocol.json")
    assert cfg["seeds"] == list(SEEDS) and cfg["jobs"] == [list(job) for job in JOBS]
    assert cfg["model"] == "Qwen2.5-7B-Instruct" and cfg["gpus"] == GPUS
    assert [
        cfg[k] for k in ("width", "cap", "train_steps", "prompts", "responses")
    ] == [768, 2048, 200, 24, 4]
    assert cfg["checkpoints"] == [0, *CHECKS]
    check_codes(cfg["scripts"])
    for seed in SEEDS:
        order = cfg["order"][str(seed)]
        assert order == make(200, seed)
        assert Counter(order) == {i: 25 for i in range(192)}
        assert all(len(set(order[i : i + 24])) == 24 for i in range(0, 4800, 24))
    cases = read_csv("cases")
    assert [int(r["case"]) for r in cases] == list(range(616))
    assert [r["split"] for r in cases] == ["train"] * 192 + ["test"] * 424
    held = {r["task"] for r in cases[192:]}
    assert len(held) == 7 and not held & {r["task"] for r in cases[:192]}
    pilots = read_csv("pilot")
    assert len(pilots) == 96 and {(int(t["case"]), t["prompt"]) for t in pilots} == {
        (i, v) for i in range(0, 192, 4) for v in ("brief", "full")
    }
    assert all(
        0 < int(t["n"]) <= 2048 and 0 <= int(t["hit"]) <= int(t["parsed"]) <= 1
        for t in pilots
    )
    pre = read_csv("preflight")
    assert [(t["arm"], t["seed"], int(t["steps"])) for t in pre] == [
        ("verl", "271041", 2),
        ("yu", "271041", 2),
    ]
    return cases


def train():
    rows = read_csv("steps")
    jobs = read_csv("training")
    groups = group(rows, "arm", "seed")
    windows = group(read_csv("windows"), "arm", "seed")
    assert len(rows) == 1200 and len(windows) == len(groups) == len(jobs) == 6
    assert [(t["arm"], int(t["seed"])) for t in jobs] == JOBS
    last = None
    for job in jobs:
        a, s = job["arm"], job["seed"]
        block = groups[a, s]
        assert [int(t["step"]) for t in block] == list(range(1, 201))
        for t in block:
            bits = t["outcomes"]
            assert len(bits) == 96 and set(bits) <= {"0", "1"}
            assert (
                bits.count("1")
                == int(t["hits"])
                <= int(t["tool"])
                <= int(t["parsed"])
                <= 96
            )
            assert sum(len(set(bits[k : k + 4])) == 2 for k in range(0, 96, 4)) == int(
                t["mixed"]
            )
            assert 0 < float(t["gen"]) <= float(t["seconds"])
            assert 96 <= int(t["tokens"]) <= 96 * int(t["longest"]) <= 96 * 2048
            assert (int(t["capped"]) > 0) == (int(t["longest"]) == 2048)
            assert (
                len(t["text_sizes"].split()) == 96
                and min(map(int, t["text_sizes"].split())) >= 0
            )
            assert 0 <= float(t["grad"]) < math.inf
            if a == "verl":
                assert (
                    float(t["old"]) > 0
                    and float(t["update"]) > 0
                    and 0 < float(t["worker_gen"]) <= float(t["gen"])
                    and t["tail"] == ""
                    and int(t["splits"]) == 0
                )
            else:
                assert (
                    0
                    <= float(t["tail"])
                    <= float(t["seconds"]) - float(t["gen"]) + 1e-6
                )
                assert 0 <= int(t["splits"]) <= min(1, int(t["mixed"]))
                assert t["worker_gen"] == ""
        match(totals(block), job)
        assert float(job["p95"]) == sorted(float(t["seconds"]) for t in block)[189]
        start, end = [datetime.fromisoformat(job[k]) for k in ("first", "last")]
        assert last is None or start >= last
        last = end
        sec = (end - start).total_seconds()
        assert sec >= float(job["seconds"])
        match(
            {
                "monitor_s": sec,
                "job_tokens_s": int(job["tokens"]) / sec,
                "job_answers_s": 19200 / sec,
            },
            job,
        )
        assert 0 < float(job["peak_gib"]) < 48 and 0 <= float(job["job_busy"]) <= 100
        assert len(windows[a, s]) == 8
        for i, v in enumerate(windows[a, s]):
            match(
                {
                    "start": 25 * i + 1,
                    "end": 25 * i + 25,
                    **totals(block[i * 25 : (i + 1) * 25]),
                },
                v,
            )
        print(
            a,
            s,
            round(float(job["tokens_s"]), 2),
            round(float(job["p95"]), 2),
            "mean >=512 overall and at end",
            min(float(job["avg_len"]), float(windows[a, s][-1]["avg_len"])) >= 512,
        )
    pooled = read_csv("pooled")
    assert [r["arm"] for r in pooled] == ["verl", "yu"]
    for row in pooled:
        match(totals([t for t in rows if t["arm"] == row["arm"]]), row)
    hashes = read_csv("hashes")
    assert len(hashes) == 30 and len(group(hashes, "name", "file")) == 30
    assert all(re.fullmatch(r"[0-9a-f]{64}", r["sha"]) for r in hashes)
    observed = read_csv("coverage")
    expected = coverage(rows, read(OUT / "protocol.json")["order"])
    assert len(observed) == len(expected) == 6 * 192
    for a, b in zip(expected, observed):
        assert a["visits"] == 25 and 0 <= a["mixed"] <= a["hits"] <= 100
        match(a, b)
    for key, case_rows in group(observed, "arm", "seed").items():
        for metric in ["hits", "mixed"]:
            assert sum(int(r[metric]) for r in case_rows) == sum(
                int(r[metric]) for r in groups[key]
            )
    return rows


def evaluation(cases):
    context = read_csv("context")
    assert [int(t["case"]) for t in context] == list(range(len(cases)))
    for r in context:
        assert (r["original"], r["visibility"]) in {
            ("present", "present"),
            ("absent", "absent"),
            ("present", "absent"),
            ("other", "other"),
        }
    snapshots = read_csv("checkpoints")
    expected = {("initial", 0, 0)} | {(a, s, k) for a, s in JOBS for k in CHECKS}
    assert len(snapshots) == 25 and len({t["adapter"] for t in snapshots}) == 25
    assert snapshots[0]["adapter"] == read(OUT / "protocol.json")["adapter"]
    assert {(r["name"], int(r["step"])) for r in snapshots} == {
        (f"{a}_{s}" if k else a, k) for a, s, k in expected
    }
    assert all((float(t["delta_l2"]) == 0) == (t["step"] == "0") for t in snapshots)
    rows = read_csv("eval")
    blocks = group(rows, "arm", "seed", "step")
    curve = read_csv("curve")
    assert len(blocks) == len(curve) == 25 and len(rows) == 10600
    assert {(t["arm"], int(t["seed"]), int(t["step"])) for t in curve} == expected
    for pt in curve:
        chunk = blocks[pt["arm"], pt["seed"], pt["step"]]
        assert sorted(int(t["case"]) for t in chunk) == list(range(192, 616))
        for t in chunk:
            assert cases[int(t["case"])]["task"] == t["task"]
            for k in ("target", "visibility"):
                assert t[k] == context[int(t["case"])][k]
            assert 0 <= int(t["hit"]) <= int(t["tool"]) <= int(t["parsed"]) <= 1
            assert 0 < int(t["tokens"]) <= 2048 and re.fullmatch(
                r"[0-9a-f]{64}", t["sha"]
            )
        match(eval_totals(chunk), pt)
    defs = {
        "invalid": (0, 0, 0),
        "wrong_tool": (1, 0, 0),
        "wrong_keys": (1, 1, 0),
        "wrong_values": (1, 1, 0),
        "exact": (1, 1, 1),
    }
    for r in rows:
        assert defs[r["result"]] == tuple(int(r[k]) for k in ["parsed", "tool", "hit"])
    for part in group(rows, "case").values():
        assert len({(t["target"], t["visibility"]) for t in part}) == 1
    diagnostics = read_csv("diagnostics")
    assert (
        len(diagnostics) == len(group(diagnostics, "arm", "step", "visibility")) == 36
    )
    for rec in diagnostics:
        block = [
            r
            for r in rows
            if rec["arm"] == r["arm"]
            and rec["step"] == r["step"]
            and rec["visibility"] in ("all", r["visibility"])
        ]
        assert block
        match(
            {
                "n": len(block),
                **{c: sum(t["result"] == c for t in block) for c in defs},
            },
            rec,
        )
    interval, paired = paired_eval(rows)
    match(interval, read(OUT / "interval.json"))
    vs_initial = read_csv("vs_initial")
    assert [t["arm"] for t in vs_initial] == ["verl", "yu"]
    for row in vs_initial:
        delta, _ = paired_eval(rows, initial_vs=row["arm"])
        match(delta, row)
        assert delta["both"] + delta["loss"] == int(curve[0]["hits"]) * len(SEEDS)
    by_task = read_csv("paired_tasks")
    assert len(paired) == len(by_task) == 21
    for expected, actual in zip(paired, by_task):
        match(expected, actual)
    print(
        "paired final change and interval",
        *(round(interval[k], 4) for k in ("pp", "lo", "hi")),
    )
    return rows


def main():
    manifest()
    cases = protocol()
    train_rows = train()
    eval_rows = evaluation(cases)
    pairs = read_csv("paired")
    assert len(pairs) == 4
    for expected, actual in zip(compare(train_rows, eval_rows), pairs):
        match(expected, actual)
    print(
        "P2-6 verified: 1200 steps, 115200 training responses, 10600 held-out responses"
    )


if __name__ == "__main__":
    main()
