"""Offline checks on P2 telemetry. Run from the project root with Python 3.9+."""

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path("results/p2/report")


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def by(rows, field):
    result = defaultdict(list)
    for r in rows:
        result[r[field]].append(r)
    return result


def near(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1e-8, abs_tol=1e-9), (a, b)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_steps(prefix=""):
    table = {r["name"]: r for r in read(prefix + "training")}
    data = by(read(prefix + "steps"), "arm")
    evidence = {r["arm"]: r for r in read(prefix + "hashes")}
    order = json.loads((OUT / "protocol.json").read_text())["order"]
    assert Counter(order) == Counter(list(range(192)) * 3)
    expected = hashlib.sha256(json.dumps(order).encode()).hexdigest()
    assert set(data) == set(table) == set(evidence)
    for name, rows in data.items():
        s = table[name]
        assert [int(r["step"]) for r in rows] == list(range(1, 25))
        assert evidence[name]["order"] == expected
        cap = int(s["cap"])
        elapsed = [float(x["seconds"]) for x in rows]
        for r in rows:
            assert 0 < int(r["longest"]) <= cap and 0 <= int(r["mixed"]) <= 24
            assert 0 < int(r["tokens"]) <= cap * 96 and int(r["hits"]) <= 96
            assert float(r["seconds"]) >= float(r["gen"]) > 0
            assert math.isfinite(float(r["grad"]))

        def total(k, source=rows):
            return sum(float(r[k]) for r in source)

        near(sum(elapsed), s["seconds"])
        near(sum(elapsed) / 600, s["gpu_h"])
        near(total("gen") / 24, s["gen"])
        near(total("seconds") / 24, s["s_step"])
        near(sorted(elapsed)[22], s["p95"])
        near(total("capped"), s["at_limit"])
        near(total("tokens") / 2304, s["avg_len"])
        near(sum(int(r["longest"]) == cap for r in rows), s["maxed_steps"])
        for k in ["tokens", "hits", "canceled", "pruned", "mixed"]:
            near(total(k), s[k])
        for k in ["tokens", "mixed"]:
            near(total(k) / sum(elapsed), s[k + "_s"])
    return table


def matrix():
    table = check_steps()
    protocol = json.loads((OUT / "protocol.json").read_text())
    for f, sha in protocol["hashes"].items():
        if f.startswith("experiments/"):
            assert digest(Path(f)) == sha
    if (OUT / "incomplete.csv").exists():
        for trial in read("incomplete"):
            assert digest(Path("experiments/p2_mesh.sh")) == trial["script_sha"]
            assert trial["replacement"] in table
            assert f"{trial['method']}_{trial['cap']}" not in table
    assert len(table) == 12
    assert set(table) == {
        f"{arm}_{cap}"
        for cap in [256, 512, 1024, 2048]
        for arm in (
            "base",
            "yu",
            "mesh" if cap == 2048 and "mesh_2048" in table else "tuned",
        )
    }
    pairs = read("paired")
    assert len(pairs) == 8
    for r in pairs:
        cap = r["cap"]
        a, b = [table[r[k] + "_" + cap] for k in ("control", "candidate")]
        near(float(b["tokens_s"]) / float(a["tokens_s"]), r["throughput_ratio"])
        near(float(b["mixed_s"]) / float(a["mixed_s"]), r["effective_ratio"])
        near(float(a["seconds"]) / float(b["seconds"]), r["step_speedup"])
    source = {(r["arm"], r["step"]): r for r in read("steps")}
    shadow = read("shadow")
    assert len(shadow) == 4 * 24
    for r in shadow:
        v = source[r["arm"], r["step"]]
        for key in ["mixed", "tokens", "longest"]:
            assert r[key] == v[key]
        assert int(r["remaining_longest"]) <= int(r["longest"])
        assert 0 < int(r["kept"]) <= int(r["tokens"])
        assert int(r["pruned"]) + int(r["mixed"]) <= 24
    print("12 runs, 288 steps, 27648 answers and 8 matched comparisons")


def schedule():
    table = check_steps("sched_")
    config = json.loads((OUT / "scheduler.json").read_text())
    jobs = config["jobs"].copy()
    revision = OUT / "scheduler_revision.json"
    if (OUT / "validation.json").exists():
        from experiments.p2_revision import VALIDATION

        extra = json.loads((OUT / "validation.json").read_text())
        assert revision.exists() and extra["job"] == VALIDATION
        assert extra["reference"] == "yu_1024" and extra["gate"] == digest(
            Path("experiments/p2_gate.py")
        )
        jobs.append(VALIDATION)
    assert set(table) == {"yu_1024", "yu_2048", *[j[2] for j in jobs]}
    for file, sha in config["code"].items():
        if file == "p2_gate.py" and revision.exists():
            from experiments.p2_revision import check_revision

            check_revision(sha, json.loads(revision.read_text()))
        else:
            assert digest(Path("experiments") / file) == sha, file
    timeline = by(read("timeline"), "name")
    diag = {r["name"]: r for r in read("diagnostics")}
    assert set(diag) == set(timeline) == set(table)
    order = json.loads((OUT / "protocol.json").read_text())["order"]
    steps = {(r["arm"], r["step"]): r for r in read("sched_steps")}
    for row in read("steps"):
        if row["arm"] in table:
            assert steps[row["arm"], row["step"]] == row
    for name, s in table.items():
        rows = timeline[name]
        active = [r for r in rows if r["work"] == "backward"]
        metrics = diag[name]
        near(len(active), metrics["backwards"])
        near(len(active), s["mixed"])
        near(sum(float(r["same_gpu_s"]) for r in active), metrics["same_gpu_s"])
        near(
            sum(float(r["same_gpu_s"]) > 0 for r in active),
            metrics["overlapped_backwards"],
        )
        near(
            sum(float(r["end"]) - float(r["start"]) for r in active),
            float(metrics["mean_backward_s"]) * len(active),
        )
        near(
            float(metrics["useful_tokens"]) / float(s["seconds"]),
            metrics["useful_tokens_s"],
        )
        assert len(rows) == 144 + int(s["mixed"])
        assert set(by(rows, "step")) == {str(k) for k in range(1, 25)}
        for i, stage in by(rows, "step").items():
            assert len(stage) == 6 + int(steps[name, i]["mixed"])
            assert all(
                0
                <= float(t["start"])
                <= float(t["end"])
                <= float(steps[name, i]["seconds"])
                for t in stage
            )
            gen = {
                r["device"]: (float(r["start"]), float(r["end"]))
                for r in stage
                if r["work"] == "decode"
            }
            assert len(gen) == 6
            for r in stage:
                if r["work"] == "decode":
                    continue
                a, b = gen[r["device"]]
                common = max(0.0, min(b, float(r["end"])) - max(a, float(r["start"])))
                near(common, r["same_gpu_s"])
                if s["method"] in ("drain", "safe"):
                    assert common == 0
    traces = by(read("sched_checks"), "candidate")
    answers = by(read("answers"), "candidate")
    endpoints = {(r["name"], r["step"]): r for r in read("endpoints")}
    assert set(endpoints) == set(steps)
    pairs = read("sched_pairs")
    assert len(pairs) == len(jobs) == len(answers)
    assert {r["candidate"] for r in pairs} == {j[2] for j in jobs}
    for pair in pairs:
        ref, name = pair["reference"], pair["candidate"]
        a, b = table[ref], table[name]
        near(float(b["mixed_s"]) / float(a["mixed_s"]), pair["mixed_ratio"])
        near(float(b["p95"]) / float(a["p95"]), pair["p95_ratio"])
        near(float(b["seconds"]) / float(a["seconds"]), pair["step_ratio"])
        near((float(a["seconds"]) - float(b["seconds"])) / 24, pair["mean_saved_s"])
        near(int(a["tokens"]) - int(b["tokens"]), pair["tokens_saved"])
        rows = answers[name]
        assert (
            len(rows)
            == len({(r["step"], r["slot"], r["branch"]) for r in rows})
            == 2304
        )
        near(sum(int(r["before_len"]) for r in rows), a["tokens"])
        near(sum(int(r["after_len"]) for r in rows), b["tokens"])
        near(sum(int(r["canceled"]) for r in rows), b["canceled"])
        assert all(r["canceled"] == "0" or r["after_active"] == "0" for r in rows)
        for side, run in (("before", a), ("after", b)):
            near(
                sum(int(r[side + "_len"]) for r in rows if int(r[side + "_active"])),
                diag[run["name"]]["useful_tokens"],
            )
            near(sum(int(r[side + "_hit"]) for r in rows), run["hits"])
            near(sum(int(r[side + "_active"]) for r in rows), 4 * int(run["mixed"]))
        mismatches = [r for r in rows if r["ref_sha"] != r["trial_sha"]]
        near(len(mismatches), int(pair["uncut_diff"]) + int(pair["prefix_diff"]))
        near(sum(r["before_hit"] != r["after_hit"] for r in rows), pair["reward_diff"])
        for row in rows:
            pos = (int(row["step"]) - 1) * 24 + int(row["slot"])
            assert 0 <= int(row["slot"]) < 24 and 0 <= int(row["branch"]) < 4
            assert int(row["prompt"]) == order[pos]
            assert row["reference"] == ref
            offset = int(row["first_diff"])
            assert (offset == 0) == (row["ref_sha"] == row["trial_sha"])
            assert 0 <= offset <= min(int(row["before_len"]), int(row["after_len"])) + 1
        detail = traces[name]
        assert len(detail) == 24
        near(
            sum(float(r["before_s"]) > float(r["after_s"]) for r in detail),
            pair["faster_steps"],
        )
        per_step = by(rows, "step")
        for r in detail:
            idx = r["step"]
            chunk = per_step[idx]
            assert len(chunk) == 96
            u, v = steps[ref, idx], steps[name, idx]
            near(r["before_s"], u["seconds"])
            near(r["after_s"], v["seconds"])
            near(u["grad"] != v["grad"], r["grad_norm_diff"])
            for side, step in [("before", u), ("after", v)]:
                for key, field in [("len", "tokens"), ("hit", "hits")]:
                    near(sum(int(t[side + "_" + key]) for t in chunk), step[field])
                for g in by(chunk, "slot").values():
                    active = 0 < sum(int(t[side + "_hit"]) for t in g) < 4
                    assert all(int(t[side + "_active"]) == active for t in g)
            diff = [t for t in chunk if t["ref_sha"] != t["trial_sha"]]
            near(sum(t["canceled"] == "0" for t in diff), r["uncut_diff"])
            affected = [
                t
                for t in chunk
                if t["before_active"] == "1" or t["after_active"] == "1"
            ]
            near(
                sum(
                    t["ref_sha"] != t["trial_sha"] or t["before_len"] != t["after_len"]
                    for t in affected
                ),
                r["active_diff"],
            )
            near(sum(t["canceled"] == "1" for t in diff), r["prefix_diff"])
            near(
                sum(t["before_hit"] != t["after_hit"] for t in chunk), r["reward_diff"]
            )
            near(sum(int(t["canceled"]) for t in chunk), v["canceled"])
            near(
                sum(
                    int(t["before_len"]) - int(t["after_len"])
                    for t in chunk
                    if t["canceled"] == "1"
                ),
                r["skipped"],
            )
            if int(pair["identical"]):
                assert endpoints[ref, idx]["adapter"] == endpoints[name, idx]["adapter"]
                assert all(
                    t["before_active"] == "0" or t["canceled"] == "0" for t in chunk
                )
                assert all(int(t["after_len"]) <= int(t["before_len"]) for t in chunk)
            for key, who in (("before_sha", ref), ("after_sha", name)):
                assert r[key] == endpoints[who, r["step"]]["weights"]
            assert (r["before_sha"] == r["after_sha"]) == (r["weight_diff"] == "0")
        for k in pair:
            if k.endswith("_diff"):
                near(sum(int(r[k]) for r in detail), pair[k])
        equal = all(int(v) == 0 for k, v in pair.items() if k.endswith("_diff"))
        assert equal == bool(int(pair["identical"]))
        passed = (
            equal
            and float(pair["mixed_ratio"]) >= 1.15
            and float(pair["p95_ratio"]) <= 0.90
        )
        assert passed == bool(int(pair["passed"]))
    print(
        "Scheduler checks",
        len(pairs),
        "pairs,",
        len(endpoints),
        "checkpoint records,",
        sum(map(len, answers.values())),
        "answer comparisons",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    manifest = (OUT / "checks.sha256").read_text().splitlines()
    assert {line.split()[1] for line in manifest} == {
        p.name for p in OUT.iterdir() if p.suffix in (".csv", ".json", ".svg")
    }
    for line in manifest:
        sha, file = line.split()
        assert digest(OUT / file) == sha, file
    matrix()
    schedule()
