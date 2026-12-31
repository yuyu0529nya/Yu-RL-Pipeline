"""Audit the 7B rollout, workload and optimizer outcomes using the Python standard library."""

import hashlib
import json
import math
import statistics as st
import sys
from pathlib import Path

from experiments.six_report import gpu_busy, read_run, read_traces, write

BASE = ("verl4", "selected", "padded", "packed", "fast", "bucket")
SORTED = ("verl-bucket4", "trie-ckpt", "trie", "verl-fast1", "slime-bucket1")


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def examples(out):
    folder = out / "calls"
    inputs = folder / "requests.json"
    files = sorted(folder.glob("rank*.json"))
    assert len(files) == 6
    hashes = [hash_file(f) for f in [inputs, *files]]
    data = json.loads(inputs.read_text())
    train, valid = data["train"], data["valid"]
    assert len(train) == 576 and len(valid) == 96
    assert not ({r["task"] for r in train} & {r["task"] for r in valid})
    assert len({tuple(x["x"]) for x in train + valid}) == 672
    runs = [json.loads(p.read_text()) for p in files]
    assert {int(r["gpu"]) for r in runs} == {0, 1, 3, 4, 5, 7}
    samples = [g for r in runs for g in r["samples"]]
    assert sorted(g["idx"] for g in samples) == list(range(576))
    selected = {}
    sizes = []
    for g in samples:
        y, lp, score = g["y"], g["old"], g["scores"]
        assert len(y) == len(lp) == len(score) == 4
        for a, b, s in zip(y, lp, score):
            assert 0 < len(a) == len(b) <= 128 and all(
                math.isfinite(v) and v <= 0.0001 for v in b
            )
            assert len(s) == 3 and set(s) <= {0, 1} and s[2] <= s[1]
        lengths = list(map(len, y))
        sizes.extend(lengths)
        if 0 < sum(s[-1] for s in score) < 4:
            i = g["idx"]
            p = len(train[i]["x"])
            # Count each distinct prefix just before a predicted token, including the root.
            states = {tuple(a[:j]) for a in y for j in range(len(a))}
            selected[i] = {
                "id": i,
                "prefix": p,
                "lengths": lengths,
                "tokens": sum(lengths),
                "dense": 4 * (p + max(lengths)),
                "padded": p + 4 * (max(lengths) - 1),
                "packed": p + sum(lengths) - 4,
                "packed_logits": 1 + sum(lengths) - 4,
                "trie": p + len(states) - 1,
                "unique_logits": len(states),
            }
    start = min(r["start"] for r in runs)
    end = max(r["end"] for r in runs)
    seconds = end - start
    traces = read_traces(folder)
    devices = [int(r["gpu"]) for r in runs]
    keep = (len(selected) // 6) * 6
    groups = {i: selected[i] for i in sorted(selected)[:keep]}
    lens = [n for g in groups.values() for n in g["lengths"]]
    details = {
        "generation_s": seconds,
        "generation_tokens": sum(sizes),
        "generation_tps": sum(sizes) / seconds,
        "generation_busy_pct": gpu_busy(traces, devices, start, end),
        "generation_device_peak_mib": max(
            mem for gpu in devices for t, _, mem in traces[gpu] if start <= t < end
        ),
        "mixed_per_s": len(selected) / seconds,
        "used_token_fraction": sum(lens) / sum(sizes),
        "generated": len(sizes),
        "at_cap": sizes.count(128),
        "scores": [sum(s[k] for g in samples for s in g["scores"]) for k in range(3)],
        "available_mixed": len(selected),
        "used": keep,
        "n_tasks": len({train[i]["task"] for i in groups}),
        "variable_groups": sum(len(set(g["lengths"])) > 1 for g in groups.values()),
        "tokens_per_pass": sum(lens),
        "cap_in_training": lens.count(128),
        "shortest": min(lens),
        "longest": max(lens),
        "median": st.median(lens),
        "mean": st.mean(lens),
        "positions": {
            k: sum(g[k] for g in groups.values())
            for k in [
                "prefix",
                "dense",
                "padded",
                "packed",
                "packed_logits",
                "trie",
                "unique_logits",
            ]
        },
        "hashes": hashes,
    }
    return details, groups


def validation(rows, key):
    values = sorted(y for r in rows for y in r[key])
    assert [r[0] for r in values] == list(range(96))
    n = sum(row[1] for row in values)
    return {
        "n": n,
        "correct": sum(x[2] for x in values),
        "nll": sum(x[3] for x in values) / n,
    }


def analyze(out, parts=("update", "compare")):
    meta, groups = examples(out)
    ref = {}
    records = []
    cosines = []
    for part in parts:
        by_run, traces = read_run(out / part)
        wanted = BASE if part == "update" else SORTED
        assert set(by_run) == {(r, a) for a in wanted for r in range(3)}
        for (rep, arm), rows in by_run.items():
            assert len(rows) == 6 and [r["rank"] for r in rows] == list(range(6))
            assert [r["gpu"] for r in rows] == [0, 1, 3, 4, 5, 7]
            assert len({r["delta_sha"] for r in rows}) == 1
            assert all(r["norm"] > 0 and r["n_params"] == 2523136 for r in rows)
            assert all(
                r["tape"] == meta["hashes"]
                and r["init_sha"] == ref.setdefault("init", r["init_sha"])
                for r in rows
            )
            assert all(
                r["tokens"] == sum(groups[i]["tokens"] for i in r["ids"]) for r in rows
            )
            assert all(
                len(r["ids"]) == len(groups) // 6 == len(r["step_ends"]) for r in rows
            )
            layout = [r["ids"] for r in rows]
            assert sorted(i for line in layout for i in line) == sorted(groups)
            mode = "bucket" if arm in (*SORTED, "bucket") else "shuffle"
            assert ref.setdefault((mode, rep), layout) == layout, (arm, rep)
            for r in rows:
                assert r["checkpoint"] == (
                    arm not in ("fast", "bucket", "trie", "verl-fast1")
                )
            before = validation(rows, "before")
            after = validation(rows, "after")
            assert before == ref.setdefault("before", before)
            assert before["n"] == after["n"]
            start = min(r["start"] for r in rows)
            end = max(r["end"] for r in rows)
            bounds = [start] + [
                max(step) for step in zip(*(r["step_ends"] for r in rows))
            ]
            steps = [1000 * (t - bounds[i]) for i, t in enumerate(bounds[1:])]
            assert min(steps) > 0
            positions = sum(
                max(groups[i]["packed"] for i in step) for step in zip(*layout)
            )
            log = {
                "arm": arm,
                "rep": rep,
                "order": mode,
                "seconds": end - start,
                "gpu_s": 6 * (end - start),
                "peak_mib": max(v["peak_mib"] for v in rows),
                "busy_pct": gpu_busy(traces, [0, 1, 3, 4, 5, 7], start, end),
                "tokens": meta["tokens_per_pass"],
                "tps": meta["tokens_per_pass"] / (end - start),
                "steps_ms": steps,
                "sum_slowest_positions": positions,
                "after_nll": after["nll"],
                "correct": after["correct"],
                "n": after["n"],
            }
            records.append(log)
            for k, c in rows[0]["cos"].items():
                if k != arm:
                    cosines.append([rep, k, arm, c])
    summary = []
    for arm in (*BASE, *SORTED):
        runs = sorted((v for v in records if v["arm"] == arm), key=lambda x: x["rep"])
        if not runs:
            continue
        assert len(runs) == 3

        def avg(k, runs=runs):
            return st.mean(r[k] for r in runs)

        steps = sorted(s for r in runs for s in r["steps_ms"])
        summary.append(
            {
                "arm": arm,
                "order": runs[0]["order"],
                "seconds": avg("seconds"),
                "gpu_s": avg("gpu_s"),
                "tps": meta["tokens_per_pass"] / avg("seconds"),
                "p95_step_ms": steps[math.ceil(len(steps) * 0.95) - 1],
                "peak_mib": max(r["peak_mib"] for r in runs),
                "busy_pct": avg("busy_pct"),
                "max_positions_sum": avg("sum_slowest_positions"),
                "nll": avg("after_nll"),
                "accuracy_pct": 100 * avg("correct") / runs[0]["n"],
            }
        )
    meta.update(before=ref["before"], cosines=cosines)
    return meta, groups, records, summary


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    meta, groups, records, summary = analyze(folder)
    for name, rows in (
        ("groups", list(groups.values())),
        ("runs", records),
        ("summary", summary),
    ):
        write(folder / f"{name}.csv", rows)
    (folder / "audit.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(len(records), "six-GPU runs verified")
