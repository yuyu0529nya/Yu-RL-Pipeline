"""Matched 24-update jobs. All speeds are ratios of measured totals."""

import csv
import json
import math
import statistics
import sys

from experiments.framework_export import digest, root
from experiments.framework_plan import create
from experiments.long_report import gpu, overlap, read, records, summary


def save(name, rows):
    with (root / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(
            {k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()}
            for r in rows
        )


def yu_steps(folder, samples, order):
    cfg = json.loads((folder / "config.json").read_text())
    assert cfg["order"] == order and cfg["engine_rng"] and cfg["mode"] == "pool"
    assert (
        cfg["graphs"]
        and cfg["logs"]
        and cfg["gpu_fraction"] == 0.42
        and cfg["world"] == 6
    )
    assert not (cfg["adaptive"] or cfg["paired"])
    assert cfg["initial"] == (root.parent / "long/inputs.sha256").read_text().split()[2]
    raw = records(folder / "steps.jsonl")
    assert len(raw) == len({r["weights"] for r in raw}) == 24
    steps = []
    for k, r in enumerate(raw):
        assert r["step"] == k + 1
        assert math.isclose(
            sum(r[key] for key in ("gen", "tail", "reduce", "publish")),
            r["seconds"],
            abs_tol=1e-6,
        )
        assert len(r["samples"]) == 24
        mixed = []
        lengths = []
        for j, (idx, hits, seqs, stamp) in enumerate(r["samples"]):
            slot = k * 24 + j
            assert idx == order[slot] and len(hits) == len(seqs) == 4
            assert 0 <= stamp <= r["gen"]
            for b, (hit, seq) in enumerate(zip(hits, seqs)):
                assert [slot, hit, len(seq)] == samples[slot * 4 + b][:3]
                lengths.append(len(seq))
            if 0 < sum(hits) < 4:
                mixed.append(j)
        assert sorted(i for i, dest in r["routes"]) == mixed
        bw = r["backwards"]
        assert len(r["generations"]) == 6 and {rank for a, b, n, rank in bw} == set(
            range(6)
        )
        for rank in range(6):
            assert sum(n for a, b, n, dest in bw if dest == rank) == sum(
                rank == dest for _, dest in r["routes"]
            )
        assert math.isfinite(r["grad"]) and (r["grad"] > 0 or not mixed)
        steps.append(
            {
                "arm": folder.name,
                "step": k + 1,
                "hits": sum(x[1] for x in samples[k * 96 : (k + 1) * 96]),
                "mixed": len(mixed),
                "old": 0.0,
                "publish": r["publish"],
                "overlap": overlap(r["generations"], [v[:3] for v in bw]),
                "seconds": r["seconds"],
                "tokens": sum(lengths),
                "capped": lengths.count(256),
                "gen": r["gen"],
                "train": r["tail"] + r["reduce"],
                "grad": r["grad"],
            }
        )
    return steps


def load(name, order):
    d = root / name
    trace = json.loads((d / "trace.json").read_text())
    assert (
        trace["adapter"] == (root.parent / "long/inputs.sha256").read_text().split()[2]
    )
    for key, file in [
        ("rows", root / "rows.json"),
        ("order", root / "order.json"),
        ("audit", d / "audit.jsonl"),
    ]:
        assert digest(file) == trace[key]
    audited = records(d / "audit.jsonl")
    assert len(audited) == trace["answers"] == 2304
    assert sum(x[1] for x in audited) == trace["hits"]
    for i, (slot, hit, n, sha, index) in enumerate(audited):
        assert (
            slot == i // 4 and order[slot] == index and hit in {0, 1} and len(sha) == 64
        )
        assert (n is None and name == "verl") or (name != "verl" and 0 < n <= 256)
    if name == "verl":
        args = set((d / "overrides.yaml").read_text().splitlines())
        for key in [
            "trainer.total_training_steps=24",
            "data.shuffle=false",
            "data.train_batch_size=24",
            "actor_rollout_ref.rollout.n=4",
            "actor_rollout_ref.rollout.enforce_eager=false",
            "actor_rollout_ref.rollout.gpu_memory_utilization=0.42",
            "trainer.n_gpus_per_node=6",
            "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4",
            "actor_rollout_ref.actor.optim.lr=1e-5",
        ]:
            assert "- " + key in args, key
        assert "yu/mixed:" not in (d / "steps.txt").read_text()
    if name == "slime":
        cfg = json.loads((d / "config.json").read_text())
        assert (
            cfg["graphs"] and cfg["gpu_fraction"] == 0.42 and cfg["num_rollout"] == 24
        )
        assert (
            cfg["micro_batch_size"] == 4
            and cfg["engine_sleep"]
            and cfg["global_batch_size"] == 96
        )
        assert (
            cfg["actor_num_gpus_per_node"] == 6
            and cfg["n_samples_per_prompt"] == 4
            and cfg["lr"] == 1e-5
        )
        assert (d / "weights.txt").read_text().split()[1] == trace["adapter"]
    steps = yu_steps(d, audited, order) if name == "yu" else read(d, 24, audited)
    assert all(
        r["seconds"] >= r["gen"] + r["train"] + r["old"] + r["publish"] - 0.00001
        for r in steps
    )
    totals = summary(steps, *gpu(d, steps))
    totals.update(
        median_s=statistics.median(r["seconds"] for r in steps),
        gpu_hours=6 * totals["seconds"] / 3600,
        gpu_seconds_per_mixed=6 * totals["seconds"] / totals["mixed"],
    )
    return steps, totals, audited


def compare(a, b):
    left, base, x = a
    right, ours, y = b
    assert len(x) == len(y) == 2304 and all(r[4] == s[4] for r, s in zip(x, y))
    return {
        "baseline": base["arm"],
        "target": ours["arm"],
        "time_ratio": base["seconds"] / ours["seconds"],
        "time_saved_pct": 100 * (1 - ours["seconds"] / base["seconds"]),
        "tokens_ratio": ours["tokens_s"] / base["tokens_s"],
        "mixed_ratio": ours["mixed_s"] / base["mixed_s"],
        "output_tokens_pct": 100 * (ours["tokens"] / base["tokens"] - 1),
        "peak_delta_MiB": ours["job_peak_MiB"] - base["job_peak_MiB"],
        "faster_steps": sum(r["seconds"] > s["seconds"] for r, s in zip(left, right)),
        "same_text_hashes": sum(r[3] == s[3] for r, s in zip(x, y)),
        "same_rewards": sum(r[1] == s[1] for r, s in zip(x, y)),
        "first_step_same_text_hashes": sum(
            r[3] == s[3] for r, s in zip(x[:96], y[:96])
        ),
        "gen_delta_s": base["gen_s"] - ours["gen_s"],
        "other_delta_s": (base["seconds_per_step"] - base["gen_s"])
        - (ours["seconds_per_step"] - ours["gen_s"]),
    }


def main(names):
    create()
    order = json.loads((root / "order.json").read_text())
    runs = {k: load(k, order) for k in names}
    for k, (_, s, _) in runs.items():
        print(
            k,
            *(
                round(s[f], 4)
                for f in (
                    "seconds_per_step",
                    "tokens_s",
                    "mixed_s",
                    "job_peak_MiB",
                    "window_busy_pct",
                )
            ),
        )
    if set(names) == {"verl", "slime", "yu"}:
        save("steps.csv", [r for data, _, _ in runs.values() for r in data])
        save("summary.csv", [s for _, s, _ in runs.values()])
        save(
            "comparison.csv", [compare(runs[k], runs["yu"]) for k in ("verl", "slime")]
        )


if __name__ == "__main__":
    main(sys.argv[1:] or ["verl", "slime", "yu"])
