"""P1.5-1. Compare adaptive IPC and duplicated training under the same design."""

import csv
import json
import statistics as st
import sys
from datetime import datetime, timezone
from pathlib import Path

from experiments import r2_stats as stats
from experiments.p1_stats import digest, read_csv
from experiments.r2_long import SEEDS

ROOT = Path("results/p15")
LOG = Path("long/p15")
OUT = ROOT / "report"


def run(seed, variant="mix"):
    arm = f"{variant}{seed - 271000}"
    control = f"new_{seed}"
    d = ROOT / arm
    assert (LOG / f"{arm}.exit").read_text().strip() == "0"
    cfg = json.loads((d / "config.json").read_text())
    ref = json.loads((Path("results/r2") / control / "config.json").read_text())
    assert (
        cfg["share_mlp"]
        and cfg["corrected"]
        and not cfg["shared_probes"]
        and not cfg["ipc_allocator"]
    )
    if variant in ("det", "syn", "bat", "bsy"):
        assert cfg.get("batch_rng", False) == (variant in ("bat", "bsy"))
        ref["engine_rng"] = False
        ref["mode"] = "sync" if variant in ("syn", "bsy") else "pool"
        assert (
            cfg["single_split"]
            and cfg["ordered"]
            and cfg["gemv"]
            and not cfg["lock_design"]
        )
    assert all(cfg[k] == v for k, v in ref.items() if k != "out")
    with (d / "gpu.csv").open() as f:
        rows = [r for r in csv.reader(f, skipinitialspace=True) if len(r) == 5]

    def stamp(x):
        return (
            datetime.strptime(x[0], "%Y/%m/%d %H:%M:%S.%f")
            .replace(tzinfo=timezone.utc)
            .timestamp()
        )

    (LOG / f"{arm}.json").write_text(
        json.dumps({"started": stamp(rows[0]), "ended": stamp(rows[-1])})
    )
    before = stats.ROOT, stats.LOG
    try:
        stats.ROOT, stats.LOG = ROOT, LOG
        row, steps, picks = stats.metrics(arm, 200, seed, False)
    finally:
        stats.ROOT, stats.LOG = before
    monitors = {r[1].strip() for r in rows}
    assert len(monitors) == 6
    for point in ("start", "end"):
        views = json.loads((d / f"shared_{point}.json").read_text())
        assert len(views) == 6 and {v["gpu"] for v in views} == monitors
        assert all(v["views"] == 84 and v["shared_bytes"] == 11406409728 for v in views)
    raw = [r["idx"] for r in picks]
    other = read_csv(Path("results/r2/p4") / (control + "_selection.csv"))
    original = [int(r["idx"]) for r in other]
    assert raw[:192] == original[:192] == list(range(192))
    assert len(raw) == len(original) == 4800
    base = next(
        r for r in read_csv(Path("results/r2/p4/training.csv")) if r["arm"] == control
    )
    pair = {
        "seed": seed,
        "control": control,
        "candidate": arm,
        "speed": row["tokens_s"] / float(base["tokens_s"]),
        "groups_ratio": row["groups_s"] / float(base["groups_s"]),
        "effective_ratio": row["mixed_s"] / float(base["mixed_s"]),
        "peak_diff_gib": row["peak_GiB"] - float(base["peak_GiB"]),
        "same_slots": sum(x == y for x, y in zip(raw, original, strict=True)),
        "n_slots": len(raw),
        "ess_frac": row["ess"],
        "gpu_h": row["seconds"] / 600,
        "peak": row["peak_GiB"],
    }
    print(
        arm,
        [
            (k, round(row[k], 5))
            for k in ("tokens_s", "mixed_pct", "mixed_s", "weighted_tv", "peak_GiB")
        ],
        pair,
        flush=True,
    )
    hashes = {
        "arm": arm,
        "trace": digest(d / "steps.jsonl"),
        "initial": cfg["initial"],
        "inputs": cfg["inputs"],
        "config": digest(d / "config.json"),
        "vram": digest(d / "gpu.csv"),
        "final": digest(d / "v200/adapter_model.safetensors"),
    }
    return row, steps, pair, hashes, picks


def main():
    OUT.mkdir(exist_ok=True)
    if len(sys.argv) > 1:
        run(int(sys.argv[1]))
        return
    rows, steps, pairs, hashes, picks = zip(*(run(seed) for seed in SEEDS))
    for file, data in [
        ("training", rows),
        ("paired", pairs),
        ("hashes", hashes),
        ("steps", [r for s in steps for r in s]),
        ("selections", [r for s in picks for r in s]),
    ]:
        stats.save(OUT / (file + ".csv"), data)
    print(
        "means",
        {
            k: st.mean(float(r[k]) for r in rows)
            for k in (
                "tokens_s",
                "s_step",
                "gpu_pct",
                "mixed_pct",
                "mixed_s",
                "weighted_tv",
                "seconds",
            )
        },
    )
    assert (
        max(r["peak"] for r in pairs) <= 28 and min(r["speed"] for r in pairs) >= 0.95
    )
    assert (
        min(r["ess_frac"] for r in pairs) >= 0.8
        and max(r["weighted_tv"] for r in rows) <= 0.15
    )


if __name__ == "__main__":
    main()
