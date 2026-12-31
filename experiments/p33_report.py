"""Replay synchronized collectives, kernel probes and exact gradient checks."""

from collections import defaultdict
from statistics import mean, median

from experiments.p32_report import by, hashed
from experiments.p34_decode import MODES
from experiments.p211_data import rows


def collectives(root):
    stages = rows("stages", root)
    assert len(stages) == 24 and all(
        r["elements"] == "2523136" and r["equal"] == "1" for r in stages
    )
    samples = rows("collective", root)
    assert len(samples) == 192
    records = []
    for step, items in by(samples, "step").items():
        calls = defaultdict(list)
        for trial in by(items, "trial").values():
            assert {r["rank"] for r in trial} == set("012345") and len(trial) == 6
            mode = trial[0]["mode"]
            assert all(t["mode"] == mode for t in trial)
            calls[mode].append(max(float(t["ms"]) for t in trial))
        assert len(calls["dense"]) == len(calls["gather"]) == 4
        active = [t for t in stages if t["step"] == step]
        n = sum(int(t["local"]) for t in active)
        height = max(int(t["local"]) for t in active)
        assert len(active) == 6 and all(
            int(t["groups"]) == n and int(t["height"]) == height for t in active
        )
        a, b = map(mean, (calls["dense"], calls["gather"]))
        records.append(
            {
                "step": step,
                "groups": n,
                "height": height,
                "dense_ms": a,
                "gather_ms": b,
                "reduction": 1 - b / a,
                "update_ms": max(float(t["update_ms"]) for t in active),
                "load_ms": max(float(t["load_ms"]) for t in active),
                "dense_input_bytes": 4 * n * (2523136 + 1),
                "gather_input_bytes": 4 * (height * 2523136 + 24),
            }
        )
    assert len(records) == 4
    table = rows("nsys", root)
    back = [r for r in table if r["phase"] == "backward"]
    assert sum(int(t["kernels"]) for t in back if t["category"].startswith("nccl")) == 0
    assert {int(r["ranges"]) for r in back} == {int(records[1]["groups"])}
    return records


def operator(root, kind):
    data = rows(kind, root)
    modes = range(6)
    times = 8 if kind == "vocabulary" else 12
    if kind == "vocabulary":
        blocks = by(data, "m")
        assert set(map(int, blocks)) == set(range(1, 17))
    else:
        blocks = {"16": data}
    result = []
    for m, items in blocks.items():
        for mode in modes:
            chosen = [r for r in items if int(r["impl"]) == mode]
            if kind == "vocabulary":
                assert {r["rank"] for r in chosen} == set("012345") and len(chosen) == 6
            else:
                assert {int(r["layer"]) for r in chosen} == set(range(1, 28)) and len(
                    chosen
                ) == 27
            us = [float(r[f"us{i}"]) for r in chosen for i in range(times)]
            mismatch = sum(int(r["mismatch"]) for r in chosen)
            tested = sum(int(r["elements"]) for r in chosen)
            if kind == "vocabulary" and MODES.get(int(m), 0) == mode:
                assert mismatch == 0
            result.append(
                {
                    "op": kind,
                    "m": m,
                    "mode": mode,
                    "mismatch": mismatch,
                    "elements": tested,
                    "samples": len(us),
                    "median_us": median(us),
                }
            )
    return result


def gradients(root):
    result = []
    for source, items in by(rows("gradients", root), "source").items():
        grouped = by(items, "mode")
        oracle = {(r["step"], r["slot"]): r for r in grouped["dense"]}
        assert len(oracle) == (477 if source.startswith("replay") else 12)
        for key, records in grouped.items():
            assert len(records) == len(oracle) and {
                (r["step"], r["slot"]) for r in records
            } == set(oracle)
            for row in records:
                ref = oracle[row["step"], row["slot"]]
                assert ref["adapter"] == row["adapter"] and hashed(row["grad_sha"])
                assert (ref["grad_sha"] == row["grad_sha"]) == (
                    int(row["mismatch"]) == 0
                )
            result.append(
                {
                    "source": source,
                    "mode": key,
                    "groups": len(records),
                    "mismatch": sum(int(r["mismatch"]) > 0 for r in records),
                    "elements": 2523136 * len(records),
                    "changed": sum(int(r["mismatch"]) for r in records),
                    "seconds": mean(float(r["seconds"]) for r in records),
                    "peak_gib": max(int(r["peak"]) for r in records) / 1024**3,
                }
            )
    return result


def diagnostics(root):
    return {
        "communication": collectives(root),
        "projections": operator(root, "vocabulary") + operator(root, "gate"),
        "gradient_summary": gradients(root),
    }
