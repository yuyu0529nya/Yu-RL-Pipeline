"""Re-score every answer, check matched orders and export compact P2 results."""

import csv
import hashlib
import json
import math
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from experiments.framework_export import digest, score
from experiments.long_report import overlap, read, records
from experiments.p2_gate import certificate
from experiments.p2_matrix import LOG, MATRIX, ROOT
from experiments.r2_inputs import make
from experiments.r2_stats import gpu, save

OUT = ROOT / "report"
STOPS = {151643, 151645}


def settings(d):
    lines = (d / "overrides.yaml").read_text().splitlines()
    return dict(
        line[2:].split("=", 1)
        for line in lines
        if line.startswith("- ") and "=" in line
    )


def native(arm, cap, d, order, bank, n):
    cfg = settings(d)
    size, micro = {"base": (3, 4), "tuned": (2, 8), "mesh": (2, 4)}[arm]
    for key, expected in {
        "data.max_response_length": cap,
        "data.max_prompt_length": 768,
        "data.train_batch_size": 24,
        "data.shuffle": "false",
        "trainer.n_gpus_per_node": 6,
        "trainer.total_training_steps": n,
        "actor_rollout_ref.actor.fsdp_config.fsdp_size": size,
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": micro,
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": micro,
        "actor_rollout_ref.actor.optim.lr": "1e-5",
        "actor_rollout_ref.rollout.n": 4,
        "actor_rollout_ref.rollout.ignore_eos": "false",
        "actor_rollout_ref.rollout.enforce_eager": "false",
        "actor_rollout_ref.rollout.gpu_memory_utilization": "0.42",
    }.items():
        assert cfg[key] == str(expected), (key, cfg[key], expected)
    assert json.loads(Path(cfg["data.train_files"]).read_text())["train"] == [
        bank[i] for i in order
    ]
    raw = records(d / "scores.jsonl")
    assert len(raw) == 96 * n
    for i, (slot, hit, text) in enumerate(raw):
        assert slot == i // 4 and hit == score(text, bank[order[slot]]["gold"])
    steps = read(d, n, raw)
    spans = []
    lines = (d / "steps.txt").read_text().splitlines()
    end = (d / "scores.jsonl").stat().st_mtime + steps[-1]["seconds"] - steps[-1]["gen"]
    for step, line in reversed(list(zip(steps, lines, strict=True))):

        def val(key, source=line):
            return float(
                re.search(re.escape(key) + r":(?:np.float64\()?([0-9.eE+-]+)", source)[
                    1
                ]
            )

        assert 0 < val("response_length/max") <= cap
        spans.append((end - step["seconds"], end))
        end -= step["seconds"]
        step.update(
            longest=int(val("response_length/max")),
            skew=val("timing_s/generation_timing/max")
            - val("timing_s/generation_timing/min"),
            canceled=0,
            pruned=0,
        )
    return steps, spans[::-1], digest(d / "scores.jsonl"), digest(d / "overrides.yaml")


def pipeline(arm, cap, d, order, bank, n, decode):
    cfg = json.loads((d / "config.json").read_text())
    assert cfg["response_limit"] == cap and cfg["steps"] == n and cfg["world"] == 6
    assert cfg["order"] == order and cfg["seed"] == 271000 and cfg["mode"] == "pool"
    assert all(
        cfg[k]
        for k in [
            "graphs",
            "ordered",
            "gemv",
            "single_split",
            "logs",
            "share_mlp",
            "native_dense",
        ]
    )
    assert not any(
        cfg.get(k)
        for k in [
            "batch_rng",
            "adaptive",
            "corrected",
            "engine_rng",
            "lock_design",
            "replay",
        ]
    )
    assert cfg["cancel_uniform"] == (arm in ("gate", "rank", "safe", "both"))
    assert cfg.get("rank_only", False) == (arm in ("safe", "rank"))
    assert cfg.get("drain_first", False) == (arm in ("safe", "both", "drain"))
    assert cfg["initial"] == digest(Path("long/adapter/adapter_model.safetensors"))
    assert cfg["inputs"] == digest(Path("results/long/rows.json"))
    for bound in ("start", "end"):
        views = json.loads((d / f"shared_{bound}.json").read_text())
        assert len(views) == 6 and {r["gpu"] for r in views} == set(
            os.environ["P2_GPUS"].split(",")
        )
        assert all(r["views"] == 84 and r["shared_bytes"] == 11406409728 for r in views)
    raw = records(d / "steps.jsonl")
    assert len(raw) == n and len({r["weights"] for r in raw}) == n
    steps = []
    spans = []
    for i, r in enumerate(raw):
        assert r["step"] == i + 1 and len(r["samples"]) == 24
        assert math.isclose(
            r["seconds"],
            sum(r[k] for k in ("gen", "tail", "reduce", "publish")),
            abs_tol=1e-6,
        )
        mixed = []
        hits = 0
        lengths = []
        canceled = r.get("canceled", {})
        assert not canceled or cfg["cancel_uniform"]
        for j, (idx, hs, ys, t) in enumerate(r["samples"]):
            assert (
                len(hs) == len(ys) == 4
                and idx == order[24 * i + j]
                and 0 <= t <= r["gen"]
            )
            if 0 < sum(hs) < 4:
                mixed.append(j)
            hits += sum(hs)
            cut = canceled.get(str(j), [])
            assert not cut or (len(set(hs)) == 1 and set(cut) <= set(range(4)))
            for k, (h, y) in enumerate(zip(hs, ys, strict=True)):
                assert 0 < len(y) <= cap and not STOPS.intersection(y[:-1])
                lengths.append(len(y))
                gold = bank[idx]["gold"]
                text = decode(y)
                if k in cut:
                    assert certificate(text, gold) == h
                else:
                    assert len(y) == cap or y[-1] in STOPS
                assert score(text, gold) == h
        assert sorted(j for j, _ in r["routes"]) == mixed
        assert sum(x[2] for x in r["backwards"]) == len(mixed)
        assert math.isfinite(r["grad"]) and (r["grad"] > 0 or not mixed)
        assert len(r["generations"]) == 6
        lens = [b - a for a, b in r["generations"]]
        spans.append((r["epoch_end"] - r["seconds"], r["epoch_end"]))
        steps.append(
            {
                "arm": d.name,
                "step": i + 1,
                "hits": hits,
                "mixed": len(mixed),
                "old": 0.0,
                "publish": r["publish"],
                "overlap": overlap(r["generations"], [v[:3] for v in r["backwards"]]),
                "seconds": r["seconds"],
                "tokens": sum(lengths),
                "capped": lengths.count(cap),
                "gen": r["gen"],
                "train": r["tail"] + r["reduce"],
                "grad": r["grad"],
                "longest": max(lengths),
                "skew": max(lens) - min(lens),
                "canceled": sum(map(len, canceled.values())),
                "pruned": len(canceled),
            }
        )
    return steps, spans, digest(d / "steps.jsonl"), digest(d / "config.json")


def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def summarize(arm, cap, steps, peak, busy, wall):
    n = len(steps)

    def total(key):
        return sum(r[key] for r in steps)

    s = total("seconds")
    ts = total("tokens")
    return {
        "name": steps[0]["arm"],
        "method": arm,
        "cap": cap,
        "steps": n,
        "s_step": s / n,
        "p95": p95([r["seconds"] for r in steps]),
        "tokens_s": ts / s,
        "mixed_s": total("mixed") / s,
        "mixed_pct": 100 * total("mixed") / (n * 24),
        "mixed": total("mixed"),
        "hits": total("hits"),
        "gen": total("gen") / n,
        "gen_pct": 100 * total("gen") / s,
        "skew": total("skew") / n,
        "old": total("old") / n,
        "update_or_tail": total("train") / n,
        "publish": total("publish") / n,
        "overlap": total("overlap") / n,
        "tokens": ts,
        "avg_len": ts / (96 * n),
        "at_limit": total("capped"),
        "at_limit_pct": 100 * total("capped") / (n * 96),
        "maxed_steps": sum(r["longest"] == cap for r in steps),
        "canceled": total("canceled"),
        "pruned": total("pruned"),
        "seconds": s,
        "gpu_h": s / 600,
        "peak_gib": peak,
        "busy": busy,
        "monitored_s": wall,
    }


def run(arm, cap, bank, decode, n=24, name=None):
    name = name or f"{arm}_{cap}"
    d = ROOT / name
    assert (LOG / (name + ".exit")).read_text().strip() == "0"
    order = make(n, 271000)
    if arm in ("base", "tuned", "mesh"):
        steps, spans, trace, cfg = native(arm, cap, d, order, bank, n)
    else:
        steps, spans, trace, cfg = pipeline(arm, cap, d, order, bank, n, decode)
    peak, busy = gpu(d, spans)
    with (d / "gpu.csv").open() as f:
        rows = [r for r in csv.reader(f) if len(r) == 5]

    def stamp(row):
        return (
            datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f")
            .replace(tzinfo=timezone.utc)
            .timestamp()
        )

    wall = stamp(rows[-1]) - stamp(rows[0])
    evidence = {
        "arm": name,
        "trace": trace,
        "config": cfg,
        "order": hashlib.sha256(json.dumps(order).encode()).hexdigest(),
        "monitor": digest(d / "gpu.csv"),
    }
    return summarize(arm, cap, steps, peak, busy, wall), steps, evidence


def main():
    from tokenizers import Tokenizer

    protocol = json.loads((OUT / "protocol.json").read_text())
    os.environ["P2_GPUS"] = protocol["gpu_ids"]
    assert make(24, 271000) == protocol["order"]
    for path, sha in protocol["hashes"].items():
        assert digest(Path(path)) == sha, path
    bank = json.loads(Path("results/long/rows.json").read_text())["train"]
    tokenizer = Tokenizer.from_file(os.environ["MODEL"] + "/tokenizer.json")
    summary = []
    details = []
    hashes = []
    jobs = MATRIX.copy()
    if (LOG / "mesh_2048.exit").exists() or "mesh" in sys.argv:
        jobs[jobs.index(("tuned", 2048))] = ("mesh", 2048)
        monitor = ROOT / "tuned_2048/gpu.csv"
        if (LOG / "tuned_2048.exit").exists():
            assert (LOG / "tuned_2048.exit").read_text().strip() != "0"
            assert "free VRAM below 5500 MiB" in (LOG / "tuned_2048.log").read_text()
            with monitor.open() as f:
                peak = max(int(row[3]) for row in csv.reader(f) if len(row) == 5)
            save(
                OUT / "incomplete.csv",
                [
                    {
                        "method": "tuned",
                        "cap": 2048,
                        "guard_mib": 5500,
                        "peak_mib": peak,
                        "steps": len(
                            re.findall(
                                r"step:[0-9]+ - .*training/global_step:",
                                (ROOT / "tuned_2048/console.log").read_text(),
                            )
                        ),
                        "monitor": digest(monitor),
                        "log": digest(LOG / "tuned_2048.log"),
                        "replacement": "mesh_2048",
                        "script_sha": digest(Path("experiments/p2_mesh.sh")),
                    }
                ],
            )
    if "gate" in sys.argv:
        jobs += [("gate", 1024)]
    for arm, cap in jobs:
        if "partial" in sys.argv and not (LOG / f"{arm}_{cap}.exit").exists():
            continue
        r, ss, proof = run(arm, cap, bank, tokenizer.decode)
        summary.append(r)
        details.extend(ss)
        hashes.append(proof)
        print(
            r["name"],
            *[
                round(r[k], 4)
                for k in (
                    "s_step",
                    "p95",
                    "tokens_s",
                    "mixed_s",
                    "gen",
                    "peak_gib",
                    "avg_len",
                    "at_limit_pct",
                )
            ],
            flush=True,
        )
    assert len({h["order"] for h in hashes}) == 1
    for file, data in (("training", summary), ("steps", details), ("hashes", hashes)):
        save(OUT / (file + ".csv"), data)
    pairs = []
    for x in summary:
        for y in summary:
            if (x["method"], y["method"]) not in (
                ("base", "yu"),
                ("tuned", "yu"),
                ("mesh", "yu"),
                ("yu", "gate"),
            ) or x["cap"] != y["cap"]:
                continue
            pairs.append(
                {
                    "cap": x["cap"],
                    "control": x["method"],
                    "candidate": y["method"],
                    "throughput_ratio": y["tokens_s"] / x["tokens_s"],
                    "step_speedup": x["seconds"] / y["seconds"],
                    "effective_ratio": y["mixed_s"] / x["mixed_s"],
                    "p95_ratio": y["p95"] / x["p95"],
                    "peak_delta": y["peak_gib"] - x["peak_gib"],
                }
            )
    if pairs:
        save(OUT / "paired.csv", pairs)


if __name__ == "__main__":
    main()
