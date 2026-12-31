"""CPU audit on the GPU host. No task text, model weights or token IDs exported."""

import csv
import itertools
import json
import math
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime

from experiments import p211_export as previous
from experiments.p23_plan import sha
from experiments.p27_task import WIDTH, compact, digest, read, tokenizer
from experiments.p32_compact import PAD, window
from experiments.p32_plan import GPUS, LOG, OUT, ROOT, STEPS, protocol
from experiments.p32_probe import SOURCE
from experiments.p211_plan import LOG as INPUT
from experiments.p211_queue import lock_impl
from experiments.r2_stats import save


def telemetry(path, steps):
    ids = tuple(map(int, GPUS.split(",")))
    data = defaultdict(list)
    with (path / "gpu.csv").open() as f:
        for row in csv.reader(f):
            if len(row) != 5:
                continue
            ts = datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            gpu, busy, mem = map(int, row[1:4])
            assert gpu in ids and 0 <= busy <= 100
            data[gpu].append((ts, busy, mem))
    points = []
    for gpu in ids:
        samples = data[gpu]
        assert all(0 <= b[0] - a[0] < 2 for a, b in itertools.pairwise(samples))
        pos = 0

        def segment(step, part, selected, gpu=gpu):
            assert selected or part != "job"
            points.append(
                {
                    "gpu": gpu,
                    "step": step,
                    "phase": part,
                    "samples": len(selected),
                    "busy_sum": sum(row[1] for row in selected),
                    "peak_mb": max([0] + [row[2] for row in selected]),
                }
            )

        segment(0, "job", samples)
        for z in steps:
            start = z["epoch_end"] - z["seconds"]
            assert samples[0][0] < start and z["epoch_end"] < samples[-1][0]
            while pos < len(samples) and samples[pos][0] < start:
                pos += 1
            for key, duration in [
                ("gen", z["gen"]),
                ("tail", z["tail"]),
                ("reduce_publish", z["reduce"] + z["publish"]),
            ]:
                begin = pos
                start += duration
                while pos < len(samples) and samples[pos][0] < start:
                    pos += 1
                segment(z["step"], key, samples[begin:pos])
    return points


def check_config(path, spec):
    cfg = read(path / "config.json")
    ref = read(SOURCE / "config.json")
    variable = {
        "seed",
        "engine_seed",
        "order",
        "single_split",
        "shrink",
        "out",
        "scheduler",
        "kernel",
        "projection",
    }
    fixed = lambda d: {k: v for k, v in d.items() if k not in variable}
    assert fixed(ref) == fixed(cfg)
    assert cfg["single_split"] == (spec["projection"] == "stable")
    assert cfg["shrink"] == ("p15_gemv" if cfg["single_split"] else "vllm")
    for k, v in [
        ("scheduler", "legacy"),
        ("kernel", "dense"),
        ("projection", "native"),
    ]:
        assert cfg.get(k, v) == spec[k]
    with (path / "console.log").open() as f:
        flags = sum("P15 GEMV enabled" in l for l in f)
    assert bool(flags) == cfg["single_split"], (path, flags)


def timeline(raw, src, spec, path):
    clocks = []
    routes = []
    actions = []
    for entry in raw:
        k = entry["step"]
        t = entry["seconds"]
        assert math.isclose(
            t, sum(entry[k] for k in ("gen", "tail", "reduce", "publish"))
        )
        clocks.append(
            {
                "step": k,
                "weights": entry["weights"],
                "adapter": sha(path / f"v{k}/adapter_model.safetensors"),
                "reduce": entry["reduce"],
                "publish": entry["publish"],
                **{
                    f"{z}{rank}": v
                    for rank, span in enumerate(entry["generations"])
                    for z, v in zip(("start", "finish"), span)
                },
            }
        )
        tasks = iter(entry["backwards"])
        extra = iter(entry.get("events", []))
        splits = {z["slot"]: z["ranks"] for z in entry["splits"]}
        assert not splits or spec["scheduler"] == "legacy"
        for slot, rank in entry["routes"]:
            i, h, ys, ready = entry["samples"][slot]
            split = slot in splits
            ranks = splits.get(slot, [rank])
            prompt = src[i]["x"]
            left = [PAD] * (WIDTH - len(prompt)) + prompt
            w = window(([left + y for y in ys], h))
            for d in ranks:
                a, b, count, worker = next(tasks)
                assert worker == d and count == int(d == rank)
                evt = next(extra, None)
                if spec["scheduler"] != "legacy":
                    assert evt is not None and (d, slot, a, b, w.length) == (
                        evt["rank"],
                        evt["slot"],
                        evt["begin"],
                        evt["end"],
                        evt["span"],
                    )
                    assert ready <= evt["launch"] <= a
                else:
                    assert evt is None
                routes.append(
                    {
                        "step": k,
                        "slot": slot,
                        "source": slot // 4,
                        "rank": d,
                        "owner": count,
                        "width": w.length,
                        "mlp_width": w.length
                        if spec["kernel"] == "mlp" and not split
                        else 2816,
                        "shards": len(ranks),
                        "ready": ready,
                        "launch": evt["launch"] if evt else "",
                        "depth": evt["depth"] if evt else "",
                        "remaining": evt["remaining"] if evt else "",
                        "begin": a,
                        "end": b,
                    }
                )
        assert next(tasks, None) is None and next(extra, None) is None
        for slot, (i, _, ys, _) in enumerate(entry["samples"]):
            for n, y in enumerate(ys):
                actions.append(
                    {
                        "step": k,
                        "slot": slot,
                        "idx": i,
                        "answer": n,
                        "tokens": len(y),
                        "sha": digest(compact(y)),
                    }
                )
    return {"clocks": clocks, "tasks": routes, "answers": actions}


def export_job(name, spec, src, t):
    assert (LOG / f"{name}.exit").read_text().strip() == "0"
    path = ROOT / name
    check_config(path, spec)
    original = previous.SLOG
    try:
        previous.SLOG = LOG
        data = previous.audit(path, "yu", spec["seed"], STEPS, 6, t, src)
    finally:
        previous.SLOG = original
    with (path / "steps.jsonl").open() as f:
        raw = [json.loads(l) for l in f]
    data.update(timeline(raw, src, spec, path))
    data["telemetry"] = telemetry(path, raw)
    print(
        "AUDIT",
        name,
        len(data["steps"]),
        sum(r["tokens"] for r in data["steps"]),
        len(data["tasks"]),
        flush=True,
    )
    return data


def gradients():
    items = []
    for scope in ("probe", "all_grad"):
        assert (LOG / f"{scope}.exit").read_text().strip() == "0"
        counts = Counter()
        for i in range(6):
            with (ROOT / scope / f"{i}.jsonl").open() as f:
                for l in f:
                    row = json.loads(l)
                    assert row["rank"] == i
                    counts[row["mode"]] += 1
                    items.append({"scope": scope, **row})
        print("GRADS", scope, dict(counts), flush=True)
    return items


def main(selection):
    assert __debug__
    lock_impl()
    p = read(OUT / "protocol.json")
    assert p == protocol(p["kernel"])
    src = read(INPUT / "mix.json")
    t = tokenizer()
    tables = defaultdict(list)
    for name in selection or p["jobs"]:
        data = export_job(name, p["jobs"][name], src, t)
        for key, block in data.items():
            tables[key].extend({"job": name, **r} for r in block)
    tables["gradients"] = gradients()
    if not selection:
        for k, v in tables.items():
            save(OUT / f"{k}.csv", v)


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    main(sys.argv[1:])
