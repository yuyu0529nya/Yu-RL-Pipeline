"""Run P4-2.2 after confirmed P4-2.1 only. Never reuse a partial run."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

from experiments.p27_metrics import signal
from experiments.p27_task import fields, tokenizer
from experiments.p211_queue import run
from experiments.p211_route import rate
from experiments.p421_plan import DEVICES, SEEDS, read, seal, sha
from experiments.p421_plan import REPORT as PREV
from experiments.p421_queue import exclusive
from experiments.p421_stats import save, telemetry

OUT = Path("results/p422")
REPORT = OUT / "report"
LOG = Path("long/p422")


def publications(rows, n):
    assert len(rows) == n + 1 and rows[0][0] == 0 and rows[0][2] == []
    times = []
    for i, (k, ns, lr) in enumerate(rows[1:]):
        assert k == i + 1 and len(lr) == 1
        assert math.isclose(lr[0], rate(i, n), rel_tol=1e-12)
        duration = (ns - rows[i][1]) / 1e9
        assert 0 < duration < 3600
        times.append(duration)
    return times


def ordered(records, n):
    records = sorted(records, key=lambda v: v[0])
    assert len(records) == 96 * n
    for i, (index, slot, _, ids) in enumerate(records):
        assert index == i and slot == i // 4
        assert 0 < len(ids) <= 1280
        assert len(ids) == 1280 or ids[-1] in (151643, 151645)
        assert not set(ids[:-1]).intersection((151643, 151645))
    return records


def validate_adapter(path, n):
    import torch
    from safetensors.torch import load_file

    def load(k):
        return load_file(str(k / "adapter_model.safetensors"), device="cpu")

    ref = load(Path("long/adapter"))
    first = load(path / "v0")
    last = load(path / f"v{n}")
    assert len(first) == 112 and first.keys() == last.keys() == ref.keys()
    assert sum(t.numel() for t in first.values()) == 2523136
    for key, value in first.items():
        assert (
            torch.equal(value.float(), ref[key].float())
            and torch.isfinite(last[key]).all()
        )
        assert last[key].shape == value.shape
    changed = sum(not torch.equal(first[k], last[k]) for k in first)
    assert changed > 0
    return changed


def audit(name, seed, n):
    path = OUT / name
    counters = telemetry(name, OUT, LOG)
    log = (LOG / f"{name}.log").read_text(errors="replace")
    assert "health_check_endpoint='/get_model_info'" in log
    assert "response=No available workers" not in log
    assert log.count("P422_TRAINABLE 2523136") == 6
    assert log.count("P422_EXPORT ") == n + 1
    records = ordered(
        [
            json.loads(line)
            for file in path.glob("scores_*.jsonl")
            for line in file.read_text().splitlines()
        ],
        n,
    )
    pubs = [
        json.loads(line) for line in (path / "publish.jsonl").read_text().splitlines()
    ]
    times = publications(pubs, n)
    assert sum(times) < counters["wall"]
    t = tokenizer()
    data = read(f"long/p211/{seed}.json")["train"]
    rows = []
    for i, duration in enumerate(times):
        batch = records[96 * i : 96 * (i + 1)]
        for _, slot, stats, ids in batch:
            assert (
                fields(t.decode(ids, skip_special_tokens=True), data[slot]["gold"], t)
                == stats
            )
        rows.append(
            dict(
                step=i + 1,
                export_interval_s=duration,
                tokens=sum(len(r[-1]) for r in batch),
                capped=sum(len(r[-1]) == 1280 for r in batch),
                **signal([r[2] for r in batch]),
            )
        )
    checks = validate_adapter(path, n)
    item = dict(
        name=name,
        seed=seed,
        steps=rows,
        **counters,
        changed=checks,
        hashes={
            "args": sha(path / "arguments"),
            "log": sha(LOG / f"{name}.log"),
            "checkpoint_" + str(n): sha(path / f"v{n}/adapter_model.safetensors"),
        },
    )
    seal(REPORT / f"{name}_audit.json", item)
    return item


def metrics(job, blocks):
    from experiments.p26_stats import p95

    steps = [row for b in blocks for row in b["steps"]]
    tokens = sum(r["tokens"] for r in steps)
    wall = sum(b["wall"] for b in blocks)
    return dict(
        job=job,
        steps=len(steps),
        tokens=tokens,
        mean_len=tokens / (96 * len(steps)),
        job_s=wall,
        job_gpu_h=wall / 600,
        job_tps=tokens / wall,
        useful_groups=sum(s["mixed"] for s in steps),
        export_p95_s=p95([s["export_interval_s"] for s in steps]),
        peak_gib=max(b["peak_gib"] for b in blocks),
        job_busy=sum(b["job_busy"] * b["wall"] for b in blocks) / wall,
    )


def launch(smoke):
    from experiments.p421_replay import verify

    assert smoke.isidentifier() and smoke.startswith("smoke")
    from experiments.p421_replay import verify_totals

    verify_totals(verify(PREV), read(PREV / "complete.json"))
    with exclusive():
        assert os.environ["CUDA_VISIBLE_DEVICES"] == DEVICES
        subprocess.run(
            ["bash", "experiments/p422_job.sh", "precheck", str(SEEDS[0]), "2"],
            check=True,
        )
        protocol = dict(
            previous=sha(PREV / "complete.json"),
            seeds=list(SEEDS),
            steps=24,
            entry=sha("online/slime020/train.py"),
            interface="HF Q/V, cosine pre-step hook, reward",
            sources={
                p.name: sha(p)
                for p in sorted(Path("experiments").glob("p422_*"))
                if p.is_file()
            },
        )
        inputs = read(REPORT / "inputs.json")
        for seed in SEEDS:
            assert inputs[str(seed)]["source"] == sha(f"long/p211/{seed}.json")
            assert inputs[str(seed)]["prompt_file"] == sha(
                LOG / f"prompts_{seed}.jsonl"
            )

        def arm(name, seed, n):
            seal(REPORT / f"{name}_plan.json", dict(seed=seed, n=n, protocol=protocol))
            run(
                LOG,
                name,
                ["bash", "experiments/p422_job.sh", name, str(seed), str(n)],
                DEVICES,
            )
            return audit(name, seed, n)

        test = arm(smoke, SEEDS[0], 3)
        print("SMOKE VERIFIED", metrics(smoke, [test]), flush=True)
        seal(REPORT / "protocol.json", protocol)
        jobs = []
        for seed, key in zip(SEEDS, "abc", strict=True):
            block = arm("slime_" + key, seed, 24)
            jobs.append(block)
            save(
                "performance",
                [metrics(b["name"], [b]) for b in jobs] + [metrics("slime", jobs)],
                REPORT,
            )
        seal(REPORT / "trained.json", metrics("slime", jobs))
        print("SLIME TRAINING VERIFIED", metrics("slime", jobs), flush=True)


if __name__ == "__main__":
    launch(sys.argv[1])
