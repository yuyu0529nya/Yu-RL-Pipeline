"""Lossless timing counters, separated training-loop and process wall metrics."""

import csv
import json
import math
import re
from statistics import mean

from experiments.p26_stats import p95
from experiments.p27_metrics import totals
from experiments.p421_plan import DEVICES, LOG, OUT, REPORT, read, sha


def save(name, rows, directory=REPORT):
    assert rows
    target = directory / (name + ".csv")
    tmp = target.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(target)


def number(line, key):
    m = re.search(
        r"(?:^| - )" + re.escape(key) + r":(?:np\.float(?:32|64)\()?([-+0-9.eE]+)", line
    )
    if not m or not math.isfinite(v := float(m[1])):
        raise ValueError(f"missing or invalid {key}")
    return v


def summary(blocks):
    # Accumulate answers and elapsed seconds, never average per-seed speedups.
    steps = [row for data in blocks for row in data["steps"]]
    assert steps and all(len(b["steps"]) > 0 for b in blocks)
    sec = sum(float(r["seconds"]) for r in steps)
    wall = sum(b["wall"] for b in blocks)
    n = sum(r["tokens"] for r in steps)
    assert wall >= sec > 0 and n > 0
    return dict(
        steps=len(steps),
        tokens=n,
        mean_len=n / (96 * len(steps)),
        loop_s=sec,
        job_s=wall,
        loop_tps=n / sec,
        job_tps=n / wall,
        job_gpu_h=wall / 600,
        step_s=sec / len(steps),
        p95_s=p95([r["seconds"] for r in steps]),
        gen_s=mean(r["gen"] for r in steps),
        old_s=mean(r["old"] for r in steps) if steps[0]["old"] != "" else "",
        update_s=mean(r["update"] for r in steps) if steps[0]["update"] != "" else "",
        peak_gib=max(b["peak_gib"] for b in blocks),
        job_busy=sum(b["job_busy"] * b["wall"] for b in blocks) / wall,
    )


def native_raw(path, steps):
    lines = (path / "steps.txt").read_text().splitlines()
    assert len(lines) == steps
    rows = []
    for k, line in enumerate(lines, 1):
        assert number(line, "training/global_step") == k
        assert number(line, "response/aborted_ratio") == 0
        assert number(line, "actor/grad_norm") >= 0 and number(line, "actor/lr") > 0
        n = round(number(line, "response_length/mean") * 96)
        assert 96 <= n <= 96 * 1280
        assert 0 < number(line, "response_length/max") <= 1280
        rows.append(
            dict(
                step=k,
                seconds=number(line, "timing_s/step"),
                tokens=n,
                gen=number(line, "timing_s/gen"),
                old=number(line, "timing_s/old_log_prob"),
                update=number(line, "timing_s/update_actor"),
            )
        )
    assert any(number(l, "actor/grad_norm") > 0 for l in lines)
    assert (
        path / f"global_step_{steps}/actor/lora_adapter/adapter_model.safetensors"
    ).stat().st_size > 4000000
    with (path / "scores.jsonl").open() as f:
        for k in range(steps * 96):
            assert json.loads(next(f))[0] == k // 4
        assert next(f, None) is None
    return rows


def telemetry(name, folder=OUT, logs=LOG):
    from experiments.p211_export import monitor

    path = folder / name
    assert (logs / f"{name}.exit").read_text().strip() == "0"
    stats = monitor(path, [int(i) for i in DEVICES.split(",")])
    # monitor spans startup to script teardown, per P3-4. Keep the outer clock as well.
    start = float((logs / f"{name}.start").read_text())
    end = float((logs / f"{name}.end").read_text())
    assert -1.2 < end - start - stats["monitor_s"] < 30
    return dict(
        wall=stats["monitor_s"],
        outer=end - start,
        peak_gib=stats["peak_gib"],
        job_busy=stats["job_busy"],
        first=stats["first"],
        last=stats["last"],
    )


def screen(name):
    path = OUT / name
    record = read(REPORT / f"{name}.json")
    assert record["name"] == name
    rows = native_raw(path, record["steps"])
    meta = telemetry(name)
    metrics = summary([dict(steps=rows, **meta)])
    return dict(
        job=name,
        seed=record["seed"],
        **{"fsdp2": False, "reshard": True, **record["config"]},
        **metrics,
        log_sha=sha(path / "steps.txt"),
        overrides_sha=sha(path / "overrides.yaml"),
    )


def summary_formal(blocks):
    results = totals([r for b in blocks for r in b["steps"]])
    return {
        **summary(blocks),
        **{
            k: results[k]
            for k in (
                "mixed",
                "effective",
                "effective_s",
                "call",
                "joint",
                "reward",
                "capped",
            )
        },
    }


def compare(ref, test):
    return dict(
        loop_ratio=test["loop_tps"] / ref["loop_tps"],
        job_ratio=test["job_tps"] / ref["job_tps"],
        fixed_steps_saved=1 - test["job_gpu_h"] / ref["job_gpu_h"],
        step_p95_drop=1 - test["p95_s"] / ref["p95_s"],
        effective_ratio=test["effective_s"] / ref["effective_s"],
        output_delta=test["tokens"] / ref["tokens"] - 1,
        peak_delta_gib=test["peak_gib"] - ref["peak_gib"],
        job_busy_delta_pp=test["job_busy"] - ref["job_busy"],
    )
