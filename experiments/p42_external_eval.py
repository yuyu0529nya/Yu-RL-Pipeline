"""Matched 24-step endpoint evaluation for later external training backends."""

import json
import os
import subprocess
import sys
from pathlib import Path

from experiments.p27_task import N
from experiments.p34_report import uncertainty
from experiments.p211_plan import adapter
from experiments.p211_queue import run
from experiments.p421_plan import DEVICES, SEEDS, read, seal, sha
from experiments.p421_plan import REPORT as PREV
from experiments.p421_queue import exclusive
from experiments.p421_replay import load_csv
from experiments.p421_stats import save


def paths(framework):
    letter = {"slime": "p422", "areal": "p423"}[framework]
    return Path("results") / letter, Path("long") / letter


def jobs(framework):
    return tuple(framework + "_" + k for k in "abc")


def schedule(framework, mode):
    assert mode in ("quality", "reverse")
    names = jobs(framework)
    return [(name, 24) for name in (names if mode == "quality" else names[::-1])]


def worker(framework, mode, rank):
    from experiments import p29_eval, p29_plan

    assert os.environ["CUDA_VISIBLE_DEVICES"] == DEVICES.split(",")[rank]
    folder, _ = paths(framework)
    p29_eval.ROOT = folder
    p29_eval.schedule = lambda kind: schedule(framework, kind)
    p29_plan.checkpoint = lambda job, k: adapter(job, k, folder)
    p29_eval.worker(mode, rank)


def launch(framework, mode):
    dest = paths(framework)[0] / mode
    dest.mkdir(exist_ok=True)
    tasks = []
    for rank, gpu in enumerate(DEVICES.split(",")):
        with (dest / f"{rank}.log").open("a") as f:
            tasks.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-um",
                        "experiments.p42_external_eval",
                        framework,
                        mode,
                        str(rank),
                    ],
                    env=dict(
                        os.environ,
                        CUDA_VISIBLE_DEVICES=gpu,
                        VLLM_PORT=str(36200 + 100 * rank),
                    ),
                    stdout=f,
                    stderr=subprocess.STDOUT,
                )
            )
    codes = [t.wait() for t in tasks]
    assert not any(codes), codes


def compare(framework, report):
    paired = {}
    for group in [PREV, report]:
        for r in load_csv(group, "eval"):
            assert int(r["step"]) == 24 and int(r["tokens"]) in range(1, 1281)
            k = (r["job"], r["mode"], int(r["case"]))
            assert k not in paired
            paired[k] = r
    blocks = {}
    counters = {}
    checks = 0
    valid = 0
    for arm in (framework, "fast", "verl"):
        blocks[arm] = []
        for letter, seed in zip("abc", SEEDS, strict=True):
            name = arm + "_" + letter
            data = read((report if arm == framework else PREV) / (name + "_audit.json"))
            assert data["seed"] == seed and len(data["steps"]) == 24
            primary = []
            for i in range(N, N + 770):
                a, b = [paired[name, m, i] for m in ("quality", "reverse")]
                assert a["task"] == b["task"]
                assert a["adapter"] == b["adapter"] == data["hashes"]["checkpoint_24"]
                assert 0 <= int(a["joint"]) <= int(a["call"]) <= 1
                if arm == framework:
                    checks += 1
                    valid += int(a["sha"] == b["sha"])
                primary.append(a)
            blocks[arm].append(primary)
        counters[arm] = {
            key: sum(int(r[key]) for batch in blocks[arm] for r in batch)
            for key in ["call", "joint"]
        }
    assert len(paired) == 3 * 3 * 770 * 2 and checks == 2310
    rows = []
    for arm in ("fast", "verl"):
        for key in ["call", "joint"]:
            low, high = uncertainty(blocks[framework], blocks[arm], key)
            rows.append(
                dict(
                    reference=framework,
                    other=arm,
                    metric=key,
                    n=checks,
                    ref_hits=counters[framework][key],
                    other_hits=counters[arm][key],
                    other_minus_ref_pp=100
                    * (counters[arm][key] - counters[framework][key])
                    / checks,
                    lo95=low,
                    hi95=high,
                )
            )
    return rows, valid, checks


def finish(framework):
    from experiments import p421_eval

    root, logs = paths(framework)
    report = root / "report"
    summary = read(report / "trained.json")
    assert summary["steps"] == 72
    with exclusive():
        for name in jobs(framework):
            assert (logs / f"{name}.exit").read_text().strip() == "0"
            assert read(report / (name + "_audit.json"))["hashes"][
                "checkpoint_24"
            ] == sha(adapter(name, 24, root) / "adapter_model.safetensors")
        for mode in ("quality", "reverse"):
            run(
                logs,
                mode,
                [
                    sys.executable,
                    "experiments/guard.py",
                    sys.executable,
                    "-um",
                    "experiments.p42_external_eval",
                    framework,
                    mode,
                    "launch",
                ],
                DEVICES,
            )
        p421_eval.extract(
            root, logs, report, lambda m: schedule(framework, m), jobs=jobs(framework)
        )
        rows, identical, checks = compare(framework, report)
        save("intervals", rows, report)
        perf = {row["job"]: row for row in load_csv(PREV, "performance")}
        yu = perf["fast_all"]
        stats = dict(
            framework=framework,
            job_tps=summary["job_tps"],
            gpu_hours=summary["job_gpu_h"],
            yu_job_ratio=float(yu["job_tps"]) / summary["job_tps"],
            yu_fixed_saving=1 - float(yu["job_gpu_h"]) / summary["job_gpu_h"],
            repeat_identical=identical,
            repeat_count=checks,
            intervals=rows,
        )
        seal(report / "complete.json", stats)
        print(json.dumps(stats))


if __name__ == "__main__":
    if len(sys.argv) == 2:
        finish(sys.argv[1])
    elif sys.argv[3] == "launch":
        launch(sys.argv[1], sys.argv[2])
    else:
        worker(sys.argv[1], sys.argv[2], int(sys.argv[3]))
