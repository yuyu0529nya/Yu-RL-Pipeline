"""Run each matched job in a fresh process. Never overwrite a partial training run."""

import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from experiments.guard import free
from experiments.p23_plan import freeze, sha
from experiments.p211_plan import (
    DEVICES,
    EVALS,
    JOBS,
    LOG,
    OUT,
    ROOT,
    adapter,
    check,
    schedule,
)

SCALE = Path("results/p31")
SLOG = Path("long/p31")
WIDTHS = (1, 2, 4, 6, 8)
SCALING = [
    (a, n)
    for j, n in enumerate(WIDTHS)
    for a in (("yu", "verl") if j % 2 == 0 else ("verl", "yu"))
]
SCRIPTS = ("p211_yu.py", "p211_route.py", "p211_sampler.py", "p211_queue.py")


def stamp():
    return int(time.time())


def lock_impl():
    check()
    freeze(
        OUT / "implementation.json",
        {
            "protocol": sha(OUT / "protocol.json"),
            "scripts": {k: sha(Path("experiments") / k) for k in SCRIPTS},
        },
    )


def run(log, name, command, ids):
    code = log / f"{name}.exit"
    if code.exists():
        assert code.read_text().strip() == "0", name
        return
    start = log / f"{name}.start"
    logfile = log / f"{name}.log"
    if logfile.exists() and name == "verl_271000" and start.is_file():
        # The first native driver may be launched while Yu is being staged.
        while not code.exists() or not code.read_text().strip():
            if stamp() - int(start.read_text()) > 8 * 3600:
                raise RuntimeError("First training run needs inspection")
            time.sleep(15)
        assert code.read_text().strip() == "0"
        return
    assert not logfile.exists() and not start.exists(), name
    os.environ["CUDA_VISIBLE_DEVICES"] = ids
    for _ in range(90):
        if free() >= 44000:
            break
        time.sleep(2)
    else:
        raise RuntimeError(f"GPU set {ids} occupied")
    assert shutil.disk_usage(log).free > 40 * 1024**3
    print("START", name, ids, time.ctime(), flush=True)
    with logfile.open("x") as f:
        start.write_text(str(stamp()))
        rc = subprocess.run(
            command, stdout=f, stderr=subprocess.STDOUT, check=False
        ).returncode
    (log / f"{name}.end").write_text(str(stamp()))
    code.write_text(str(rc) + "\n")
    assert rc == 0, (name, rc)
    print("EXIT", name, time.ctime(), flush=True)


def lines(p):
    with p.open() as f:
        return sum(1 for line in f if line.endswith("\n"))


def train(log, root, name, a, s, n, ids):
    w = len(ids.split(","))
    run(
        log,
        name,
        ["bash", "experiments/p211_job.sh", a, str(s), str(n), str(root / name)],
        ids,
    )
    folder = root / name
    for k in sorted({*range(20, n + 1, 20), n}):
        p = folder / (f"global_step_{k}/actor/lora_adapter" if a == "verl" else f"v{k}")
        assert (p / "adapter_model.safetensors").stat().st_size > 4000000
    if a == "verl":
        assert (
            lines(folder / "steps.txt") == n
            and lines(folder / "scores.jsonl") == n * 96
        )
    else:
        assert (
            lines(folder / "steps.jsonl") == n
            and len(list(folder.glob("sampler_*.json"))) == w
        )
        assert (folder / "shared_end.json").is_file()
        if a == "yu":
            stats = [
                json.loads(l)
                for gpu in ids.split(",")
                for l in (folder / f"strata_{gpu}.jsonl").read_text().splitlines()
            ]
            assert len(stats) == w * n and sum(r["requests"] for r in stats) == 96 * n
            counts = [
                sum(r[k] for r in stats) for k in ("applied", "full_groups", "changed")
            ]
            print("STRATA", name, *counts, flush=True)
            assert counts[2] > 0
    print("PASS", name, flush=True)


def p211():
    lock_impl()
    for j, (a, s) in enumerate(JOBS):
        if j == 1:
            train(LOG, ROOT, "smoke_yu", "yu", 271000, 2, DEVICES)
        train(LOG, ROOT, f"{a}_{s}", a, s, 200, DEVICES)
        lock_impl()
    for mode in EVALS:
        run(
            LOG,
            mode,
            [
                sys.executable,
                "experiments/guard.py",
                sys.executable,
                "-um",
                "experiments.p211_eval",
                mode,
            ],
            DEVICES,
        )
        for rank in range(8):
            assert lines(ROOT / mode / f"{rank}.jsonl") == len(schedule(mode))
        for name, k in schedule(mode):
            assert (
                adapter(name, k) / "adapter_model.safetensors"
            ).stat().st_size > 4000000
    print("P211 COMPLETE", time.ctime(), flush=True)


def p31():
    lock_impl()
    (SCALE / "report").mkdir(exist_ok=True, parents=True)
    freeze(
        SCALE / "report/protocol.json",
        {
            "implementation": sha(OUT / "implementation.json"),
            "jobs": list(map(list, SCALING)),
            "model": "Qwen2.5-7B-Instruct",
            "seed": 271000,
            "steps": 24,
            "global_batch": [24, 4],
            "max_tokens": 1280,
            "scaling": "Strong scaling. 24 online updates from identical adapter, identical first 576 prompts, four answers per prompt. Full 24 steps including first and periodic saves. Report warm 3-24 separately. No reusing P211 runs.",
            "efficiency": "total answer tok/s at N divided by N times same arm single-GPU answer tok/s. Also fixed-step throughput and job cost. No fitted or substituted reference.",
            "gpus": "first N physical GPUs in ordinal order",
            "fsdp": {"1": 1, "2": 2, "4": 4, "6": 3, "8": 4},
        },
    )
    failures = []
    for a, n in SCALING:
        name = f"{a}_{n}"
        ids = ",".join(map(str, range(n)))
        try:
            train(SLOG, SCALE, name, a, 271000, 24, ids)
        except AssertionError as e:
            if not (SLOG / f"{name}.exit").exists():
                raise
            failures.append(name)
            print("REVIEW", name, repr(e), flush=True)
    assert not failures, failures
    print("P31 COMPLETE", time.ctime(), flush=True)


if __name__ == "__main__":
    assert __debug__
    mode = sys.argv[1]
    assert mode in ("p211", "p31", "both")
    with (LOG / "queue.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if mode in ("p211", "both"):
            p211()
        if mode in ("p31", "both"):
            SLOG.mkdir(exist_ok=True, parents=True)
            p31()
