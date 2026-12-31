"""One guarded job at a time, with immutable outcomes and whole-job restart checks."""

import fcntl
import os
import shutil
import subprocess
import sys
import time

from experiments.p23_plan import freeze
from experiments.p27_task import GPUS, STEPS
from experiments.p29_eval import LOG, OUT, ROOT
from experiments.p29_plan import (
    CONTROLS,
    EVALS,
    MAIN,
    checkpoint,
    evaluations,
    protocol,
)
from experiments.r2_jobs import wait_for_gpus


def run(name, cmd):
    done = LOG / f"{name}.exit"
    if done.exists():
        assert done.read_text().strip() == "0", name
        return
    wait_for_gpus()
    assert shutil.disk_usage(ROOT).free > 16 * 1024**3
    print("START", name, time.ctime(), flush=True)
    with (LOG / f"{name}.log").open("x") as stream:
        rc = subprocess.run(
            cmd, stdout=stream, stderr=subprocess.STDOUT, check=False
        ).returncode
    done.write_text(str(rc) + "\n")
    assert rc == 0, (name, rc)
    print("EXIT", name, time.ctime(), flush=True)


def lines(p):
    with p.open() as f:
        return sum(1 for _ in f)


def main():
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == GPUS
    if not (OUT / "cases.csv").exists():
        shutil.copyfile("results/p28/report/cases.csv", OUT / "cases.csv")
    freeze(OUT / "protocol.json", protocol())
    for jobs, evals in [(MAIN, EVALS[:5]), (CONTROLS, EVALS[5:])]:
        for arm, seed in jobs:
            name = f"{arm}_{seed}"
            run(
                name,
                ["bash", "experiments/p29_job.sh", arm, str(seed), str(STEPS), name],
            )
            f = ROOT / name
            for step in range(20, STEPS + 1, 20):
                assert (
                    checkpoint(name, step) / "adapter_model.safetensors"
                ).stat().st_size > 4000000
            if arm == "verl":
                assert (
                    lines(f / "steps.txt") == STEPS
                    and lines(f / "scores.jsonl") == STEPS * 96
                )
            else:
                assert (
                    lines(f / "steps.jsonl") == STEPS
                    and len(list(f.glob("sampler_*.json"))) == 6
                )
            print("PASS", name, flush=True)
        freeze(OUT / "protocol.json", protocol())
        for mode in evals:
            run(
                mode,
                [
                    sys.executable,
                    "experiments/guard.py",
                    sys.executable,
                    "-um",
                    "experiments.p29_eval",
                    mode,
                ],
            )
            for rank in range(6):
                assert lines(ROOT / mode / f"{rank}.jsonl") == len(evaluations(mode))
    print("COMPLETE", time.ctime(), flush=True)


if __name__ == "__main__":
    with (LOG / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
