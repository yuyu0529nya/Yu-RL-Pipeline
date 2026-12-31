"""Audit only completed runs on CPU. Never alters the training process or the GPU queue."""

import os
import subprocess
import sys
import time

from experiments.p29_export import PROBES
from experiments.p29_plan import CONTROLS, EVALS, LOG, MAIN


def wait(name):
    path = LOG / f"{name}.exit"
    while not path.exists() or not path.read_text().strip():
        time.sleep(30)
    assert path.read_text().strip() == "0", name


def call(script, *args):
    subprocess.run(
        [sys.executable, "-um", f"experiments.p29_{script}", *args], check=True
    )


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    wait("probe")
    call("export", *PROBES)
    for jobs, modes in [(MAIN, EVALS[:5]), (CONTROLS, EVALS[5:])]:
        for arm, seed in jobs:
            job = f"{arm}_{seed}"
            wait(job)
            if not (LOG / f"{job}_audit/cache.json").exists():
                call("training", job)
        if jobs == CONTROLS:
            call("training", "merge")
        for mode in modes:
            wait(mode)
            call("export", mode)
    call("export", "merge")
