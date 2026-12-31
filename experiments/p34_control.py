"""P3 final six-GPU controls. No changes to the P3-1 or P3-2 launchers."""

import fcntl
import os
import sys
from pathlib import Path

from experiments.p27_task import SEEDS, read
from experiments.p32_plan import GPUS, OUT, protocol
from experiments.p211_queue import run

ROOT = Path("results/p34")
LOG = Path("long/p34")


def execute(name, command):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == GPUS
    assert name.isidentifier()
    LOG.mkdir(exist_ok=True, parents=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    with Path("long/p211/queue.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert protocol("mlp") == read(OUT / "protocol.json")
        run(LOG, name, command, GPUS)


def control(name):
    prefix, letter = name.rsplit("_", 1)
    assert letter in ("a", "b", "c")
    seed = str(SEEDS["abc".index(letter)])
    assert prefix in ("base", "ref", "verl", "repeat")
    if prefix == "verl":
        command = [
            "bash",
            "experiments/p211_job.sh",
            "verl",
            seed,
            "24",
            str(ROOT / name),
        ]
    else:
        projection = "native" if prefix == "base" else "stable"
        command = [
            "bash",
            "experiments/p32_job.sh",
            str(ROOT / name),
            seed,
            "24",
            projection,
            "pool",
            "mlp",
        ]
    execute(name, command)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        control(job)
