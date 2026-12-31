"""Resume whole completed jobs only. Isolate gradient instrumentation from main clocks."""

import fcntl
import os
import subprocess
import sys
import time

from experiments.p23_plan import freeze
from experiments.p27_eval import checkpoint, policies
from experiments.p27_plan import JOBS, check_grad, protocol
from experiments.p27_task import CHECKS, GPUS, LOG, OUT, ROOT, STEPS, read
from experiments.r2_jobs import wait_for_gpus


def run(name, args):
    path = LOG / f"{name}.exit"
    if path.exists():
        assert path.read_text().strip() == "0", name
        return
    wait_for_gpus()
    print("START", name, time.ctime(), flush=True)
    with (LOG / f"{name}.log").open("x") as f:
        rc = subprocess.run(
            args, stdout=f, stderr=subprocess.STDOUT, check=False
        ).returncode
    path.write_text(str(rc) + "\n")
    assert rc == 0, (name, rc)
    print("EXIT", name, time.ctime(), flush=True)


def lines(p):
    with p.open() as f:
        return sum(1 for _ in f)


def launch():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == GPUS
    for name, arm, n in [("gradient", "verl", 24), ("probe", "yu", 3)]:
        run(name, ["bash", "experiments/p27_job.sh", arm, "271000", str(n), name])
    run("replay", ["bash", "experiments/p27_replay.sh"])
    check_grad()
    assert lines(ROOT / "probe/steps.jsonl") == 3
    if "preflight" in sys.argv:
        return
    freeze(OUT / "protocol.json", protocol())
    for arm, seed in JOBS:
        name = f"{arm}_{seed}"
        path = ROOT / name
        run(name, ["bash", "experiments/p27_job.sh", arm, str(seed), str(STEPS), name])
        for k in CHECKS:
            assert (
                checkpoint(name, k) / "adapter_model.safetensors"
            ).stat().st_size > 4000000
        if arm == "yu":
            assert (
                lines(path / "steps.jsonl") == STEPS
                and len(read(path / "shared_end.json")) == 6
            )
        else:
            assert (
                lines(path / "steps.txt") == STEPS
                and lines(path / "scores.jsonl") == 96 * STEPS
            )
        print("PASS", name, time.ctime(), flush=True)
    run(
        "heldout",
        [
            sys.executable,
            "experiments/guard.py",
            sys.executable,
            "-um",
            "experiments.p27_eval",
            "heldout",
        ],
    )
    for rank in range(6):
        assert lines(ROOT / f"heldout/{rank}.jsonl") == len(list(policies()))
    print("COMPLETE", time.ctime(), flush=True)


if __name__ == "__main__":
    with (LOG / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch()
