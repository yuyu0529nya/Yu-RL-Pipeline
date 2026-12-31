"""Serial six-card runs. Reuse completed jobs, never reset an interrupted training job."""

import fcntl
import sys
import time

from experiments import p29_queue
from experiments.p27_task import STEPS
from experiments.p29_queue import lines
from experiments.p210_data import LOG, ROOT
from experiments.p210_plan import EVALS, JOBS, checkpoint, evaluations, lock


def main():
    lock()
    # This is a dedicated CLI process. Route each guard/log to the new workspace.
    p29_queue.LOG, p29_queue.ROOT = LOG, ROOT
    for arm, seed in JOBS:
        name = f"{arm}_{seed}"
        p29_queue.run(
            name, ["bash", "experiments/p210_job.sh", arm, str(seed), str(STEPS), name]
        )
        path = ROOT / name
        for k in range(20, STEPS + 1, 20):
            assert (
                checkpoint(name, k) / "adapter_model.safetensors"
            ).stat().st_size > 4000000
        if arm == "verl":
            assert (
                lines(path / "steps.txt") == STEPS
                and lines(path / "scores.jsonl") == STEPS * 96
            )
        else:
            assert (
                lines(path / "steps.jsonl") == STEPS
                and len(list(path.glob("sampler_*.json"))) == 6
            )
        print("PASS", name, flush=True)
    lock()
    for mode in EVALS:
        p29_queue.run(
            mode,
            [
                sys.executable,
                "experiments/guard.py",
                sys.executable,
                "-um",
                "experiments.p210_run",
                mode,
            ],
        )
        for rank in range(6):
            assert lines(ROOT / mode / f"{rank}.jsonl") == len(evaluations(mode))
    print("COMPLETE", time.ctime(), flush=True)


if __name__ == "__main__":
    with (LOG / "queue.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
