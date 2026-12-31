"""Process entry points sharing the exact P2-9 trainer and greedy decoder."""

import os
import subprocess
import sys
from pathlib import Path

from experiments.p27_task import GPUS
from experiments.p210_data import LOG, ROOT
from experiments.p210_plan import EVALS, checkpoint, evaluations


def worker(mode, rank):
    # Each process handles one GPU, one pass and one adapter order.
    from experiments import p29_eval, p29_plan

    assert mode in EVALS and os.environ["CUDA_VISIBLE_DEVICES"] == GPUS.split(",")[rank]
    assert p29_eval.schedule(mode) == evaluations(mode)
    p29_eval.ROOT, p29_eval.LOG = ROOT, LOG
    p29_plan.ROOT = ROOT
    assert all(
        p29_plan.checkpoint(n, k) == checkpoint(n, k) for n, k in evaluations(mode)
    )
    p29_eval.worker(mode, rank)


def evaluate(mode):
    assert mode in EVALS and os.environ["CUDA_VISIBLE_DEVICES"] == GPUS
    folder = ROOT / mode
    folder.mkdir(exist_ok=True)
    jobs = []
    try:
        for rank, gpu in enumerate(GPUS.split(",")):
            with (folder / f"{rank}.log").open("a") as stream:
                jobs.append(
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-um",
                            "experiments.p210_run",
                            mode,
                            str(rank),
                        ],
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        env=dict(
                            os.environ,
                            CUDA_VISIBLE_DEVICES=gpu,
                            VLLM_PORT=str(35400 + rank * 100),
                        ),
                    )
                )
        codes = [j.wait() for j in jobs]
        assert codes == [0] * 6, (mode, codes)
    finally:
        for proc in jobs:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()


if __name__ == "__main__":
    assert __debug__
    mode = sys.argv[1]
    if mode == "yu":
        from experiments import p29_yu

        folder, s, n, arm = sys.argv[2:]
        assert arm == "yu" and Path(folder).parent == ROOT
        p29_yu.LOG = LOG
        p29_yu.main(Path(folder), int(s), int(n), arm)
    elif len(sys.argv) == 3:
        worker(mode, int(sys.argv[2]))
    else:
        evaluate(mode)
