"""Post-hoc repeats of the six locked endpoints, in a separate output tree."""

import os
import subprocess
import sys

from experiments import p28_eval
from experiments.p27_task import GPUS, SEEDS, STEPS
from experiments.p28_data import ROOT

RETEST = ROOT / "retest"
REPEATS = 2


def endpoints():
    for _ in range(REPEATS):
        for seed in SEEDS:
            for arm in ("verl", "yu"):
                yield f"{arm}_{seed}", STEPS


def run():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == GPUS
    (RETEST / "heldout").mkdir(parents=True, exist_ok=True)
    jobs = []
    for rank, gpu in enumerate(GPUS.split(",")):
        with (RETEST / f"{rank}.log").open("a") as log:
            jobs.append(
                subprocess.Popen(
                    [sys.executable, "-um", "experiments.p28_retest", str(rank)],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                )
            )
    rc = [j.wait() for j in jobs]
    assert rc == [0] * 6, rc


if __name__ == "__main__":
    if len(sys.argv) == 2:
        # Reuse the exact worker without redirecting any locked evaluation files.
        p28_eval.ROOT = RETEST
        p28_eval.policies = endpoints
        p28_eval.worker(int(sys.argv[1]), "heldout")
    else:
        run()
