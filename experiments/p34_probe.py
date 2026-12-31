"""Use one independent process per physical GPU and the original audit inputs."""

import os
import subprocess
import sys

from experiments.p32_plan import GPUS
from experiments.p34_control import ROOT, execute


def launch(dest):
    ids = os.environ["CUDA_VISIBLE_DEVICES"]
    assert ids == GPUS
    dest.mkdir(parents=True)
    children = [
        subprocess.Popen(
            [sys.executable, "-um", "experiments.p34_probe", *sys.argv[1:4], str(i)],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=d),
        )
        for i, d in enumerate(ids.split(","))
    ]
    rc = [p.wait() for p in children]
    assert not any(rc), rc


def run():
    name, scope, settings = sys.argv[1:4]
    assert scope in ("sample", "all", "vocab", "gate")
    dest = ROOT / name
    if len(sys.argv) == 4:
        return execute(
            name,
            [
                sys.executable,
                "experiments/guard.py",
                sys.executable,
                "-um",
                "experiments.p34_probe",
                name,
                scope,
                settings,
                "launch",
            ],
        )
    if sys.argv[4] == "launch":
        return launch(dest)
    rank = int(sys.argv[4])
    assert 0 <= rank < 6
    if scope == "gate":
        from experiments.p34_gate import probe

        return probe(dest, rank)
    if scope == "vocab":
        from experiments.p34_vocab import probe

        return probe(dest, rank)
    from experiments import p32_probe, p34_train

    if scope == "sample":
        # Retain P3-2's accepted widths, including the same fallback to 2816.
        inputs = p32_probe.inputs
        p32_probe.inputs = lambda: p32_probe.select(inputs())
    p32_probe.compute = p34_train.compute
    p32_probe.worker(dest, rank, "all", settings.split(","))


if __name__ == "__main__":
    os.environ.update(
        OMP_NUM_THREADS="1",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        NCCL_CUMEM_ENABLE="0",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        CUDA_DEVICE_MAX_CONNECTIONS="1",
    )
    run()
