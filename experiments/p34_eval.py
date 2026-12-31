"""Six fixed shards, greedy decoding on 770 held-out prefixes per checkpoint."""

import os
import subprocess
import sys

from experiments.p32_plan import GPUS
from experiments.p34_control import LOG, ROOT, execute
from experiments.p211_plan import adapter

PRIMARY = [f"{arm}_{s}" for s in "abc" for arm in ("verl", "base", "fast")]


def schedule(mode):
    assert mode in {"quality", "reverse"}
    return [(name, 24) for name in (PRIMARY if mode == "quality" else PRIMARY[::-1])]


def worker(mode, rank):
    from experiments import p29_eval, p29_plan

    assert os.environ["CUDA_VISIBLE_DEVICES"] == GPUS.split(",")[rank]
    p29_eval.ROOT = ROOT
    p29_eval.schedule = schedule
    p29_plan.checkpoint = lambda name, k: adapter(name, k, ROOT)
    p29_eval.worker(mode, rank)


def launch(mode):
    for name, k in schedule(mode):
        assert (LOG / f"{name}.exit").read_text().strip() == "0"
        assert (
            adapter(name, k, ROOT) / "adapter_model.safetensors"
        ).stat().st_size > 4_000_000
    assert os.environ["CUDA_VISIBLE_DEVICES"] == GPUS
    folder = ROOT / mode
    folder.mkdir()
    jobs = []
    for rank, gpu in enumerate(GPUS.split(",")):
        with (folder / f"{rank}.log").open("x") as out:
            jobs.append(
                subprocess.Popen(
                    [sys.executable, "-um", "experiments.p34_eval", mode, str(rank)],
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    env=dict(
                        os.environ,
                        CUDA_VISIBLE_DEVICES=gpu,
                        VLLM_PORT=str(35400 + rank * 100),
                    ),
                )
            )
    codes = [p.wait() for p in jobs]
    assert not any(codes), codes
    for rank in range(6):
        assert len((folder / f"{rank}.jsonl").read_text().splitlines()) == len(PRIMARY)


if __name__ == "__main__":
    mode = sys.argv[1]
    os.environ.update(
        VLLM_USE_V1="0",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        CUDA_DEVICE_MAX_CONNECTIONS="1",
        NCCL_CUMEM_ENABLE="0",
        OMP_NUM_THREADS="1",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        VLLM_NO_USAGE_STATS="1",
    )
    if len(sys.argv) == 2:
        execute(
            mode,
            [
                sys.executable,
                "experiments/guard.py",
                sys.executable,
                "-um",
                "experiments.p34_eval",
                mode,
                "launch",
            ],
        )
    elif sys.argv[2] == "launch":
        launch(mode)
    else:
        worker(mode, int(sys.argv[2]))
