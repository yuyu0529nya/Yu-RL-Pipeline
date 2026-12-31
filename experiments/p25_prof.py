"""Use actual step-12 and step-15 adapters and the two slow P2-5 control ranks."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from experiments import p23_prof
from experiments.p25_plan import ROOT


def worker(mode, folder):
    from experiments.long_slime import RolloutEngine
    from experiments.p15_shrink import install as shrink
    from experiments.p23_ops import install
    from experiments.p24_ops import enable
    from experiments.p25_install import activate

    variant = mode.split("-")[0]
    assert variant in {"base", "tile"}
    tile = activate() if variant == "tile" else None
    install("fast")
    obj = enable("wide_3")
    shrink(True)
    llm = RolloutEngine(
        SimpleNamespace(
            hf_checkpoint=os.environ["MODEL"],
            graphs=True,
            gpu_fraction=0.42,
            response_limit=2048,
            engine_seed=0,
        )
    )
    if tile is not None:
        (folder / f"{mode}_tile.json").write_text(json.dumps(tile.summary()))
    if obj is not None:
        (folder / f"{mode}_dense.json").write_text(json.dumps(obj.summary()))
    marks = p23_prof.watch(llm.llm.llm_engine)
    p23_prof.ROOT = ROOT
    for step, rank in [(13, 1), (16, 2)]:
        p23_prof.measure(llm, mode, step, rank, folder, marks)


def launch(folder, modes):
    ids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(set(modes)) == len(modes) <= len(ids) == 6
    folder.mkdir(parents=True, exist_ok=False)
    jobs = {}
    for mode, device in zip(modes, ids):
        with (folder / (mode + ".log")).open("x") as log:
            jobs[mode] = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "experiments.p25_prof",
                    "worker",
                    str(folder),
                    mode,
                ],
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=device),
                stdout=log,
                stderr=subprocess.STDOUT,
            )
    codes = {m: p.wait() for m, p in jobs.items()}
    print(codes, flush=True)
    assert not any(codes.values())


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(sys.argv[3], Path(sys.argv[2]))
    else:
        launch(ROOT / sys.argv[1], sys.argv[2:])
