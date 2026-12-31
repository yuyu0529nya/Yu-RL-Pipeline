"""Frozen-batch probe. Compare every FP32 LoRA gradient element to the P3-1 loss."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from experiments.p27_task import WIDTH, read
from experiments.p32_compact import PAD, compute, window

SOURCE = Path("results/p31/yu_6")
LOG = Path("long/p211")


def inputs(source=SOURCE):
    bank = read(LOG / "mix.json")
    with (source / "steps.jsonl").open() as f:
        for line in f:
            rec = json.loads(line)
            for slot, (i, h, ys, _) in enumerate(rec["samples"]):
                if len(set(h)) == 1:
                    continue
                x = bank[i]["x"]
                prompt = [PAD] * (WIDTH - len(x)) + x
                yield rec["step"], slot, ([prompt + y for y in ys], h)


def select(pool):
    data = sorted(pool, key=lambda z: (window(z[2]).length, z[0], z[1]))
    choices = [data[i * len(data) // 10] for i in range(10)]
    choices.extend([data[-1], max(data, key=lambda z: window(z[2]).longest)])
    assert len({(k, j) for k, j, _ in choices}) == 12
    return choices


def change(rep, k, source):
    import torch
    from safetensors.torch import load_file

    root = source / f"v{k - 1}" if k > 1 else Path("long/adapter")
    weights = load_file(root / "adapter_model.safetensors")
    with torch.no_grad():
        for name, p in rep.model.named_parameters():
            if p.requires_grad:
                p.copy_(weights[name.replace(".default.", ".")])
    return hashlib.sha256((root / "adapter_model.safetensors").read_bytes()).hexdigest()


def worker(dest, rank, scope, modes):
    import torch
    import torch.distributed as dist

    from experiments.long_live import TrainingReplica

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    opts = SimpleNamespace(
        hf_checkpoint=os.environ["MODEL"],
        adapter="long/adapter",
        native_dense=True,
        world=1,
        out=str(dest),
        response_limit=1280,
    )
    rep = TrainingReplica(0, "file://" + str((dest / f"init{rank}").resolve()), opts)
    # Reproduce the initial 64-token sweep separately from the accepted
    # widths used by the full replay and online training.
    if scope == "probe":
        from experiments import p32_compact

        p32_compact.TESTED = tuple(range(64, 2817, 64))
    data = list(inputs())
    cases = select(data) if scope == "probe" else data
    start_step = None
    with (dest / f"{rank}.jsonl").open("x") as f:
        for k, j, group in cases[rank::6]:
            if k != start_step:
                adapter = change(rep, k, SOURCE)
                start_step = k
            w = window(group)
            for kind in ["dense", *modes]:
                rep.optim.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                compute(rep, group, kind)
                flat = rep.flat_gradient()
                torch.cuda.synchronize()
                dt = time.perf_counter() - start
                assert torch.isfinite(flat).all() and flat.numel() == 2523136
                if kind == "dense":
                    ref = flat
                delta = ref - flat
                row = {
                    "rank": rank,
                    "step": k,
                    "slot": j,
                    "adapter": adapter,
                    "length": w.length,
                    "longest": w.longest,
                    "mode": kind,
                    "seconds": dt,
                    "peak": torch.cuda.max_memory_allocated(),
                    "mismatch": int(delta.ne(0).sum()),
                    "relative": float(delta.norm() / ref.norm()),
                    "max_abs": float(delta.abs().max()),
                    "grad_sha": hashlib.sha256(
                        flat.detach().cpu().numpy().tobytes()
                    ).hexdigest(),
                }
                print(json.dumps(row), file=f, flush=True)
                print(
                    "CHECK",
                    rank,
                    k,
                    j,
                    w.length,
                    kind,
                    round(dt, 3),
                    row["mismatch"],
                    row["relative"],
                    flush=True,
                )
    dist.destroy_process_group()


if __name__ == "__main__":
    assert __debug__
    root = Path(sys.argv[1])
    scope = sys.argv[2]
    assert scope in ("probe", "all")
    modes = sys.argv[3].split(",")
    if len(sys.argv) == 5:
        worker(root, int(sys.argv[4]), scope, modes)
    else:
        devs = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        assert devs == list("012367")
        root.mkdir(parents=True)
        children = [
            subprocess.Popen(
                [
                    sys.executable,
                    "-um",
                    "experiments.p32_probe",
                    *sys.argv[1:],
                    str(rank),
                ],
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=d),
            )
            for rank, d in enumerate(devs)
        ]
        rc = [p.wait() for p in children]
        assert not any(rc), rc
