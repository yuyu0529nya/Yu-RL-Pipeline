"""Concurrent controls and response shards. No timing from this check enters online metrics."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from experiments.p25_plan import ROOT, load

CASES = [(1, 22), (13, 6), (16, 11), (4, 0)]


def ablate(stage):
    """Recreate the two rejected precision modes only in isolated probes."""
    if stage not in ("grad2", "grad3"):
        return
    from contextlib import nullcontext

    import torch

    from experiments import p25_precision, p25_split

    if stage == "grad2":
        p25_precision.match_shape = nullcontext
        return

    # Intermediate revision kept high precision inside dW, even after the
    # operands were reassembled to full size. Compare to the eventual fix.
    def hook(self, mod, args, y):
        if not torch.is_grad_enabled() or not y.requires_grad:
            return
        x = args[0].detach().to(torch.bfloat16)
        weight = mod.weight

        def save(dy):
            assert id(weight) not in self.tickets
            self.tickets.add(id(weight))
            rows = self.gather(x)
            delta = self.gather(dy)
            if self.mine:
                self.grads[id(weight)] = torch.mm(delta.T, rows).to(weight.dtype)

        y.register_hook(save)

    p25_split.OrderedGrad.hook = hook


def worker(folder, rank):
    import torch
    import torch.distributed as dist
    from safetensors.torch import load_file

    from experiments.long_live import TrainingReplica
    from experiments.p25_split import initialize, split

    ablate(folder.name)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args = SimpleNamespace(
        hf_checkpoint=os.environ["MODEL"],
        response_limit=2048,
        world=6,
        out=str(folder),
        adapter="long/adapter",
        native_dense=True,
    )
    rep = TrainingReplica(rank, "file://" + str((folder / "init").resolve()), args)
    initialize(rep)
    print("GROUPS", rank, flush=True)
    bank = load(Path("results/long/rows.json"))["train"]
    records = [
        json.loads(r) for r in (ROOT / "base" / "steps.jsonl").read_text().splitlines()
    ]
    output = []
    cases = CASES
    if folder.name == "all_groups":
        cases = [
            (r["step"], i)
            for r in records
            for i, (_, scores, _, _) in enumerate(r["samples"])
            if 0 < sum(scores) < 4
        ]
    for step, slot in cases:
        weights = load_file(
            (ROOT / "base" / f"v{step - 1}" / "adapter_model.safetensors")
            if step > 1
            else Path("long/adapter/adapter_model.safetensors")
        )
        with torch.no_grad():
            for key, w in rep.model.named_parameters():
                if w.requires_grad:
                    w.copy_(weights[key.replace(".default.", ".")])
        idx, h, ys, _ = records[step - 1]["samples"][slot]
        group = ([[*bank[idx]["x"], *y] for y in ys], h)
        assert 0 < sum(h) < 4
        dist.barrier()
        if rank < 4:
            flat, tr, traffic = split(rep, 0, group, [0, 1, 2, 3])
        else:
            tr = rep.backward(0, [group], True)
            flat = rep.flat_gradient()
            traffic = 0
        dense = torch.empty_like(rep.flat_gradient())
        if rank == 4:
            dense.copy_(flat)
        dist.broadcast(dense, src=4)
        partial = rep.flat_gradient() if rank < 4 else torch.zeros_like(dense)
        dist.all_reduce(partial)
        if rank in (0, 5):

            def difference(v, dense=dense):
                return {
                    "mismatch": int((v != dense).sum().item()),
                    "relative": float((v - dense).norm() / dense.norm()),
                    "max": float((v - dense).abs().max()),
                    "cos": float(
                        torch.nn.functional.cosine_similarity(
                            v.double(), dense.double(), dim=0
                        )
                    ),
                }

            a = difference(flat)
            b = difference(partial)
            print("GRAD", rank, step, a, b, flush=True)
            if rank == 0 and a["mismatch"]:
                pos = 0
                for name, w in rep.model.named_parameters():
                    if not w.requires_grad:
                        continue
                    d = (
                        (dense[pos : pos + w.numel()] != flat[pos : pos + w.numel()])
                        .sum()
                        .item()
                    )
                    if d:
                        print("WEIGHT", name, d, flush=True)
                    pos += w.numel()
        output.append(
            {
                "rank": rank,
                "step": step,
                "slot": slot,
                "elapsed": tr[1] - tr[0],
                "traffic": traffic,
                "params": dense.numel(),
                "ordered": a if rank in (0, 5) else {},
                "sum": b if rank in (0, 5) else {},
            }
        )
    (folder / f"{rank}.json").write_text(json.dumps(output, indent=2))
    dist.destroy_process_group()


def launch(folder):
    folder.mkdir(parents=True, exist_ok=False)
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(devices) == 6
    jobs = []
    for i, gpu in enumerate(devices):
        with (folder / f"{i}.log").open("x") as log:
            jobs.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "experiments.p25_gradient",
                        "worker",
                        str(folder),
                        str(i),
                    ],
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            )
    codes = [p.wait() for p in jobs]
    print(codes, flush=True)
    if any(codes):
        raise RuntimeError(codes)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(Path(sys.argv[2]), int(sys.argv[3]))
    else:
        launch(ROOT / sys.argv[1])
