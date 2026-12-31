"""Compare full-batch and sharded activation paths; isolated diagnostic only."""

import json
import os
import subprocess
import sys
from pathlib import Path

from experiments.p25_plan import ROOT, load

DIM = [
    [(3584, 3584), (512, 3584), (8, 3584), (3584, 8)],
    [(18944, 3584), (3584, 18944)],
    [(152064, 3584)],
]


def linear(rank, folder):
    import torch

    torch.manual_seed(271000)
    torch.use_deterministic_algorithms(True)
    d = {"dtype": torch.bfloat16, "device": "cuda"}
    log = []
    for n, k in DIM[rank]:
        w = torch.randn((n, k), **d)
        for label, mat in [("fw", w.T), ("bw", w)]:
            x = torch.randn((11264, mat.size(0)), **d)
            ref = x @ mat
            findings = {}
            for reduce in [True, False]:
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (
                    reduce
                )
                for m in (2816, 5632, 8448):
                    c = x[:m] @ mat
                    findings[f"{m}-{int(reduce)}"] = int((ref[:m] != c).sum().item())
                    del c
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
            print(n, k, label, findings, flush=True)
            log.append([n, k, label, findings])
            del x, ref
        del w
    (folder / f"mm{rank}.json").write_text(json.dumps(log))


def activation(rank, folder):
    from types import SimpleNamespace

    import torch

    from experiments.long_live import TrainingReplica
    from experiments.p25_split import loss_shard

    torch.use_deterministic_algorithms(True)
    rep = TrainingReplica(
        0,
        "file://" + str((folder / f"init{rank}").resolve()),
        SimpleNamespace(
            hf_checkpoint=os.environ["MODEL"],
            response_limit=2048,
            world=1,
            out=str(folder),
            adapter="long/adapter",
            native_dense=True,
        ),
    )
    bank = load(Path("results/long/rows.json"))["train"]
    first = json.loads((ROOT / "base/steps.jsonl").read_text().splitlines()[0])
    i, h, ys, _ = first["samples"][22]
    group = ([[*bank[i]["x"], *y] for y in ys], h)
    record = {}
    diffs = []
    baseline = True
    seen = set()

    def check(key, v):
        if key in seen:
            return
        seen.add(key)
        sample = v.detach()[0, :512].contiguous()
        if baseline:
            record[key] = sample.cpu()
        else:
            orig = record[key].cuda()
            n = int((sample != orig).sum().item())
            if n:
                diffs.append(
                    [
                        key,
                        n,
                        sample.numel(),
                        float((sample.float() - orig.float()).abs().max()),
                    ]
                )

    def hook(key, mod, args, output):
        if key == "rope":
            check(key, output[0])
            return
        v = output if torch.is_tensor(output) else output[0]
        check(key, v)
        if v.requires_grad:

            def capture(dy):
                check(key + "-grad", dy)

            v.register_hook(capture)

    from functools import partial

    m = rep.model.get_base_model()
    m.model.rotary_emb.register_forward_hook(partial(hook, "rope"))
    for i in (0, 1, 27):
        for name, mod in m.model.layers[i].named_modules():
            if ".base_layer" in name or name in (
                "",
                "input_layernorm",
                "self_attn.k_proj",
                "self_attn",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
                "post_attention_layernorm",
            ):
                mod.register_forward_hook(partial(hook, str(i) + "." + name))
    m.model.norm.register_forward_hook(partial(hook, "norm"))
    rep.backward(0, [group], True)
    baseline = False
    seen.clear()
    rep.optim.zero_grad(set_to_none=True)
    if rank == 5:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    loss_shard(rep, group, 0, 2 if rank == 4 else 4)
    print("DIFF", rank, diffs[:7], flush=True)
    (folder / f"act{rank}.json").write_text(json.dumps(diffs, indent=2))
    torch.distributed.destroy_process_group()


def main():
    folder = ROOT / sys.argv[1]
    if len(sys.argv) > 2:
        r = int(sys.argv[2])
        (linear if r < 3 else activation)(r, folder)
        return
    folder.mkdir(exist_ok=False)
    jobs = []
    for r, gpu in enumerate(os.environ["CUDA_VISIBLE_DEVICES"].split(",")):
        with (folder / f"{r}.log").open("x") as f:
            jobs.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "experiments.p25_diagnose",
                        sys.argv[1],
                        str(r),
                    ],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                )
            )
    codes = [j.wait() for j in jobs]
    print(codes)
    assert not any(codes)


if __name__ == "__main__":
    main()
