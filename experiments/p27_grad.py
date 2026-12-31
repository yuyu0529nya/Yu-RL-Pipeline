"""Replay the native HSDP actor's complete batch at its pre-update weights."""

import json
import os

import torch
import torch.distributed as dist
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM

from experiments import p0_shards as shards
from experiments.p0_grad import compare
from experiments.p15_order import combine
from experiments.p25_precision import match_shape
from experiments.p25_split import OrderedGrad, initialize
from experiments.p27_loss import backward
from experiments.p27_task import (
    CAP,
    LOG,
    OUT,
    ROOT,
    WIDTH,
    fields,
    read,
    reward,
    tokenizer,
)
from experiments.r2_stats import save


def verify(pre, batch, labels, k, bank, t):
    x = batch["input_ids"]
    mask = batch["response_mask"]
    assert x.shape == (96, WIDTH + CAP) and torch.equal(
        x[:, WIDTH:], batch["responses"]
    )
    assert torch.equal(mask, batch["attention_mask"][:, WIDTH:])
    assert torch.equal(mask, torch.arange(CAP)[None, :] < mask.sum(1, keepdim=True))
    assert torch.equal(
        x[:, :WIDTH] != 151643, batch["attention_mask"][:, :WIDTH].bool()
    )
    scores = torch.tensor([reward(r[1]) for r in labels], dtype=torch.float).view(24, 4)
    expected = (
        (scores - scores.mean(dim=1, keepdim=True))
        / (scores.std(dim=1, keepdim=True) + 1e-6)
    ).reshape(96, 1) * mask
    error = (expected - batch["advantages"]).abs().max().item()
    assert error < 1e-5
    for j, n in enumerate(mask.sum(1).tolist()):
        pos, result, text = labels[j]
        assert pos == (k - 1) * 24 + j // 4
        row = bank[pos]
        assert x[j, :WIDTH].tolist() == [151643] * (WIDTH - len(row["x"])) + row["x"]
        ids = x[j, WIDTH : WIDTH + n].tolist()
        assert 0 < n <= CAP and (n == CAP or ids[-1] in (151643, 151645))
        assert (
            t.decode(ids, skip_special_tokens=True) == text
            and fields(text, row["gold"], t) == result
        )
    return error


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.use_deterministic_algorithms(True)
    dist.init_process_group("nccl")
    assert dist.get_world_size() == 6
    shards.DUMP = LOG / "shards"
    base = AutoModelForCausalLM.from_pretrained(
        os.environ["MODEL"], dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    base.to(torch.bfloat16)
    base.enable_input_require_grads()
    model = (
        PeftModel.from_pretrained(base, str(shards.BASE), is_trainable=True)
        .cuda()
        .train()
    )
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    named = {
        n.replace(".default.", "."): p
        for n, p in model.named_parameters()
        if p.requires_grad
    }
    assert sum(p.numel() for p in named.values()) == 2523136
    from types import SimpleNamespace

    rep = SimpleNamespace(model=model, params=list(named.values()), rank=rank)
    initialize(rep)
    d = ROOT / "gradient"
    labels = [json.loads(l) for l in (d / "scores.jsonl").read_text().splitlines()]
    assert len(labels) == 24 * 96
    if rank == 0:
        tok = tokenizer()
        train = read(LOG / "271000.json")["train"]
        initial = shards.fingerprint(load_file(shards.BASE / shards.KEY))
        rows = []
    for k in range(1, 25):
        pre, grad, batch = shards.join(k, "pre")
        y = labels[(k - 1) * 96 : k * 96]
        if rank == 0:
            assert shards.fingerprint(pre) == initial
            post = shards.join(k, "post")[0]
            initial = shards.fingerprint(post)
            if k in [20, 24]:
                assert initial == shards.fingerprint(
                    load_file(d / f"global_step_{k}/actor/lora_adapter" / shards.KEY)
                )
            error = verify(pre, batch, y, k, train, tok)
        assert pre.keys() == named.keys()
        with torch.no_grad():
            for key, p in named.items():
                p.copy_(pre[key])
        target = torch.cat([grad[n].flatten() for n in named])
        slots = []
        parts = {}
        for j in range(24):
            h = [reward(r[1]) for r in y[j * 4 : j * 4 + 4]]
            if len(set(h)) == 1:
                continue
            slots.append(j)
            if j // 4 != rank:
                continue
            ids = [
                batch["input_ids"][
                    i, : WIDTH + int(batch["response_mask"][i].sum())
                ].tolist()
                for i in range(j * 4, j * 4 + 4)
            ]
            model.zero_grad(set_to_none=True)
            backward(rep, (ids, h))
            parts[j] = torch.cat([p.grad.flatten() for p in rep.params])
        flat = combine(parts, slots, rep.params).div_(6)
        # Independently exercise the cross-device tail branch once per batch.
        # Feed identical token IDs and verify its effect on the full gradient.
        if slots:
            j = slots[-1]
            parts.pop(j, None)
            ranks = [0, 1, 2, 3]
            if rank in ranks:
                ids = [
                    batch["input_ids"][
                        i, : WIDTH + int(batch["response_mask"][i].sum())
                    ].tolist()
                    for i in range(j * 4, j * 4 + 4)
                ]
                h = [reward(r[1]) for r in y[j * 4 : j * 4 + 4]]
                model.zero_grad(set_to_none=True)
                with match_shape(rep), OrderedGrad(rep, ranks) as collector:
                    backward(rep, (ids, h), rank, 4)
                if rank == 0:
                    parts[j] = collector.flat()
        tail = combine(parts, slots, rep.params).div_(6)
        if not rank:
            norm = flat.norm().item()
            delta = int((tail != flat).sum().item())
            tail.mul_(min(1.0, 1.0 / (tail.norm().item() + 1e-6)))
            check = compare(target, tail.cpu())
            # Native optimizer pre-hook sees the already-clipped gradient.
            flat.mul_(min(1.0, 1.0 / (norm + 1e-6)))
            info = compare(target, flat.cpu())
            rows.append(
                {
                    "step": k,
                    "mixed": len(slots),
                    "elements": target.numel(),
                    "tokens": int(batch["response_mask"].sum()),
                    "adv_error": error,
                    "target": target.double().norm().item(),
                    "raw_norm": norm,
                    "split_changed": delta,
                    "split_cos": check["cos"],
                    "split_rel": check["rel"],
                    **info,
                    "post": initial,
                }
            )
            print("CHECK", k, len(slots), info["cos"], info["rel"], flush=True)
            save(OUT / "gradient.csv", rows)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
