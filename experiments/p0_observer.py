"""Read-only snapshots via veRL's external_lib and PyTorch optimizer hooks."""

import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from torch.optim.optimizer import (
    register_optimizer_step_post_hook,
    register_optimizer_step_pre_hook,
)

out = Path(os.environ["P0_DUMP"])
steps = 0
points = {1, 2, 8, 9, 16, 24, 25, 32, 40, 48, 49, 56, 64, 72, 73, 80, 88, 96, 97, 104}


if os.getenv("R2_PROBES"):
    points = set(range(1, int(os.environ["R2_PROBES"]) + 1))


def frame():
    f = sys._getframe(1)
    while f:
        if f.f_code.co_name == "update_policy" and "mini_batch" in f.f_locals:
            return f.f_locals
        f = f.f_back
    return None


def record(optim, pre):
    global steps
    loc = frame()
    if loc is None:
        return
    if pre:
        steps += 1
    if steps not in points:
        return
    model = loc["self"].actor_module
    names = {id(p): name for name, p in model.named_parameters()}
    values = []
    for group in optim.param_groups:
        for p in group["params"]:
            if not p.requires_grad:
                continue
            v = {
                "name": names.get(id(p), ""),
                "value": p.detach().cpu().clone(),
                "fqns": list(getattr(p, "_fqns", [])),
                "sizes": list(getattr(p, "_numels", [])),
            }
            if pre:
                v["grad"] = (
                    p.grad.detach().cpu().clone() if p.grad is not None else None
                )
            values.append(v)
    result = {"step": steps, "params": values}
    if pre:
        batch = loc["mini_batch"].batch
        result["data"] = {
            k: batch[k].detach().cpu().clone()
            for k in (
                "input_ids",
                "responses",
                "attention_mask",
                "response_mask",
                "advantages",
            )
            if k in batch
        }
    tag = "pre" if pre else "post"
    torch.save(result, out / f"{steps}-{dist.get_rank()}-{tag}.pt")


def before(optim, args, kwargs):
    record(optim, True)


def after(optim, args, kwargs):
    record(optim, False)


hooks = (
    register_optimizer_step_pre_hook(before),
    register_optimizer_step_post_hook(after),
)
