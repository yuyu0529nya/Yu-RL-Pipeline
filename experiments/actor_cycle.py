"""Time actual collection, scoring, grouping and updates with a common HF sampler."""

import json
import tempfile
import time

import torch
import torch.distributed as dist
from transformers import AutoTokenizer

from experiments.actor_bench import make_step
from experiments.actor_data import (
    K,
    arguments,
    digest,
    generate,
    load_model,
    prompts,
    rewards,
)
from tau2_rl_pipeline.policy import advantages


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


def collect(model, tok, x, rows, share):
    model.eval()
    groups, ids, scores, logps = [], [], [], []
    for i, b in enumerate(x.split(4)):
        y, lp = generate(model, b, share, 137 + i)
        correct = rewards(tok, y, [row[3] for row in rows[4 * i : 4 * i + 4]])
        scores.extend(correct)
        ids.append(y)
        logps.append(lp)
        for j, prefix in enumerate(b):
            sl = slice(j * K, (j + 1) * K)
            if 0 < sum(correct[sl]) < K:
                a = advantages(
                    torch.tensor(correct[sl], device=x.device, dtype=torch.float32)
                )
                groups.append(
                    (
                        torch.cat([prefix.expand(K, -1), y[sl]], 1),
                        lp[sl],
                        a[:, None].expand_as(lp[sl]),
                    )
                )
    return groups, torch.cat(ids), scores, torch.cat(logps)


def train(model, step, groups):
    model.train()
    for group in groups:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            step(*group)
        torch.cuda.synchronize()


def run(a):
    tape = json.loads((a.out / "tape.json").read_text())
    assert tape["adapter"] == digest(a.adapter / "adapter_model.safetensors")
    samples = tape["samples"]
    tok = AutoTokenizer.from_pretrained(a.model)
    rows = prompts(a, tok)[0][: len(samples)]
    x = torch.tensor([row[2] for row in rows], device="cuda")
    truth = torch.tensor([s["tokens"] for s in samples], device="cuda").flatten(0, 1)
    old = torch.tensor([s["old"] for s in samples], device="cuda").flatten(0, 1)
    model = load_model(a).eval()
    params = [p for p in model.parameters() if p.requires_grad]
    base = [p.detach().clone() for p in params]

    def reset():
        with torch.no_grad():
            for p, b in zip(params, base):
                p.copy_(b)
                p.grad = None

    with (a.out / (a.label + ".jsonl")).open("x") as f:
        for arm, share in [
            ("verl-4", False),
            ("tree-4", False),
            ("slime-1", False),
            ("slime-4", False),
            ("tree-4", True),
        ]:
            print("start", arm, share, flush=True)
            reset()
            step, _ = make_step(arm, model, params)
            generate(model.eval(), x[:4], share, 1)
            warm = (
                torch.cat([x[0].expand(K, -1), truth[:K]], 1),
                old[:K],
                torch.ones_like(old[:K]),
            )
            train(model, step, [warm] * 2)
            reset()
            step, _ = make_step(arm, model, params)
            start = stamp()
            groups, ids, scores, lp = collect(model, tok, x, rows, share)
            middle = stamp()
            train(model, step, groups)
            end = stamp()
            same = (ids == truth).all(-1).sum().item()
            if not share:
                assert same == len(ids) and torch.equal(old, lp)
                assert scores == [r for s in samples for r in s["reward"]]
            else:
                assert scores == [r for s in samples for r in s["shared_reward"]]
            row = {
                "arm": arm,
                "shared_rollout": share,
                "collection_s": middle - start,
                "updates_s": end - middle,
                "total_s": end - start,
                "updates": len(groups),
                "hits": sum(scores),
                "same_sequences": same,
                "completions": len(ids),
                "tape_sha": digest(a.out / "tape.json"),
            }
            print(row, flush=True)
            print(json.dumps(row), file=f, flush=True)


if __name__ == "__main__":
    p = arguments()
    p.add_argument("--label", default="cycle")
    with tempfile.TemporaryDirectory() as tmp:
        dist.init_process_group(
            "nccl", init_method="file://" + tmp + "/store", world_size=1, rank=0
        )
        try:
            run(p.parse_args())
        finally:
            dist.destroy_process_group()
