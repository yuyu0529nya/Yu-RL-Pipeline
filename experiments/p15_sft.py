"""Matched 40-step dialogue continuation from each fixed policy, six L40S."""

import json
import os
import random
import time
from pathlib import Path

from experiments.p15_air import ARMS, DEMOS, EPOCHS, LR, PLAN
from experiments.p15_stats import OUT, ROOT, SEEDS, digest
from experiments.r2_long import eval_policies
from experiments.r2_stats import save


def checkpoint(arm, seed):
    if arm == "initial":
        return Path("long/adapter")
    if arm in ("mix", "det", "bat"):
        return ROOT / f"{arm}{seed - 271000}/v200"
    if arm == "ipc":
        return Path("results/p1") / f"ipc{seed - 271000}/v200"
    return next(
        p for a, k, p in eval_policies("nll") if a == f"{arm}_{seed}" and k == 200
    )


def itinerary(seed):
    order = []
    for i in range(EPOCHS):
        indices = list(range(120))
        random.Random(seed + i).shuffle(indices)
        order.extend(indices)
    return order


def train():
    import torch
    import torch.distributed as dist
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.use_deterministic_algorithms(True)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    assert dist.get_world_size() == 6
    plan = json.loads(PLAN.read_text())
    for file in (Path(__file__), DEMOS):
        assert digest(file) == plan["sha256"][file.name]
    demos = json.loads(DEMOS.read_text())
    assert len(demos) == 120
    base = AutoModelForCausalLM.from_pretrained(
        os.environ["MODEL"], dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(torch.bfloat16)
    base.enable_input_require_grads()
    model = (
        PeftModel.from_pretrained(base, "long/adapter", is_trainable=True)
        .cuda()
        .train()
    )
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    params = {
        n.replace(".default.", "."): p
        for n, p in model.named_parameters()
        if p.requires_grad
    }
    assert sum(p.numel() for p in params.values()) == 2523136
    root = ROOT / "sft"
    if rank == 0:
        root.mkdir()
    dist.barrier()
    runs = []
    audit = []
    for ix, seed in enumerate(SEEDS):
        order = itinerary(seed)
        for arm in ARMS[ix:] + ARMS[:ix]:
            name = f"{arm}_{seed}"
            path = checkpoint(arm, seed) / "adapter_model.safetensors"
            weights = load_file(path)
            assert weights.keys() == params.keys()
            with torch.no_grad():
                for k, p in params.items():
                    p.copy_(weights[k])
            opt = torch.optim.AdamW(params.values(), lr=LR, weight_decay=0.0)
            torch.manual_seed(seed)
            torch.cuda.synchronize()
            dist.barrier()
            t0 = time.perf_counter()
            for j in range(len(order) // 6):
                t = time.perf_counter()
                example = demos[order[6 * j + rank]]
                ids = torch.tensor(example["ids"], device="cuda")
                positions = torch.tensor(example["labels"], device="cuda")
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    # Token labels include only the model reply and its end marker.
                    hidden = base.model(
                        input_ids=ids[None, :], use_cache=False
                    ).last_hidden_state[0]
                    logits = base.get_output_embeddings()(hidden[positions - 1])
                    loss = torch.nn.functional.cross_entropy(
                        logits.float(), ids[positions]
                    )
                loss.backward()
                g = torch.cat([p.grad.flatten() for p in params.values()])
                dist.all_reduce(g)
                g.div_(6)
                for p, chunk in zip(
                    params.values(),
                    g.split([p.numel() for p in params.values()]),
                    strict=True,
                ):
                    p.grad = chunk.view_as(p)
                norm = torch.nn.utils.clip_grad_norm_(
                    params.values(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                reduced = loss.detach().clone()
                dist.all_reduce(reduced)
                torch.cuda.synchronize()
                if not rank:
                    audit.append(
                        {
                            "name": name,
                            "step": j + 1,
                            "loss": reduced.item() / 6,
                            "grad_norm": norm.item(),
                            "seconds": time.perf_counter() - t,
                        }
                    )
                del hidden, logits, loss
            dist.barrier()
            seconds = time.perf_counter() - t0
            with torch.no_grad():
                final = torch.cat([p.flatten() for p in params.values()])
                other = final.clone()
                dist.broadcast(other, 0)
                assert torch.equal(final, other)
            if rank == 0:
                model.save_pretrained(root / name, save_embedding_layers=False)
                sha = digest(root / name / "adapter_model.safetensors")
                assert sha != digest(path)
                runs.append(
                    {
                        "arm": arm,
                        "seed": seed,
                        "steps": len(order) // 6,
                        "seconds": seconds,
                        "gpu_h": seconds / 600,
                        "first_loss": audit[-40]["loss"],
                        "last_loss": audit[-1]["loss"],
                        "start": digest(path),
                        "final": sha,
                    }
                )
                save(OUT / "sft_runs.csv", runs)
                save(OUT / "sft_steps.csv", audit)
                print(
                    "SFT",
                    name,
                    round(seconds, 2),
                    round(runs[-1]["first_loss"], 3),
                    round(runs[-1]["last_loss"], 3),
                    flush=True,
                )
            dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    train()
