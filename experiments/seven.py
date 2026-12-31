"""Six synchronized Qwen2.5-7B LoRA replicas on one frozen vLLM rollout."""

import gc
import json
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from experiments.actor_data import arguments, digest
from experiments.six_cycle import ActorDDP, flatten
from experiments.six_rollout import initialize, sha, sync
from experiments.upstream_actors import slime_update, verl_update
from tau2_rl_pipeline.policy import (
    advantages,
    response_log_probs,
    token_loss,
    tree_log_probs,
)
from tau2_rl_pipeline.ragged import packed_log_probs, trie_log_probs


def materialize(prefix, r, device):
    lengths = list(map(len, r["y"]))
    width = max(lengths)

    def padded(seqs, fill):
        return torch.tensor(
            [list(row) + [fill] * (width - len(row)) for row in seqs], device=device
        )

    tokens = padded(r["y"], 151643)
    x = torch.cat([torch.tensor(prefix, device=device).expand(4, -1), tokens], 1)
    lp = padded(r["old"], 0.0)
    mask = padded([[1.0] * n for n in lengths], 0.0)
    reward = torch.tensor(
        [s[2] for s in r["scores"]], device=device, dtype=torch.float32
    )
    adv = advantages(reward)[:, None].expand_as(lp)
    return x, lp, adv, mask, lengths


def make_step(model, params, name):
    opt = torch.optim.AdamW(params, lr=1e-5, weight_decay=0.0)
    if name.startswith(("verl", "slime")):
        fn = verl_update if name.startswith("verl") else slime_update
        update = fn(model, opt, int(name[-1]))
        return lambda x, lp, adv, m, lengths: update(x, lp, adv, m), opt

    def step(x, lp, adv, m, lengths):
        width = lp.size(1)
        if name in ("trie", "trie-ckpt"):
            new = trie_log_probs(model, x, lengths, width)
        elif name == "padded":
            new = tree_log_probs(model, x, width)
        elif name == "selected":
            new = response_log_probs(model, x, width, True)
        elif name in ("packed", "fast", "bucket"):
            new = packed_log_probs(model, x, lengths, width)
        else:
            raise ValueError(name)
        loss = token_loss(new, lp, adv)
        ((loss * m).sum(1) / m.sum(1)).mean().backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

    return step, opt


@torch.no_grad()
def validate(model, batches):
    model.eval()
    values = []
    for x, gold, idx in batches:
        logits = (
            model(input_ids=x, use_cache=False, logits_to_keep=gold.numel())
            .logits[0]
            .float()
        )
        nll = torch.nn.functional.cross_entropy(logits, gold, reduction="sum")
        values.append(
            [idx, gold.numel(), int((logits.argmax(-1) == gold).sum()), nll.item()]
        )
    model.train()
    return values


def validation_data(valid, rank, world, tok):
    result = []
    for idx in range(rank, len(valid), world):
        row = valid[idx]
        text = json.dumps(row["gold"], ensure_ascii=False)
        assert text.startswith('{"name": "')
        target = tok.encode(
            text[len('{"name": "') :] + "\n</tool_call>", add_special_tokens=False
        )
        result.append(
            (
                torch.tensor([row["x"] + target[:-1]], device="cuda"),
                torch.tensor(target, device="cuda"),
                idx,
            )
        )
    return result


def main(a):
    rank, world = initialize()
    assert world == 6
    tape = Path(a.calls)
    requests = json.loads((tape / "requests.json").read_text())
    files = sorted(tape.glob("rank*.json"))
    answers = [s for file in files for s in json.loads(file.read_text())["samples"]]
    assert sorted(g["idx"] for g in answers) == list(range(576))
    groups = {
        s["idx"]: s
        for s in sorted(answers, key=lambda s: s["idx"])
        if 0 < sum(q[2] for q in s["scores"]) < 4
    }
    # Fresh generations may leave a short tail. Exclude only incomplete batches.
    keep = len(groups) // world * world
    assert keep >= world
    ids = list(groups)[:keep]

    def prefix(i):
        return requests["train"][i]["x"]

    def cost(i):
        return len(prefix(i)) + sum(len(y) - 1 for y in groups[i]["y"])

    batch = {i: materialize(prefix(i), groups[i], "cuda") for i in ids}
    tok = AutoTokenizer.from_pretrained(a.model)
    valid = validation_data(requests["valid"], rank, world, tok)
    set_seed(271)
    base = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda()
    base.config.use_cache = False
    base = get_peft_model(
        base,
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    model = ActorDDP(base, device_ids=[rank], broadcast_buffers=False)
    params = [p for p in model.parameters() if p.requires_grad]
    initial = [p.detach().clone() for p in params]
    start_weights = flatten(params).clone()

    def reset():
        with torch.no_grad():
            for p, v in zip(params, initial):
                p.grad = None
                p.copy_(v)

    meta = {
        "rank": rank,
        "world": world,
        "gpu": int(os.environ["CUDA_VISIBLE_DEVICES"].split(",")[rank]),
        "tape": [digest(f) for f in [tape / "requests.json", *files]],
        "n_params": start_weights.numel(),
        "init_sha": sha(start_weights),
        "before": validate(base, valid),
    }
    arms = a.arms.split(",")
    with (a.out / f"rank{rank}.jsonl").open("x") as f:
        for rep in range(a.reps):
            refs = {}
            order = ids.copy()
            rng = random.Random(271 + rep)
            rng.shuffle(order)
            for arm in arms:
                gc.collect()
                torch.cuda.empty_cache()
                reset()
                ckpt = arm not in ("fast", "bucket", "trie", "verl-fast1")
                if ckpt:
                    base.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
                else:
                    base.gradient_checkpointing_disable()
                local = order[rank::world]
                if arm in (
                    "bucket",
                    "trie",
                    "trie-ckpt",
                    "verl-bucket4",
                    "verl-fast1",
                    "slime-bucket1",
                ):
                    sorted_ids = sorted(order, key=cost)
                    chunks = [
                        sorted_ids[i : i + world] for i in range(0, len(order), world)
                    ]
                    random.Random(501 + rep).shuffle(chunks)
                    local = [g[(rank + i) % world] for i, g in enumerate(chunks)]
                if rank == 0:
                    print("warm", arm, rep, flush=True)
                step, opt = make_step(model, params, arm)
                for i in (max(ids, key=cost), local[0]):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        step(*batch[i])
                reset()
                del step, opt
                step, opt = make_step(model, params, arm)
                torch.cuda.reset_peak_memory_stats()
                start = sync()
                ends = []
                for i in local:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        step(*batch[i])
                    torch.cuda.synchronize()
                    ends.append(time.time())
                end = sync()
                peak = torch.cuda.max_memory_allocated() / 2**20
                delta = flatten(params) - start_weights
                assert delta.isfinite().all() and delta.norm() > 0
                row = {
                    **meta,
                    "arm": arm,
                    "rep": rep,
                    "checkpoint": ckpt,
                    "ids": local,
                    "tokens": sum(sum(batch[i][-1]) for i in local),
                    "start": start,
                    "step_ends": ends,
                    "end": end,
                    "peak_mib": peak,
                    "delta_sha": sha(delta),
                    "norm": delta.norm().item(),
                    "after": validate(base, valid),
                }
                if rank == 0:
                    refs[arm] = delta.cpu().double()
                    row["cos"] = {
                        k: torch.nn.functional.cosine_similarity(
                            refs[arm], v, dim=0
                        ).item()
                        for k, v in refs.items()
                    }
                    print(
                        "result",
                        arm,
                        rep,
                        round(end - start, 3),
                        round(peak),
                        flush=True,
                    )
                print(json.dumps(row), file=f, flush=True)
                del step, opt, delta
            arms = arms[2:] + arms[:2]


if __name__ == "__main__":
    p = arguments()
    p.add_argument("--calls", required=True)
    p.add_argument("--arms", default="verl4,selected,padded,packed,fast,bucket")
    p.add_argument("--reps", type=int, default=3)
    try:
        main(p.parse_args())
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
