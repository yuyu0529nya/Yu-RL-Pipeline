"""Synchronized single-node rollout on disjoint batches, including reward and old logp."""

import gc
import hashlib
import json
import os
import time

import torch
import torch.distributed as dist
from transformers import AutoTokenizer, GenerationConfig

from experiments.actor_data import (
    K,
    L,
    R,
    arguments,
    digest,
    generate,
    load_model,
    prompts,
    rewards,
)


def initialize():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    return rank, dist.get_world_size()


def sync():
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.synchronize()
    return time.time_ns() / 1e9


def sha(tensor):
    return hashlib.sha256(
        tensor.detach().contiguous().cpu().numpy().tobytes()
    ).hexdigest()


@torch.no_grad()
def native(model, x, seed):
    # Transformers samples K independent full histories. Include the old-policy
    # log probabilities needed downstream, without another model pass.
    cfg = GenerationConfig(
        do_sample=True,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        num_return_sequences=K,
        max_new_tokens=R,
        min_new_tokens=R,
        use_cache=True,
        pad_token_id=151643,
        return_dict_in_generate=True,
        output_scores=True,
    )
    torch.cuda.manual_seed(seed)
    out = model.generate(
        input_ids=x, attention_mask=torch.ones_like(x), generation_config=cfg
    )
    y = out.sequences[:, L:]
    assert y.shape == (len(x) * K, R)
    lp = torch.stack(
        [
            z.float().log_softmax(-1).gather(1, y[:, i : i + 1]).squeeze(1)
            for i, z in enumerate(out.scores)
        ],
        1,
    )
    return y, lp


def dataset(a):
    tok = AutoTokenizer.from_pretrained(a.model)
    train, valid = prompts(a, tok)
    assert len(train) >= 192
    return tok, train[:192], valid


def batch_inputs(rows, rank, world):
    # 3 draws from each of the same 192 prompts. Contiguous, fixed global order.
    assert 576 % world == 0
    n = 576 // world
    sub = (rows * 3)[rank * n : (rank + 1) * n]
    return torch.tensor([v[2] for v in sub], device="cuda"), [v[3] for v in sub]


def sample(model, tok, x, gold, arm, rep, offset):
    mode, batch = arm.split("-")
    batch = int(batch)
    assert len(x) % batch == 0
    ys, lps, scores = [], [], []
    for i in range(0, len(x), batch):
        seed = 137 + rep * 10000 + offset + i
        b = x[i : i + batch]
        if mode == "hf":
            y, lp = native(model, b, seed)
        else:
            assert mode in ("shared", "repeat")
            y, lp = generate(model, b, mode == "shared", seed)
        scores.extend(rewards(tok, y, gold[i : i + batch]))
        ys.append(y)
        lps.append(lp)
    return (
        torch.cat(ys).view(-1, K, R),
        torch.cat(lps).view(-1, K, R),
        torch.tensor(scores, device="cuda").view(-1, K),
    )


def main(a):
    rank, world = initialize()
    tok, rows, _ = dataset(a)
    x, gold = batch_inputs(rows, rank, world)
    model = load_model(a).eval()
    arms = a.arms.split(",")
    metadata = {
        "rank": rank,
        "world": world,
        "gpu": int(os.environ["CUDA_VISIBLE_DEVICES"].split(",")[rank]),
        "adapter": digest(a.adapter / "adapter_model.safetensors"),
        "prompt_sha": sha(x),
        "model": os.path.basename(a.model),
    }
    with (a.out / f"rank{rank}.jsonl").open("x") as stream:
        for rep in range(a.reps):
            for arm in arms:
                batch = int(arm.split("-")[1])
                sample(model, tok, x[:batch], gold[:batch], arm, 100, 0)
                gc.collect()
                torch.cuda.reset_peak_memory_stats()
                t0 = sync()
                y, lp, score = sample(model, tok, x, gold, arm, rep, len(x) * rank)
                t1 = sync()
                peak = torch.cuda.max_memory_allocated() / 2**20
                assert lp.isfinite().all() and (lp <= 0).all()
                mixed = ((score.sum(1) > 0) & (score.sum(1) < K)).sum().item()
                obj = dict(
                    **metadata,
                    arm=arm,
                    rep=rep,
                    start=t0,
                    end=t1,
                    peak_mib=peak,
                    tokens=y.numel(),
                    hits=score.sum().item(),
                    mixed=mixed,
                    output_sha=sha(y),
                    logp_sha=sha(lp),
                    scores=score.tolist(),
                    ids=y.tolist(),
                )
                print(json.dumps(obj), file=stream, flush=True)
                if rank == 0:
                    print(
                        "rollout", arm, rep, round(t1 - t0, 3), round(peak), flush=True
                    )
                del y, lp, score
            arms = arms[2:] + arms[:2]


if __name__ == "__main__":
    p = arguments()
    p.add_argument("--arms", default="hf-4,repeat-4,shared-4,hf-16,shared-16")
    p.add_argument("--reps", type=int, default=3)
    try:
        main(p.parse_args())
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
