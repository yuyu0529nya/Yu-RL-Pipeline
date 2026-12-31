"""Live GRPO, one policy version per global batch, independent inference and training ranks."""

import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from transformers import AutoTokenizer

from experiments.actor_data import arguments, digest, generate, load_model
from experiments.six_rollout import initialize, sha, sync
from tau2_rl_pipeline.policy import token_loss, tree_log_probs
from tau2_rl_pipeline.sampling import live_plan, observe


def now():
    torch.cuda.synchronize()
    return time.time()


def receive(peer, channel, n, tag):
    buf = torch.empty(n, 37, dtype=torch.long)
    dist.recv(buf, src=peer, group=channel, tag=tag)
    return buf


def response_mask(ids):
    eos = ((ids == 151645) | (ids == 151643)).long()
    return (eos.cumsum(1) - eos) == 0


def score_names(tok, y, gold):
    valid = response_mask(y)
    ids = y.masked_fill(~valid, 151643)
    texts = tok.batch_decode(ids, skip_special_tokens=True)
    return [
        int('"' in txt and txt.split('"')[0] == gold[i // 4])
        for i, txt in enumerate(texts)
    ]


def learn(model, data, batch, dense):
    # Match veRL's one-epoch, one-minibatch on-policy ratio and sample std.
    # The denominator stays global even when zero-advantage rows are omitted.
    outcomes = batch[:, 33:].float()
    weights = (outcomes - outcomes.mean(1, keepdim=True)) / (
        outcomes.std(1, keepdim=True) + 1e-6
    )
    keep = (weights.abs().sum(1) > 0).nonzero().flatten().tolist()
    for i in range(len(batch)) if dense else keep:
        x = data[batch[i, 0]].expand(4, -1)
        y = batch[i, 1:33].view(4, 8).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = tree_log_probs(model, torch.cat((x, y), 1), 8)
            mask = response_mask(y)
            (
                token_loss(z, z.detach(), weights[i, :, None].cuda()) * mask
            ).sum().backward()
    return len(keep)


def run(a):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    rank, world = initialize()
    assert world == 6
    channel = dist.new_group(backend="gloo")
    trainers = dist.new_group([0, 1, 2])
    rows = json.loads(a.rows.read_text())
    tok = AutoTokenizer.from_pretrained(a.model)
    data = torch.tensor([i[0] for i in rows["train"]], device="cuda")
    targets = [i[1] for i in rows["train"]]
    model = load_model(a)
    params = [p for p in model.parameters() if p.requires_grad]
    start = parameters_to_vector(params).detach().clone()
    assert params and start.dtype == torch.float32
    groups = list(range(len(data)))
    assert len(groups) == 384
    refs = {}
    with (a.out / f"rank{rank}.jsonl").open("x") as log:
        for rep in range(a.reps):
            arms = a.arms.split(",")
            for arm in arms[rep % len(arms) :] + arms[: rep % len(arms)]:
                local = arm == "colocate"
                dense = arm.endswith("-all")
                parallel = arm.startswith("overlap")
                assert arm in (
                    "colocate",
                    "serial",
                    "overlap",
                    "serial-all",
                    "overlap-all",
                    "bulk",
                )
                gen = local or rank >= 3
                train = local or rank < 3
                n = 8 if local else 16
                chunk = n if local or arm == "bulk" else 8
                offset = rank * n if local else (rank % 3) * n
                vector_to_parameters(start.clone(), params)
                opt = torch.optim.AdamW(params, lr=1e-6, weight_decay=0)
                previous = sha(start)
                history = {}
                for step in range(8):
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.reset_peak_memory_stats()
                    blocks, send, events = [], [], []
                    active = 0
                    t0 = sync()
                    if a.adaptive:
                        indices = live_plan(step, rep, history)
                        batch_ids = indices[offset : offset + n]
                        xlocal = data[batch_ids]
                        gold = [targets[u] for u in batch_ids]
                    else:
                        batch_ids = list(
                            range(48 * step + offset, 48 * step + offset + n)
                        )
                    if gen:
                        model.eval()
                        for j in range(0, n, chunk):
                            begin = now()
                            i = 48 * step + offset + j
                            y, _ = generate(
                                model,
                                xlocal[j : j + chunk]
                                if a.adaptive
                                else data[i : i + chunk],
                                True,
                                39000 + rep * 1000 + i,
                            )
                            hit = score_names(
                                tok,
                                y,
                                gold[j : j + chunk]
                                if a.adaptive
                                else targets[i : i + chunk],
                            )
                            buf = torch.cat(
                                (
                                    torch.tensor(batch_ids[j : j + chunk])[:, None],
                                    y.view(chunk, 32).cpu(),
                                    torch.tensor(hit).view(chunk, 4),
                                ),
                                1,
                            )
                            blocks.append(buf)
                            if not local:
                                send.append(
                                    dist.isend(
                                        buf,
                                        dst=rank - 3,
                                        group=channel,
                                        tag=100 * step + j,
                                    )
                                )
                            events.append(["rollout", begin, now()])
                    if not local and train and not parallel:
                        blocks = [
                            receive(rank + 3, channel, chunk, 100 * step + j)
                            for j in range(0, n, chunk)
                        ]
                    if not parallel:
                        sync()
                    if train:
                        model.train()
                        for j in range(0, n, chunk):
                            if parallel:
                                blocks.append(
                                    receive(rank + 3, channel, chunk, 100 * step + j)
                                )
                            begin = now()
                            active += learn(model, data, blocks[j // chunk], dense)
                            events.append(["backward", begin, now()])
                    for request in send:
                        request.wait()
                    batch = torch.cat(blocks)
                    assert batch[:, 0].tolist() == batch_ids
                    if a.adaptive:
                        feedback = torch.stack(
                            (batch[:, 0], batch[:, -4:].sum(1)), dim=1
                        )
                        parts = [torch.empty_like(feedback) for _ in range(world)]
                        dist.all_gather(parts, feedback, group=channel)
                        observe(history, torch.cat(parts[: 6 if local else 3]).tolist())
                    if train:
                        begin = now()
                        group = dist.group.WORLD if local else trainers
                        g = parameters_to_vector(
                            [
                                p.grad if p.grad is not None else torch.zeros_like(p)
                                for p in params
                            ]
                        )
                        dist.all_reduce(g, group=group)
                        ids = batch[:, 1:33].reshape(-1, 8)
                        count = response_mask(ids).sum().cuda()
                        dist.all_reduce(count, group=group)
                        g.div_(count)
                        k = 0
                        for p in params:
                            p.grad = g[k : k + p.numel()].view_as(p)
                            k += p.numel()
                        torch.nn.utils.clip_grad_norm_(params, 1.0)
                        opt.step()
                        events.append(["reduce_step", begin, now()])
                    # Publish only the ~4 MiB adapter. No next batch can use stale weights.
                    t1 = now()
                    w = parameters_to_vector(params).detach()
                    if not local:
                        dist.broadcast(w, src=0)
                        vector_to_parameters(w, params)
                    t2 = sync()
                    current = sha(w)
                    assert torch.isfinite(w).all()
                    diff = None
                    if rank == 0 and arm.startswith(("serial", "overlap")):
                        ref = refs.setdefault((rep, step, dense), w.clone())
                        diff = {
                            "max_abs": float((w - ref).abs().max()),
                            "delta_cos": float(
                                torch.nn.functional.cosine_similarity(
                                    w - start, ref - start, dim=0
                                )
                            ),
                        }
                    record = {
                        "pair_diff": diff,
                        "adaptive": a.adaptive,
                        "rank": rank,
                        "world": world,
                        "gpu": int(os.environ["CUDA_VISIBLE_DEVICES"].split(",")[rank]),
                        "rep": rep,
                        "arm": arm,
                        "step": step,
                        "start": t0,
                        "end": t2,
                        "events": events,
                        "ready": t1,
                        "train": train,
                        "gen": gen,
                        "active": active,
                        "batch": batch.tolist(),
                        "before": previous,
                        "after": current,
                        "peak": torch.cuda.max_memory_allocated() / 2**20,
                        "rows": digest(a.rows),
                        "adapter": digest(a.adapter / "adapter_model.safetensors"),
                    }
                    previous = current
                    print(json.dumps(record), file=log, flush=True)
                    if rank == 0:
                        print(
                            arm, rep, step, round(t2 - t0, 4), current[:8], flush=True
                        )
                del opt


if __name__ == "__main__":
    p = arguments()
    p.add_argument("--adaptive", action="store_true")
    p.add_argument("--rows", type=Path, default=Path("results/online/rows.json"))
    p.add_argument(
        "--arms", default="serial,overlap,colocate,bulk,serial-all,overlap-all"
    )
    p.add_argument("--reps", type=int, default=3)
    try:
        run(p.parse_args())
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
