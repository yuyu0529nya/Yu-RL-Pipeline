"""Live rollout -> reward -> exact group redistribution -> synchronous DDP GRPO."""

import gc
import json
import os
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from experiments.actor_bench import heldout, make_step
from experiments.actor_data import K, arguments, digest, load_model
from experiments.six_rollout import batch_inputs, dataset, initialize, sample, sha, sync
from tau2_rl_pipeline.group_batch import accumulate_tree, windows


class ActorDDP(DistributedDataParallel):
    def get_input_embeddings(self):
        return self.module.get_input_embeddings()


def redistribute(data, rank, world):
    # Only gather mixed groups. Exchange counts, then pad to the largest shard.
    prefix, y, lp, reward = data
    use = (reward.sum(1) > 0) & (reward.sum(1) < K)
    groups = tuple(v[use] for v in data)
    n = len(groups[0])
    counts = torch.empty(world, device="cuda", dtype=torch.long)
    dist.all_gather_into_tensor(counts, torch.tensor([n], device="cuda"))
    sizes = counts.tolist()
    width = max(sizes)
    assert width > 0

    def exchange(t):
        buf = t.new_zeros((width, *t.shape[1:]))
        buf[:n] = t
        out = t.new_empty((width * world, *t.shape[1:]))
        dist.all_gather_into_tensor(out, buf)
        return torch.cat([chunk[:size] for chunk, size in zip(out.split(width), sizes)])

    prefix, y, lp, reward = map(exchange, groups)
    x = torch.cat([prefix[:, None, :].expand(-1, K, -1), y], -1)
    score = reward.float()
    advantage = (score - score.mean(1, keepdim=True)) / (
        score.std(1, unbiased=False, keepdim=True) + 1e-6
    )
    adv = advantage[:, :, None].expand_as(lp)
    steps = []
    for window in windows(len(x), world, rank):
        data = [(x[i], lp[i], adv[i] * w) for i, w in window]
        steps.append(data[0] if world == 6 else (data,))
    return steps, sizes, (x, lp, adv)


def train(model, step, batches):
    model.train()
    ends = []
    for b in batches:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            step(*b)
        torch.cuda.synchronize()
        ends.append(time.time_ns() / 1e9)
    return ends


def flatten(params):
    return torch.cat([p.detach().flatten() for p in params])


def main(a):
    rank, world = initialize()
    if world != 6 and a.paths != "tree-4/shared-16":
        raise ValueError("scaling runs require the tree path")
    tok, rows, valid = dataset(a)
    x, gold = batch_inputs(rows, rank, world)
    base = load_model(a)
    model = ActorDDP(base, device_ids=[rank], broadcast_buffers=False)
    params = [p for p in model.parameters() if p.requires_grad]
    initial = [p.detach().clone() for p in params]
    start_weights = flatten(params).clone()

    def reset():
        with torch.no_grad():
            for p, v in zip(params, initial):
                p.grad = None
                p.copy_(v)

    paths = a.paths.split(",")
    before = heldout(base, valid[rank::world], tok)
    meta = {
        "rank": rank,
        "world": world,
        "gpu": int(os.environ["CUDA_VISIBLE_DEVICES"].split(",")[rank]),
        "init_sha": sha(start_weights),
        "adapter": digest(a.adapter / "adapter_model.safetensors"),
        "prompt_sha": sha(x),
        "before": before,
    }
    with (a.out / f"rank{rank}.jsonl").open("x") as stream:
        for rep in range(a.reps):
            refs = {}
            for path in paths:
                arm, sampler = path.split("/")
                reset()
                step, opt = make_step(arm, model, params)
                size = int(sampler.split("-")[1])
                w, old, _ = sample(
                    base.eval(), tok, x[:size], gold[:size], sampler, 100, 0
                )
                warm = torch.cat([x[0].expand(K, -1), w[0]], 1)
                train(model, step, [(warm, old[0], torch.ones_like(old[0]))] * 2)
                reset()
                del step, opt, w, old, warm
                gc.collect()
                step, opt = make_step(arm, model, params)
                if world != 6:

                    def step(groups, opt=opt):
                        accumulate_tree(model, opt, groups)

                torch.cuda.reset_peak_memory_stats()
                start = sync()
                y, lp, score = sample(
                    base.eval(), tok, x, gold, sampler, rep, len(x) * rank
                )
                generated = sync()
                batches, sizes, tape = redistribute((x, y, lp, score), rank, world)
                middle = sync()
                sample_peak = torch.cuda.max_memory_allocated() / 2**20
                torch.cuda.reset_peak_memory_stats()
                ends = train(model, step, batches)
                end = sync()
                peak = torch.cuda.max_memory_allocated() / 2**20
                delta = flatten(params) - start_weights
                assert delta.isfinite().all() and delta.norm() > 0
                refs[path] = delta.cpu().double()
                row = dict(
                    **meta,
                    arm=path,
                    rep=rep,
                    start=start,
                    generated=generated,
                    middle=middle,
                    end=end,
                    step_ends=ends,
                    counts=sizes,
                    peak_mib=peak,
                    collection_peak_mib=sample_peak,
                    hits=score.sum().item(),
                    tokens=y.numel(),
                    output_sha=sha(y),
                    logp_sha=sha(lp),
                    tape=[sha(t) for t in tape],
                    delta_sha=sha(delta),
                    delta_norm=delta.norm().item(),
                    after=heldout(base, valid[rank::world], tok),
                )
                if rank == 0:
                    print(
                        path,
                        rep,
                        sizes,
                        round(middle - start, 3),
                        round(end - middle, 3),
                        round(peak),
                        flush=True,
                    )
                    row["cosines"] = {
                        p: torch.nn.functional.cosine_similarity(
                            refs[path], v, dim=0
                        ).item()
                        for p, v in refs.items()
                    }
                print(json.dumps(row), file=stream, flush=True)
                del batches, tape, delta, step, opt, y, lp, score
            paths = paths[2:] + paths[:2]


if __name__ == "__main__":
    p = arguments()
    p.add_argument(
        "--paths",
        default="verl-4/shared-16,slime-4/shared-16,full-4/shared-16,selected-4/shared-16,tree-4/shared-16,verl-4/hf-16,tree-4/hf-16",
    )
    p.add_argument("--reps", type=int, default=3)
    try:
        main(p.parse_args())
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
