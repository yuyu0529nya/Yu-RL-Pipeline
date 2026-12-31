"""Canonical gradient reduction plus paired experiments for the shared sampler."""

import json
from pathlib import Path

import torch
import torch.distributed as dist


def stream_seed(seed, step, rank):
    if seed < 0 or seed >= 2**32 or step < 0 or step >= 2**24 or rank not in range(64):
        raise ValueError("rollout stream outside the supported range")
    return (seed << 30) | (step << 6) | rank


def ordered_sum(buffer):
    if not torch.all(buffer[:, -1] == 1):
        raise ValueError("Each effective group must have exactly one owner")
    out = buffer.new_zeros(buffer.shape[1] - 1)
    for row in buffer:
        out.add_(row[:-1])
    return out


def combine(parts, slots, params):
    """Only effective slots are transferred. Last column tracks unique ownership."""
    assert slots == sorted(set(slots)) and set(parts) <= set(slots)
    n = sum(p.numel() for p in params)
    if not slots:
        return params[0].new_zeros(n)
    buffer = params[0].new_zeros((len(slots), n + 1))
    for j, i in enumerate(slots):
        if i in parts:
            buffer[j, :-1].copy_(parts[i])
            buffer[j, -1] = 1
    dist.all_reduce(buffer)
    return ordered_sum(buffer)


@torch.no_grad()
def state_trace(rep, label):
    before, _, version = rep.saved
    assert version + 1 == rep.version
    path = rep.out / "vectors"
    path.mkdir(exist_ok=True)
    delta = torch.cat(
        [(p - q).flatten() for p, q in zip(rep.params, before, strict=True)]
    )
    torch.save(
        {"delta": delta.cpu(), "grad": rep.flat_gradient().cpu()},
        path / f"{rep.version}-{label}.pt",
    )


def fixed(actors, step, bank, rec, ordered, spread):
    """Replay exactly one immutable online batch under two different partitions."""
    import ray

    tasks = []
    slots = [j for j, s in enumerate(rec["samples"]) if 0 < sum(s[1]) < 4]
    issued = set()
    route = []
    for pos, j in enumerate(reversed(slots) if spread else slots):
        i, hits, answers, _ = rec["samples"][j]
        group = ([[*bank[i]["x"], *y] for y in answers], hits)
        if "design" in rec:
            group = (*group, rec["design"][j][2])
        rank = pos % 6 if spread else j // 4
        actor = actors[rank]
        if ordered:
            tasks.append(actor.ordered_backward.remote(step, j, group))
        else:
            tasks.append(actor.backward.remote(step, [group], rank not in issued))
        issued.add(rank)
        route.append((j, rank))
    if not ordered:
        tasks.extend(
            a.backward.remote(step, [], True)
            for i, a in enumerate(actors)
            if i not in issued
        )
    assert sum(t[2] for t in ray.get(tasks)) == len(slots)
    values = ray.get(
        [
            a.ordered_reduce.remote(slots) if ordered else a.reduce.remote()
            for a in actors
        ]
    )
    assert len(set(values)) == 1
    return {"weights": values[0][1], "grad": values[0][0], "routes": route}


def trial(step, args, bank, history, producers, learners, run_step):
    import ray

    def trace(label):
        fingerprints = ray.get([a.trace_state.remote(label) for a in learners])
        assert len(set(fingerprints)) == 1
        return fingerprints[0]

    start = ray.get([a.snapshot.remote(step) for a in learners])
    assert len(set(start)) == 1
    prev = str(Path(args.out) / f"v{step}") if step else args.adapter
    modes = ["sync", "pool"] if step % 2 == 0 else ["pool", "sync"]
    records = {}
    fingerprints = {}
    rng = None
    # Stock branches restore the same engine RNG. Ordered branches also give
    # each (step, prompt, branch) its own explicit seed.
    for i, (label, mode) in enumerate(
        [(a, m) for a in ("stock", "stable") for m in modes]
    ):
        if i:
            pending = [p.rewind.remote(step, prev) for p in producers]
            assert ray.get([l.rewind.remote(step) for l in learners]) == start
            assert ray.get(pending) == [step] * 6
        ray.get([p.sample_mode.remote(True) for p in producers])
        state = ray.get([p.pair_rng.remote(step, True, i > 0) for p in producers])
        if rng is None:
            rng = state
        assert rng == state
        args.mode = mode
        args.ordered = label == "stable"
        if args.ordered:
            ray.get([p.sample_mode.remote(False) for p in producers])
        local = history.copy()
        rec = run_step(step, args, bank, local, producers, learners)
        key = f"{label}_{mode}"
        records[key] = rec
        fingerprints[key] = trace(key)
        print("ONLINE", step + 1, key, round(rec["seconds"], 3), flush=True)
        if i == 1:
            next_rng = ray.get([p.next_state.remote(False) for p in producers])
        if i == 2:
            source = key
            for ordered in [False, True]:
                for spread in [False, True]:
                    name = ("ordered" if ordered else "normal") + (
                        "_spread" if spread else "_local"
                    )
                    assert ray.get([l.rewind.remote(step) for l in learners]) == start
                    records[name] = fixed(learners, step, bank, rec, ordered, spread)
                    fingerprints[name] = trace(name)
    assert ray.get([p.next_state.remote(True) for p in producers]) == next_rng
    online = [v for v in records.values() if "samples" in v]
    assert len({tuple(s[0] for s in v["samples"]) for v in online}) == 1
    assert len({json.dumps(v.get("design")) for v in online}) == 1
    with (Path(args.out) / "paired.jsonl").open("a") as f:
        data = {
            "step": step + 1,
            "rng": rng,
            "start": start[0],
            "source": source,
            "fingerprints": fingerprints,
            "records": records,
        }
        print(json.dumps(data, separators=(",", ":")), file=f)
    history.update(local)
    return rec
