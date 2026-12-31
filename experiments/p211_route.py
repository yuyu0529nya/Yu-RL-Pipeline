"""P2-11 variable-width online dispatch, derived from p27_route and p28_yu."""

import json
import math
import time
from contextlib import contextmanager
from pathlib import Path

from experiments import p25_route
from experiments.p27_task import CAP, fields, reward
from experiments.p28_plan import MIN, PEAK

WORLDS = (1, 2, 4, 6, 8)
TEAMS = {
    1: (),
    2: (),
    4: ((0, 1, 2, 3),),
    6: p25_route.TEAMS,
    8: ((0, 1, 2, 3), (4, 5, 6, 7)),
}


def devices(visible):
    ids = visible.split(",")
    if (
        len(ids) not in WORLDS
        or len(set(ids)) != len(ids)
        or not all(d.isdecimal() and str(int(d)) == d for d in ids)
    ):
        raise ValueError("Expected 1, 2, 4, 6 or 8 distinct CUDA device ordinals")
    return ids


def rate(step, steps):
    """Current optimizer step, with the run length used by the native trainer."""
    assert 0 <= step < steps
    return PEAK * max(
        MIN, math.cos(math.pi * (step / steps)) * ((1 - MIN) * 0.5) + (1 + MIN) * 0.5
    )


@contextmanager
def tail_teams(world):
    # Each learner is an isolated Ray process. Its NCCL team construction and
    # the single-threaded driver must see exactly the same ordered team list.
    original = p25_route.TEAMS
    try:
        p25_route.TEAMS = TEAMS[world]
        yield
    finally:
        p25_route.TEAMS = original


def run_step(step, args, bank, producers, learners):
    with tail_teams(args.world):
        return _dispatch(step, args, bank, producers, learners)


def _dispatch(step, args, bank, producers, learners):
    """Skip exactly constant scores, even when the common value is fractional."""
    import ray

    assert (
        args.rank_only and not args.cancel_uniform and args.ordered and args.drain_first
    )
    world = args.world
    assert len(producers) == len(learners) == world
    assert args.mode == "pool" and args.order is not None
    width = 24 // world
    start = time.perf_counter()
    picks = args.order[24 * step : 24 * (step + 1)]
    assert len(picks) == 24
    batch = [(i, bank[i]) for i in picks]
    pending = {
        p.groups.remote(step, batch[r * width : (r + 1) * width]): r
        for r, p in enumerate(producers)
    }
    intervals = [[None, None] for _ in range(world)]
    remaining = [width] * world
    samples = [None] * 24
    cuts = {}
    queue = []
    jobs = []
    inflight = {}
    routes = []
    splits = []

    def drain():
        if not queue:
            return
        if inflight:
            ready, _ = ray.wait(list(inflight), num_returns=len(inflight), timeout=0)
            for ref in ready:
                del inflight[ref]
        while queue:
            src, slot, group = queue[0]
            ranks = p25_route.targets(
                src, remaining, list(inflight.values()), len(queue), bool(splits)
            )
            if not ranks:
                return
            queue.pop(0)
            if len(ranks) > 1:
                splits.append(
                    {
                        "slot": slot,
                        "ranks": ranks,
                        "launched": time.perf_counter() - start,
                        "remaining": remaining.copy(),
                        "busy": list(inflight.values()),
                    }
                )
            routes.append([slot, ranks[0]])
            for r in ranks:
                if len(ranks) > 1:
                    ref = learners[r].response_shard.remote(step, slot, group, ranks)
                else:
                    ref = learners[r].ordered_backward.remote(step, slot, group)
                jobs.append((slot, r, ref))
                inflight[ref] = r

    while pending:
        watch = list(pending)
        if queue:
            watch.extend(inflight)
        ready, _ = ray.wait(watch, num_returns=1)
        gen = ready[0]
        if gen in inflight:
            del inflight[gen]
            drain()
            continue
        rank = pending[gen]
        try:
            j, ys, h, a, b, canceled = ray.get(next(gen))
        except StopIteration:
            del pending[gen]
            continue
        assert 0 <= j < width and len(ys) == 4
        slot = rank * width + j
        assert samples[slot] is None
        idx, row = batch[slot]
        assert not canceled and len(h) == 4
        intervals[rank] = [a - start, b - start]
        samples[slot] = [idx, h, ys, b - start]
        remaining[rank] -= 1
        if len(set(h)) > 1:
            queue.append((rank, slot, ([[*row["x"], *y] for y in ys], h)))
        drain()
    assert not queue and not any(remaining)
    generated = time.perf_counter()
    tasks = ray.get([ref for _, _, ref in jobs])
    traces = []
    for (slot, rank, _), task in zip(jobs, tasks, strict=True):
        a, b, n = task[:3]
        traces.append([a - start, b - start, n, rank])
        if len(task) == 4:
            item = splits[0]
            assert item["slot"] == slot and rank in item["ranks"]
            item.setdefault("traces", []).append(
                [rank, a - start, b - start, n, task[3]]
            )
    trained = time.perf_counter()
    slots = [i for i, s in enumerate(samples) if len(set(s[1])) > 1]
    assert sorted(i for i, _ in routes) == slots
    # The backward loss divides each local answer by 16 and apply_gradient
    # divides the combined sum by 6. Keep the same product (96 answers)
    # even for one GPU. Ordered reduction sums each slot exactly once.
    states = ray.get([l.ordered_reduce.remote(slots) for l in learners])
    assert len(set(states)) == 1
    reduced = time.perf_counter()
    path = str(Path(args.out) / f"v{step + 1}")
    assert (
        ray.get([p.publish.remote(step + 1, path) for p in producers])
        == [step + 1] * world
    )

    end = time.perf_counter()
    return {
        "step": step + 1,
        "seconds": end - start,
        "gen": generated - start,
        "tail": trained - generated,
        "reduce": reduced - trained,
        "publish": end - reduced,
        "grad": states[0][0],
        "weights": states[0][1],
        "generations": intervals,
        "backwards": traces,
        "samples": samples,
        "routes": routes,
        "epoch_end": time.time(),
        "canceled": cuts,
        "splits": splits,
    }


def generate(self, step, rows):
    """Match native EOS/cap exactly. Do not use first-tool reward certificates."""
    import torch
    from vllm import SamplingParams

    if step == 0:
        torch.cuda.manual_seed(self.stream_seed)
    else:
        torch.cuda.set_rng_state(self.draws)
    before = torch.cuda.get_rng_state()
    assert not step or torch.equal(self.draws, before)

    assert self.version == step and len(rows) == self.width
    start = time.perf_counter()
    engine = self.llm.llm_engine
    assert not engine.has_unfinished_requests()
    # vLLM admits up to 32 sequences at a time. The request ID and
    # sampler tag are stable when a prompt's four answers span batches.
    base = step * len(rows) * 4
    replies = [[None] * 4 for _ in rows]
    if self.strata is not None:
        self.strata.begin(self.stream_seed, step, [idx for idx, _ in rows])
    for j, (_, row) in enumerate(rows):
        for k in range(4):
            params = SamplingParams(
                n=1,
                seed=None,
                temperature=1.0,
                top_p=1.0,
                top_k=-1,
                logprobs=0,
                detokenize=False,
                max_tokens=CAP,
            )
            if self.strata is not None:
                self.strata.mark(params, j, k)
            engine.add_request(
                str(base + 4 * j + k),
                {"prompt_token_ids": [v for v in row["x"] if v != 151643]},
                params,
                lora_request=self.adapter,
            )
    while engine.has_unfinished_requests():
        for res in engine.step():
            if not res.finished:
                continue
            j, k = divmod(int(res.request_id) - base, 4)
            assert 0 <= j < len(rows)
            seq = list(res.outputs[0].token_ids)
            assert 0 < len(seq) <= CAP and (
                len(seq) == CAP or seq[-1] in (151643, 151645)
            )
            assert replies[j][k] is None
            replies[j][k] = seq
            if all(replies[j]):
                texts = self.tok.batch_decode(replies[j], skip_special_tokens=True)
                scores = [
                    reward(fields(t, rows[j][1]["gold"], self.tok)) for t in texts
                ]
                yield j, replies[j], scores, start, time.perf_counter(), []
    assert all(all(q) for q in replies)
    if self.strata is not None:
        record = self.strata.finish(replies)
        with (self.folder / f"strata_{self.ready()}.jsonl").open("a") as f:
            f.write(json.dumps(record, separators=(",", ":")) + "\n")
    self.draws = torch.cuda.get_rng_state()
    assert not torch.equal(before, self.draws)
    with (self.folder / f"draws_{self.ready()}.jsonl").open("a") as f:
        f.write(json.dumps([step + 1, before.tolist(), self.draws.tolist()]) + "\n")
