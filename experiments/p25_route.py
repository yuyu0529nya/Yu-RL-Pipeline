"""Live work-conserving dispatch for the fixed P2-4 six-replica protocol."""

import time
from pathlib import Path

# Three overlapping four-rank teams. For any one busy device a team exists
# that excludes it, while each rank opens only two more communicators.
TEAMS = ((0, 1, 2, 3), (2, 3, 4, 5), (0, 1, 4, 5))


def targets(source, remaining, busy, waiting, used):
    """Spend four GPUs only near drain. Never predict the length of a request."""
    idle = [d for d, left in enumerate(remaining) if left == 0 and d not in busy]
    if not idle and any(remaining):
        return []
    live = sum(n > 0 for n in remaining)
    if not used and waiting == 1 and live <= 1 and len(idle) >= 4:
        for team in TEAMS:
            if set(team) <= set(idle):
                return list(team)
    if idle:
        return [source if source in idle else idle[0]]
    # All generators are drained. Let a busy learner accept one queued group.
    return [min(range(len(remaining)), key=lambda d: (busy.count(d), d != source, d))]


def run_step(step, args, bank, history, producers, learners):
    """P2-4 rank-only cancellation, greedy work queue and canonical final reduction."""
    import ray

    from tau2_rl_pipeline.online_plan import observe

    assert args.rank_only and args.cancel_uniform and args.ordered and args.drain_first
    assert args.world == 6 and args.mode == "pool" and args.order is not None
    start = time.perf_counter()
    picks = args.order[24 * step : 24 * (step + 1)]
    batch = [(i, bank[i]) for i in picks]
    pending = {
        p.groups.remote(step, batch[r * 4 : r * 4 + 4]): r
        for r, p in enumerate(producers)
    }
    intervals = [[None, None] for _ in range(6)]
    remaining = [4] * 6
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
            ranks = targets(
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
        slot = rank * 4 + j
        assert samples[slot] is None
        idx, row = batch[slot]
        if canceled:
            assert len(set(h)) == 1
            cuts[slot] = canceled
        intervals[rank] = [a - start, b - start]
        samples[slot] = [idx, h, ys, b - start]
        remaining[rank] -= 1
        if 0 < sum(h) < 4:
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
    slots = [i for i, s in enumerate(samples) if 0 < sum(s[1]) < 4]
    assert sorted(i for i, _ in routes) == slots
    states = ray.get([l.ordered_reduce.remote(slots) for l in learners])
    assert len(set(states)) == 1
    reduced = time.perf_counter()
    path = str(Path(args.out) / f"v{step + 1}")
    assert (
        ray.get([p.publish.remote(step + 1, path) for p in producers]) == [step + 1] * 6
    )
    observe(history, [(i, h) for i, h, _, _ in samples])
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
