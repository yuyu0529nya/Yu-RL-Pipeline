"""Single-credit dispatch across colocated rollout and training replicas.

After rollout, keep pending work at the driver instead of assigning a second
queue to each learner. A returned gradient immediately releases its rank.
Nothing uses groups that haven't been generated or rewards from later steps.
"""

import time
from dataclasses import dataclass
from pathlib import Path

from experiments.p32_compact import window

MODES = ("pool", "early", "local", "barrier")


@dataclass
class Work:
    slot: int
    span: int
    group: tuple

    @property
    def origin(self):
        return self.slot // 4


class Dispatcher:
    def __init__(self, mode, sized):
        assert mode in MODES
        self.mode = mode
        self.sized = sized
        self.busy = set()
        self.shared = set()
        self.left = [4] * 6
        self.seen = set()
        self.queue = []

    def accept(self, slot, group):
        assert slot not in self.seen and 0 <= slot < 24
        self.seen.add(slot)
        self.left[slot // 4] -= 1
        if len(set(group[1])) > 1:
            self.queue.append(Work(slot, window(group).length, group))

    def release(self, rank):
        self.busy.remove(rank)

    def take(self):
        if not self.queue or (self.mode == "barrier" and any(self.left)):
            return None
        free = [d for d in range(6) if not self.left[d] and d not in self.busy]
        if self.mode == "early" and not free:
            # Diagnostic: at most one early launch per physical device.
            free = [
                d
                for d in range(6)
                if self.left[d] == 1 and d not in self.busy | self.shared
            ]
        if not free:
            return None
        candidates = [
            i
            for i, q in enumerate(self.queue)
            if self.mode != "local" or q.origin in free
        ]
        if not candidates:
            return None
        pos = (
            max(candidates, key=lambda i: self.queue[i].span)
            if self.sized
            else candidates[0]
        )
        job = self.queue.pop(pos)
        rank = job.origin if job.origin in free else free[0]
        assert rank not in self.busy
        self.busy.add(rank)
        if self.left[rank]:
            assert self.mode == "early"
            self.shared.add(rank)
        return rank, job


def run_step(step, args, bank, producers, learners):
    import ray

    assert len(producers) == len(learners) == args.world == 6
    assert not args.cancel_uniform and args.ordered and args.mode == "pool"
    start = time.perf_counter()
    picks = args.order[step * 24 : (step + 1) * 24]
    rows = [(i, bank[i]) for i in picks]
    pending = {
        p.groups.remote(step, rows[4 * i : 4 * i + 4]): i
        for i, p in enumerate(producers)
    }
    state = Dispatcher(
        args.scheduler, args.kernel in ("mlp", "compact", "both_aligned")
    )
    samples = [None] * 24
    intervals = [[None, None] for _ in range(6)]
    inflight = {}
    events = []
    generated = None
    while True:
        # The boundary is the end of producer streams, even if learners have
        # not yet accepted the rest of the batch.
        if not pending and generated is None:
            generated = time.perf_counter()
        while (choice := state.take()) is not None:
            rank, job = choice
            launch = time.perf_counter() - start
            ref = learners[rank].ordered_backward.remote(step, job.slot, job.group)
            events.append(
                {
                    "rank": rank,
                    "slot": job.slot,
                    "span": job.span,
                    "launch": launch,
                    "depth": len(state.queue) + 1,
                    "remaining": state.left[rank],
                }
            )
            inflight[ref] = events[-1]
        if not pending and not inflight:
            break
        ready, _ = ray.wait([*pending, *inflight], num_returns=1)
        ref = ready[0]
        if ref in inflight:
            evt = inflight.pop(ref)
            a, b, count = ray.get(ref)
            assert count == 1
            evt.update(begin=a - start, end=b - start)
            state.release(evt["rank"])
            continue
        rank = pending[ref]
        try:
            j, ys, h, a, b, canceled = ray.get(next(ref))
        except StopIteration:
            del pending[ref]
            continue
        assert 0 <= j < 4 and len(ys) == len(h) == 4 and not canceled
        slot = rank * 4 + j
        idx, row = rows[slot]
        samples[slot] = [idx, h, ys, b - start]
        intervals[rank] = [a - start, b - start]
        state.accept(slot, ([[*row["x"], *y] for y in ys], h))

    trained = time.perf_counter()
    assert not state.queue and not state.busy and len(state.seen) == 24
    assert generated is not None
    slots = [i for i, s in enumerate(samples) if len(set(s[1])) > 1]
    assert sorted(e["slot"] for e in events) == slots
    states = ray.get([l.ordered_reduce.remote(slots) for l in learners])
    assert len(set(states)) == 1
    reduced = time.perf_counter()
    path = str(Path(args.out) / f"v{step + 1}")
    assert (
        ray.get([p.publish.remote(step + 1, path) for p in producers]) == [step + 1] * 6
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
        "backwards": [[e["begin"], e["end"], 1, e["rank"]] for e in events],
        "samples": samples,
        "routes": [[e["slot"], e["rank"]] for e in events],
        "epoch_end": time.time(),
        "canceled": {},
        "splits": [],
        "events": events,
    }
