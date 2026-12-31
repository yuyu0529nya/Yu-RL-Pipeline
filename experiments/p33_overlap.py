"""Overlap the first three group exchanges with later backwards.

No asynchronous parameter update. Each source appends an exact small integer
slot tag to a FP32 gradient. All ranks issue the same number of collectives,
including ranks that have no work. Early sends are only issued for a wave
when the driver has queued a gradient on every rank. All sends live until Work.wait().
"""

from experiments.p33_sync import row_plan

DEPTH = 3


def positions(slots, tags):
    # Tags arrive in completion order. Zero is a filler and k+1 encodes k.
    seen = {}
    for pos, tag in enumerate(tags):
        if tag == 0:
            continue
        if not 1 <= tag <= 24 or int(tag) != tag or tag in seen:
            raise ValueError("Invalid or duplicate gradient tag")
        seen[tag] = pos
    row_plan(slots, [sorted(int(k) - 1 for k in seen)])
    return [seen[k + 1] for k in slots]


class Exchange:
    def __init__(self, params):
        import torch
        import torch.distributed as dist

        self.like = params[0]
        self.n = sum(p.numel() for p in params)
        self.world = dist.get_world_size()
        assert self.world == 6 and self.like.dtype == torch.float32
        self.started = []

    def post(self, key, vec):
        import torch.distributed as dist

        send = self.like.new_empty(self.n + 1)
        if vec is None:
            send.zero_()
        else:
            assert vec.dtype == send.dtype and vec.numel() == self.n and 0 <= key < 24
            send[:-1].copy_(vec)
            send[-1] = key + 1
        receive = send.new_empty(self.world * send.numel())
        work = dist.all_gather_into_tensor(receive, send, async_op=True)
        self.started.append((send, receive, work))

    def advance(self, parts, slot):
        if len(self.started) < DEPTH:
            self.post(slot, parts.pop(slot))

    def finish(self, parts, slots):
        import torch
        import torch.distributed as dist

        count = self.like.new_tensor([len(parts)], dtype=torch.int32)
        dist.all_reduce(count, op=dist.ReduceOp.MAX)
        width = int(count.item())
        keys = sorted(parts)
        for i in range(width):
            key = keys[i] if i < len(keys) else None
            self.post(key, parts.pop(key, None))
        assert not parts
        rows = []
        for _, buf, work in self.started:
            work.wait()
            rows.extend(buf.view(self.world, -1).unbind(0))
        if not rows:
            assert not slots
            return self.like.new_zeros(self.n)
        tags = torch.stack([r[-1] for r in rows]).tolist()
        flat = self.like.new_zeros(self.n)
        for idx in positions(slots, tags):
            flat.add_(rows[idx][:-1])
        self.started.clear()
        return flat


class Post:
    """Observe a launch, preserving the original task, actor and return value."""

    def __init__(self, send, rank):
        self.send = send
        self.rank = rank

    def remote(self, step, slot, group):
        return self.send(self.rank, step, slot, group)


def pipeline(run_step):
    """Only enqueue a matched collective after all six producers of its inputs
    have received their work. Actor calls on a given learner execute in order.
    A slow rank or even an empty rank is thus safe at the end of a step.
    """
    from types import SimpleNamespace

    import ray

    def schedule(step, args, bank, producers, learners):
        waves = [[] for _ in learners]
        posted = []

        def send(rank, k, slot, group):
            assert k == step
            ref = learners[rank].ordered_backward.remote(k, slot, group)
            waves[rank].append(slot)
            wave = len(posted)
            if wave < DEPTH and all(len(v) > wave for v in waves):
                posted.append(
                    [
                        l.exchange_one.remote(step, v[wave])
                        for l, v in zip(learners, waves, strict=True)
                    ]
                )
            return ref

        proxy = [
            SimpleNamespace(
                ordered_backward=Post(send, i), ordered_reduce=l.ordered_reduce
            )
            for i, l in enumerate(learners)
        ]
        row = run_step(step, args, bank, producers, proxy)
        for i, refs in enumerate(posted):
            assert ray.get(refs) == [i + 1] * len(learners)
        row["early_exchanges"] = len(posted)
        return row

    return schedule
