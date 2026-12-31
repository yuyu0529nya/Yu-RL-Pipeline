"""Intrusive trace only. Timings from this job never enter throughput tables."""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import ray
import torch
import torch.distributed as dist

from experiments import p32_yu
from experiments.p15_order import combine
from experiments.p33_sync import gather


def append(folder, tag, rank, record):
    with (folder / f"{tag}_{rank}.jsonl").open("a") as f:
        print(json.dumps(record, separators=(",", ":")), file=f)


def timed(f):
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = f()
    torch.cuda.synchronize()
    return out, (time.perf_counter() - start) * 1000


@ray.remote(num_cpus=0.5, num_gpus=0.5)
class ProfileLearner(p32_yu.SizedLearner.__ray_actor_class__):
    def ordered_backward(self, step, slot, group):
        with torch.cuda.nvtx.range(f"backward/{step}/{slot}"):
            return super().ordered_backward(step, slot, group)

    def ordered_reduce(self, slots):
        parts = getattr(self, "parts", {})
        step = self.version + 1
        record = {
            "step": step,
            "groups": len(slots),
            "local": len(parts),
            "measures": [],
        }
        seq = ["dense", "gather", "gather", "dense"]
        if step % 2 == 0:
            seq = seq[2:] + seq[:2]
        base = None
        for i, kind in enumerate(seq * 2):
            # Separate synchronization from the collective. Use the exact same
            # gradients in all calls. The optimizer runs once after all probes.
            dist.barrier()
            with torch.cuda.nvtx.range(f"exchange/{kind}/{i}"):
                if kind == "dense":
                    v, elapsed = timed(lambda: combine(parts, slots, self.params))
                else:
                    (v, height), elapsed = timed(
                        lambda: gather(parts, slots, self.params)
                    )
                    record["max_owner_groups"] = height
            if base is None:
                base = v
            assert torch.equal(v, base)
            record["measures"].append((i, kind, elapsed))
            del v
        parts.clear()
        with torch.cuda.nvtx.range("optimizer_and_write"):
            updated, elapsed = timed(lambda: self.apply_gradient(base))
        record.update(
            update_ms=elapsed, weight=updated[1], elements=base.numel(), equal=True
        )
        append(self.out, "sync", self.rank, record)
        return updated


@ray.remote(num_cpus=0.5, num_gpus=0.5)
class ProfileProducer(p32_yu.Producer.__ray_actor_class__):
    def groups(self, step, rows):
        from experiments.p23_prof import watch

        engine = self.llm.llm_engine
        runner = engine.model_executor.driver_worker.model_runner
        # Measure the live CUDA graph size distribution, logits and sampler.
        if step == 0:
            original_sampler = runner.sampler.forward
            self.marks = watch(engine)
            self.sample_impl = original_sampler
            self.min_free = engine.cache_config.num_gpu_blocks
            self.orig_step = engine.step
            self.calls = []
            self.graphs = []
            for size, graph in runner.graph_runners[0].items():
                old = graph.forward

                def tagged(*a, _old=old, _size=size, **kw):
                    self.graphs.append(_size[0] if isinstance(_size, tuple) else _size)
                    return _old(*a, **kw)

                graph.forward = tagged

            def call():
                before = len(self.graphs)
                start = time.perf_counter()
                out = self.orig_step()
                delta = (time.perf_counter() - start) * 1000
                graph = self.graphs[-1] if len(self.graphs) > before else 0
                self.calls.append((graph, len(out), delta))
                free = engine.scheduler[0].block_manager.get_num_free_gpu_blocks()
                self.min_free = min(self.min_free, free)
                return out

            engine.step = call
        with torch.cuda.nvtx.range(f"generate/{step}"):
            yield from super().groups(step, rows)
        torch.cuda.synchronize()
        totals = {}
        for k, events in self.marks.items():
            times = [a.elapsed_time(b) for a, b in events]
            totals[k] = [len(events), sum(times)]
        bucket = defaultdict(list)
        for graph, width, ms in self.calls:
            bucket[graph].append((width, ms))
        used = engine.scheduler[0].block_manager
        kv = engine.cache_config
        append(
            self.folder,
            "decode",
            self.ready(),
            {
                "step": step + 1,
                "events": totals,
                "blocks": kv.num_gpu_blocks,
                "free": used.get_num_free_gpu_blocks(),
                "min_free": self.min_free,
                "block_size": kv.block_size,
                "calls": {
                    key: [len(vals), sum(t[0] for t in vals), sum(t[1] for t in vals)]
                    for key, vals in bucket.items()
                },
            },
        )
        self.calls.clear()
        self.graphs.clear()
        self.marks.clear()
        self.min_free = kv.num_gpu_blocks
        if step + 1 == self.finish_at:
            runner.sampler.forward = self.sample_impl

    def publish(self, version, path):
        with torch.cuda.nvtx.range(f"publish/{version}"):
            parent = super().publish
            result, elapsed = timed(lambda: parent(version, path))
        assert self.version == version == result
        append(
            self.folder, "load", self.ready(), {"step": version, "publish_ms": elapsed}
        )
        return result


def main():
    path = Path(sys.argv[1])
    p32_yu.SizedLearner = ProfileLearner
    p32_yu.Producer = ProfileProducer
    original = p32_yu.p32_route.run_step

    def measure(step, *a, **kw):
        # Start recording after actor initialization. A driver-only NVTX
        # range controls the Nsight session for this Ray process tree.
        if step == 1:
            torch.cuda.nvtx.range_push("p33_window")
        result = original(step, *a, **kw)
        if step == 1:
            torch.cuda.nvtx.range_pop()
        return result

    p32_yu.p32_route.run_step = measure
    p32_yu.main(path, 271000, 4, "stable", "pool", "mlp")


if __name__ == "__main__":
    main()
