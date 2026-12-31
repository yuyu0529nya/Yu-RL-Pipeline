"""Colocated 7B LoRA replicas. A completed group, not a whole engine, is a scheduling unit."""

import argparse
import copy
import hashlib
import json
import os
import socket
import time
from pathlib import Path

import ray
import torch
from ray.util.placement_group import placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from experiments.long_data import exact
from experiments.long_live import TrainingReplica
from experiments.long_slime import RolloutEngine
from tau2_rl_pipeline.online_plan import choose, observe, stratified


@ray.remote(num_cpus=0.5, num_gpus=0.5)
class Learner(TrainingReplica):
    def __init__(self, rank, url, args, shared=None):
        torch.use_deterministic_algorithms(True)
        super().__init__(rank, url, args, shared)

    def ordered_backward(self, step, slot, group):
        # Keep the gradient separate until all GPUs know which slots contributed.
        if not hasattr(self, "parts"):
            self.parts = {}
        assert slot not in self.parts
        stats = self.backward(step, [group], reset=True)
        self.parts[slot] = self.flat_gradient()
        torch.cuda.synchronize()
        return stats

    def ordered_reduce(self, slots):
        from experiments.p15_order import combine

        assert self.native_dense
        parts = getattr(self, "parts", {})
        total = combine(parts, slots, self.params)
        parts.clear()
        return self.apply_gradient(total)

    def trace_state(self, label):
        if self.rank == 0:
            from experiments.p15_order import state_trace

            state_trace(self, label)
        return self.fingerprint()

    def check_links(self):
        from experiments.p1_share import validate_links

        return validate_links(self)

    def check_native(self):
        from experiments.p1_share import gradient_checks

        return gradient_checks(self)

    def close_shared(self):
        from experiments.p1_share import close

        return close(self)

    def fingerprint(self):
        digest = hashlib.sha256()
        for p in self.params:
            digest.update(p.detach().float().cpu().numpy().tobytes())
            for key in ("step", "exp_avg", "exp_avg_sq"):
                if key in self.optim.state[p]:
                    digest.update(self.optim.state[p][key].cpu().numpy().tobytes())
        return digest.hexdigest()

    def snapshot(self, step):
        assert self.version == step
        self.saved = (
            [p.detach().clone() for p in self.params],
            copy.deepcopy(self.optim.state_dict()),
            step,
        )
        return self.fingerprint()

    def rewind(self, step):
        tensors, optim, version = self.saved
        assert version == step and self.version == step + 1
        with torch.no_grad():
            for p, value in zip(self.params, tensors, strict=True):
                p.copy_(value)
        self.optim.load_state_dict(copy.deepcopy(optim))
        self.optim.zero_grad(set_to_none=True)
        self.version = step
        return self.fingerprint()


@ray.remote(num_cpus=0.5, num_gpus=0.5)
class Producer(RolloutEngine):
    def __init__(self, args):
        if args.share_mlp or args.ipc_allocator:
            # Ensure exportable CUDA allocations before constructing the engine.
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:False"
            torch.cuda.memory._set_allocator_settings("expandable_segments:False")
        if getattr(args, "single_split", False):
            from experiments.p15_shrink import install

            install(getattr(args, "gemv", False))
        super().__init__(args)
        self.seed = args.seed
        self.rank_only = getattr(args, "rank_only", False)
        self.cancel_uniform = getattr(args, "cancel_uniform", False)
        self.logs = args.logs
        self.response_limit = getattr(args, "response_limit", 256)
        self.engine_rng = args.engine_rng
        self.stream_rank = None

    def set_stream(self, rank):
        self.stream_rank = rank
        return rank

    def rewind(self, step, path):
        from vllm.lora.request import LoRARequest

        assert self.version == step + 1
        self.llm.reset_prefix_cache()
        self.llm.llm_engine.remove_lora(self.version + 1)
        self.adapter = LoRARequest(str(step + 1), step + 1, path)
        self.llm.llm_engine.add_lora(self.adapter)
        self.version = step
        return step

    def mlp(self):
        from experiments.p1_share import export_mlp

        return export_mlp(self.llm)

    def pair_rng(self, step, logs, restore):
        """Replay the engine's unseeded CUDA sampler from the same RNG state."""
        assert self.version == step and self.engine_rng
        if restore:
            assert self.pair_step == step
            torch.cuda.set_rng_state(self.pair_state)
        else:
            self.pair_step = step
            self.pair_state = torch.cuda.get_rng_state()
        self.logs = logs
        return hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest()

    def next_state(self, restore):
        if restore:
            torch.cuda.set_rng_state(self.next_rng)
        else:
            self.next_rng = torch.cuda.get_rng_state()
        return hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest()

    def sample_mode(self, engine_rng):
        self.engine_rng = engine_rng

    def groups(self, step, rows):
        from vllm import SamplingParams

        assert self.version == step
        start = time.perf_counter()
        engine = self.llm.llm_engine
        assert not engine.has_unfinished_requests()
        # Each rollout rank owns a fixed subset of slots. A fresh CUDA stream
        # of draws per rank and step keeps preceding EOS timing out of the seed.
        batched = self.stream_rank is not None and not self.engine_rng
        if batched:
            from experiments.p15_order import stream_seed

            torch.cuda.manual_seed(stream_seed(self.seed, step, self.stream_rank))
        partial = [[None] * 4 for _ in rows]
        for j, (idx, row) in enumerate(rows):
            for k in range(4):
                seed = self.seed + step * 10000 + idx * 4 + k
                params = SamplingParams(
                    n=1,
                    seed=None if self.engine_rng or batched else seed,
                    temperature=1.0,
                    top_p=1.0,
                    top_k=-1,
                    logprobs=0 if self.logs else None,
                    detokenize=False,
                    max_tokens=self.response_limit,
                )
                engine.add_request(
                    str(step * len(rows) * 4 + 4 * j + k),
                    {"prompt_token_ids": row["x"]},
                    params,
                    lora_request=self.adapter,
                )
        if self.cancel_uniform:
            from experiments.p2_gate import drain

            for j, replies, scores, stamp, canceled in drain(
                engine, rows, step, self.tok, self.response_limit, self.rank_only
            ):
                yield j, replies, scores, start, stamp, canceled
            return
        while engine.has_unfinished_requests():
            for result in engine.step():
                if not result.finished:
                    continue
                j, k = divmod(int(result.request_id) - len(rows) * 4 * step, 4)
                ids = list(result.outputs[0].token_ids)
                assert 0 < len(ids) <= self.response_limit and partial[j][k] is None
                partial[j][k] = ids
                if all(partial[j]):
                    replies = partial[j]
                    strings = self.tok.batch_decode(replies, skip_special_tokens=True)
                    scores = [exact(text, rows[j][1]["gold"]) for text in strings]
                    yield j, replies, scores, start, time.perf_counter()
        assert all(all(group) for group in partial)


def initialize(args):
    ray.init(
        address="local",
        num_cpus=32,
        num_gpus=args.world,
        include_dashboard=False,
        object_store_memory=4294967296,
    )
    pg = placement_group(
        [{"GPU": 1, "CPU": 1} for _ in range(args.world)], strategy="PACK"
    )
    ray.get(pg.ready())
    places = [
        PlacementGroupSchedulingStrategy(
            placement_group=pg, placement_group_bundle_index=i
        )
        for i in range(args.world)
    ]
    producers = [Producer.options(scheduling_strategy=p).remote(args) for p in places]
    devices = ray.get([p.ready.remote() for p in producers])
    if getattr(args, "batch_rng", False):
        assert ray.get(
            [p.set_stream.remote(i) for i, p in enumerate(producers)]
        ) == list(range(args.world))
    assert set(devices) == set(os.environ["CUDA_VISIBLE_DEVICES"].split(","))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"tcp://127.0.0.1:{sock.getsockname()[1]}"
    views = (
        [p.mlp.remote() for p in producers]
        if args.share_mlp
        else [None] * len(producers)
    )
    learners = [
        Learner.options(scheduling_strategy=p).remote(i, url, args, views[i])
        for i, p in enumerate(places)
    ]
    assert devices == ray.get([l.ready.remote() for l in learners])
    assert (
        ray.get([p.publish.remote(0, args.adapter) for p in producers])
        == [0] * args.world
    )
    if args.share_mlp:
        checks = ray.get([l.check_links.remote() for l in learners])
        (Path(args.out) / "shared_start.json").write_text(json.dumps(checks, indent=2))
        print("SHARED_READY", checks, flush=True)
    return producers, learners


def run_step(step, args, bank, history, producers, learners):
    t = time.perf_counter()
    design = None
    if getattr(args, "lock_design", None) and step >= 8:
        design = args.lock_design[step]
        picks = [x[0] for x in design]
    elif args.replay and step >= 8:
        picks = args.replay[step]
    elif args.corrected and step >= 8:
        design = stratified(args.seed, step, history)
        picks = [x[0] for x in design]
    elif args.order is not None:
        picks = args.order[step * 24 : (step + 1) * 24]
    else:
        picks = choose(step, args.seed, history, args.adaptive, args.max_visits)
    width = 24 // args.world
    batch = [(i, bank[i]) for i in picks]
    pending = {
        p.groups.remote(step, batch[r * width : (r + 1) * width]): r
        for r, p in enumerate(producers)
    }
    intervals = [[None, None] for _ in range(args.world)]
    samples = [None] * 24
    cancellations = {}
    jobs = []
    issued = [0] * args.world
    buffered = []
    routes = []
    inflight = {}
    remaining = [width] * args.world
    progress = [0] * args.world
    waiting = []

    limit = getattr(args, "response_limit", 256)
    ordered = getattr(args, "ordered", False)

    def submit(rank, groups, slot=None):
        if ordered:
            if not groups:
                return
            assert len(groups) == 1 and slot is not None
            job = learners[rank].ordered_backward.remote(step, slot, groups[0])
        else:
            job = learners[rank].backward.remote(step, groups, issued[rank] == 0)
        jobs.append((rank, job))
        issued[rank] += 1

    drained = getattr(args, "drain_first", False)

    def frontier():
        # Reuse a GPU after its producer drains. For early groups also allow
        # overlap, placing compute on the closest-to-drained idle learner.
        if not waiting:
            return
        if inflight:
            done, _ = ray.wait(list(inflight), num_returns=len(inflight), timeout=0)
            for ref in done:
                del inflight[ref]
        while waiting:
            busy = [0] * args.world
            for device, _ in inflight.values():
                busy[device] += 1
            src, pos, task = waiting[0]
            ready = [d for d in range(args.world) if not busy[d] and not remaining[d]]
            if not ready and any(remaining):
                # A late launch competes with the last decode kernels. Wait
                # for a drained producer during the last ~64 decode tokens.
                if drained or max(progress) >= limit - 64:
                    break
                ready = [d for d in range(args.world) if not busy[d]]
                if not ready:
                    break
            dest = min(
                ready or range(args.world),
                key=lambda d: (
                    busy[d],
                    remaining[d] * (limit - progress[d]),
                    d != src,
                    d,
                ),
            )
            waiting.pop(0)
            submit(dest, [task], pos)
            routes.append([pos, dest])
            inflight[jobs[-1][1]] = (dest, 1)

    while pending:
        # When a learner becomes idle, wake the scheduler even if every
        # generator is waiting for an unusually long continuation.
        watch = list(pending)
        if drained and waiting:
            watch.extend(inflight)
        ready, _ = ray.wait(watch, num_returns=1)
        gen = ready[0]
        if gen in inflight:
            del inflight[gen]
            frontier()
            continue
        r = pending[gen]
        try:
            j, replies, scores, a, b, *flags = ray.get(next(gen))
        except StopIteration:
            del pending[gen]
            continue
        slot = width * r + j
        assert samples[slot] is None
        if flags and flags[0]:
            assert args.cancel_uniform and len(set(scores)) == 1
            cancellations[slot] = flags[0]
        idx, row = batch[slot]
        intervals[r] = [a - t, b - t]
        samples[slot] = [idx, scores, replies, b - t]
        remaining[r] -= 1
        progress[r] = max(progress[r], max(map(len, replies)))
        if 0 < sum(scores) < 4:
            work = ([[*row["x"], *ids] for ids in replies], scores)
            if design is not None:
                work = (*work, design[slot][2])
            if drained:
                waiting.append((r, slot, work))
            elif args.mode == "pool":
                # An idle local learner wins ties. A busy learner's remaining
                # queue cost is estimated from the unpadded answer lengths.
                if inflight:
                    done, _ = ray.wait(
                        list(inflight), num_returns=len(inflight), timeout=0
                    )
                    for ref in done:
                        del inflight[ref]
                cost = [0] * args.world
                for rank, n in inflight.values():
                    cost[rank] += n
                dest = min(range(args.world), key=lambda k: (cost[k], k != r, k))
                submit(dest, [work], slot)
                routes.append([slot, dest])
                inflight[jobs[-1][1]] = (dest, 768 + sum(map(len, replies)))
            elif args.mode == "frontier":
                waiting.append((r, slot, work))
            elif args.mode == "async":
                submit(r, [work], slot)
            else:
                buffered.append((r, work, slot))
        if drained or args.mode == "frontier":
            frontier()
    assert not waiting and not any(remaining)
    generated = time.perf_counter()
    for rank, group, slot in buffered:
        submit(rank, [group], slot)
    for r, n in enumerate(issued):
        if not n:
            submit(r, [])
    tasks = ray.get([job for _, job in jobs])
    traces = [[a - t, b - t, n, r] for (r, _), (a, b, n) in zip(jobs, tasks)]
    trained = time.perf_counter()
    if ordered:
        slots = [i for i, r in enumerate(samples) if 0 < sum(r[1]) < 4]
        states = ray.get([l.ordered_reduce.remote(slots) for l in learners])
    else:
        states = ray.get([l.reduce.remote() for l in learners])
    assert len(set(states)) == 1
    reduced = time.perf_counter()
    path = str(Path(args.out) / f"v{step + 1}")
    assert (
        ray.get([p.publish.remote(step + 1, path) for p in producers])
        == [step + 1] * args.world
    )
    observe(history, [(i, h) for i, h, _, _ in samples])
    end = time.perf_counter()
    record = {
        "step": step + 1,
        "seconds": end - t,
        "gen": generated - t,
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
    }
    if getattr(args, "cancel_uniform", False):
        record["canceled"] = cancellations
    if design is not None:
        record["design"] = design
    return record


def evaluate(version, producers, valid):
    width = 48 // len(producers)
    parts = ray.get(
        [
            p.greedy.remote(version, valid[width * r : width * (r + 1)])
            for r, p in enumerate(producers)
        ]
    )
    return [
        [
            i,
            exact(text, valid[i]["gold"]),
            length,
            hashlib.sha256(text.encode()).hexdigest(),
        ]
        for i, (text, length) in enumerate(x for part in parts for x in part)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--pair-logs", action="store_true")
    parser.add_argument("--paired", action="store_true")
    parser.add_argument(
        "--response-limit", type=int, choices=(256, 512, 1024, 2048), default=256
    )
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument(
        "--mode", choices=["sync", "async", "pool", "frontier"], default="sync"
    )
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--graphs", action="store_true")
    parser.add_argument("--logs", action="store_true")
    parser.add_argument("--seed", type=int, default=271000)
    parser.add_argument("--gpu-fraction", type=float, default=0.42)
    parser.add_argument("--engine-rng", action="store_true")
    parser.add_argument("--fixed-order", type=Path)
    parser.add_argument("--max-visits", type=int, default=12)
    parser.add_argument("--corrected", action="store_true")
    parser.add_argument("--native-dense", action="store_true")
    parser.add_argument("--answer-head", action="store_true")
    parser.add_argument("--schedules", action="store_true")
    parser.add_argument("--engine-seed", type=int, default=0)
    parser.add_argument("--audit-grad", action="store_true")
    parser.add_argument(
        "--replay",
        help="Replay a previously recorded sampler's picks without its weights",
    )
    parser.add_argument(
        "--ipc-allocator",
        action="store_true",
        help="Use exportable rollout allocations alone as a control",
    )
    parser.add_argument("--share-mlp", action="store_true")
    parser.add_argument("--shared-probes", action="store_true")
    parser.add_argument(
        "--ordered",
        action="store_true",
        help="Per-request draws and canonical prompt-order gradient summation",
    )
    parser.add_argument(
        "--probe-order",
        action="store_true",
        help="Run paired sampling and gradient probes",
    )
    parser.add_argument(
        "--lock-design",
        help="Offline assignment control. Read indices and loss weights, regenerate all responses.",
    )
    parser.add_argument(
        "--single-split",
        action="store_true",
        help="LoRA A with one deterministic reduction per output",
    )
    parser.add_argument(
        "--gemv",
        action="store_true",
        help="Custom deterministic GEMV for decode batches up to 32 tokens",
    )
    parser.add_argument(
        "--batch-rng",
        action="store_true",
        help="Seed each rollout rank once per step for batched sampling",
    )
    parser.add_argument(
        "--cancel-uniform",
        action="store_true",
        help="Stop four-answer groups only after all first-call rewards are immutable and equal",
    )
    parser.add_argument(
        "--rank-only",
        action="store_true",
        help="Defer cancellation until every remaining group on the producer has zero advantage",
    )
    parser.add_argument(
        "--drain-first",
        action="store_true",
        help="Dispatch backward only onto GPUs whose decode queue has drained",
    )
    args = parser.parse_args()
    if args.drain_first and (args.mode != "pool" or not args.ordered):
        parser.error("Drain-first requires ordered pool scheduling")
    if args.rank_only and not args.cancel_uniform:
        parser.error("Rank-only requires --cancel-uniform")
    if args.cancel_uniform and (
        not args.ordered
        or args.batch_rng
        or args.engine_rng
        or args.corrected
        or not args.fixed_order
    ):
        parser.error(
            "Cancellation requires a fixed prompt order, request seeds and ordered reduction"
        )
    if args.response_limit != 256 and (
        not args.native_dense
        or any(
            (
                args.paired,
                args.pair_logs,
                args.schedules,
                args.shared_probes,
                args.audit_grad,
                args.probe_order,
            )
        )
    ):
        parser.error(
            "Long rollouts require dense training without short-only replay probes"
        )
    if args.batch_rng:
        assert args.probe_order or args.ordered
    if args.gemv:
        assert args.single_split
    if args.lock_design:
        assert not (
            args.replay
            or args.corrected
            or args.adaptive
            or args.fixed_order
            or args.paired
            or args.schedules
            or args.pair_logs
        )
        raw = [
            json.loads(line) for line in Path(args.lock_design).read_text().splitlines()
        ]
        assert len(raw) == args.steps
        for j, r in enumerate(raw):
            assert r["step"] == j + 1
            if j < 8:
                assert [s[0] for s in r["samples"]] == list(range(24 * j, 24 * (j + 1)))
            else:
                assert [x[0] for x in r["design"]] == [s[0] for s in r["samples"]]
                assert len({x[0] for x in r["design"]}) == 24
                assert all(
                    0 <= idx < 192 and 0 < w <= 2 and abs(8 * p * w - 1) < 1e-7
                    for idx, p, w in r["design"]
                )
        args.lock_design = [r.get("design") for r in raw]
        del raw
    if args.probe_order:
        assert (
            args.share_mlp
            and args.corrected
            and args.engine_rng
            and args.logs
            and args.steps == 32
        )
    if args.ordered:
        assert args.native_dense and not (
            args.engine_rng
            or args.paired
            or args.schedules
            or args.pair_logs
            or args.probe_order
        )
    if args.share_mlp:
        assert args.native_dense and not (
            args.paired or args.pair_logs or args.schedules or args.answer_head
        )
    assert not args.shared_probes or args.share_mlp
    if args.replay:
        assert not (args.corrected or args.fixed_order or args.adaptive)
        args.replay = [
            [s[0] for s in json.loads(line)["samples"]]
            for line in Path(args.replay).read_text().splitlines()
        ]
        assert len(args.replay) == args.steps
    if args.schedules:
        assert args.native_dense and args.engine_rng and args.logs
        assert not (
            args.paired
            or args.pair_logs
            or args.corrected
            or args.replay
            or args.adaptive
        )
    if args.pair_logs:
        assert args.engine_rng and args.native_dense and args.mode == "pool"
        assert not (args.adaptive or args.corrected or args.paired or args.logs)
    assert not args.answer_head or args.native_dense
    if args.corrected:
        assert not args.adaptive and not args.fixed_order and not args.paired
    plan = vars(args).pop("fixed_order")
    args.order = None
    if plan is not None:
        assert not args.paired and not args.adaptive
        args.order = json.loads(plan.read_text())
        assert len(args.order) == args.steps * 24
        assert set(args.order) == set(range(192))
        assert all(
            len(set(args.order[j : j + 24])) == 24
            for j in range(0, len(args.order), 24)
        )
    args.world = len(os.environ["CUDA_VISIBLE_DEVICES"].split(","))
    assert args.world in (4, 6)
    if args.native_dense:
        assert args.world == 6
    args.adapter = str(Path("long/adapter").resolve())
    args.hf_checkpoint = os.environ["MODEL"]
    out = Path(args.out).resolve()
    args.out = str(out)
    path = Path("results/long/rows.json")
    args.inputs = hashlib.sha256(path.read_bytes()).hexdigest()
    args.initial = hashlib.sha256(
        (Path(args.adapter) / "adapter_model.safetensors").read_bytes()
    ).hexdigest()
    bank = json.loads(path.read_text())
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    producers, learners = initialize(args)
    history = {}
    with (out / "steps.jsonl").open("x") as f:
        for step in range(args.steps):
            if args.probe_order:
                from experiments.p15_order import trial

                rec = trial(
                    step, args, bank["train"], history, producers, learners, run_step
                )
            elif args.schedules:
                from experiments.r2_schedules import compare

                rec = compare(
                    step, args, bank["train"], history, producers, learners, run_step
                )
            elif args.pair_logs:
                from experiments.dispatch_logpair import compare_step

                rec = compare_step(
                    step, args, bank["train"], history, producers, learners, run_step
                )
            elif args.paired and step >= 8:
                from experiments.dispatch_pair import crossover

                rec = crossover(
                    step, args, bank["train"], history, producers, learners, run_step
                )
            else:
                rec = run_step(step, args, bank["train"], history, producers, learners)
            print(json.dumps(rec, separators=(",", ":")), file=f, flush=True)
            print(
                "DISPATCH",
                step + 1,
                round(rec["seconds"], 3),
                sum(0 < sum(s[1]) < 4 for s in rec["samples"]),
                rec["grad"],
                flush=True,
            )
    after = evaluate(args.steps, producers, bank["valid"])
    assert (
        ray.get([p.publish.remote(args.steps + 1, args.adapter) for p in producers])
        == [args.steps + 1] * args.world
    )
    initial = evaluate(args.steps + 1, producers, bank["valid"])
    (out / "valid.json").write_text(
        json.dumps({"initial": initial, "after": after}, indent=2)
    )
    if args.share_mlp:
        if args.shared_probes:
            assert all(ray.get([l.check_native.remote() for l in learners]))
        info = ray.get([l.close_shared.remote() for l in learners])
        (out / "shared_end.json").write_text(json.dumps(info, indent=2))
    ray.shutdown()


if __name__ == "__main__":
    main()
