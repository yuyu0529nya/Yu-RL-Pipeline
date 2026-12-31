"""Measure real, unforced generation on two slow ranks from the fresh 2048 run."""

import hashlib
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

ROOT = Path("results/p23")


def watch(engine):
    import torch

    runner = engine.model_executor.driver_worker.model_runner
    marks = defaultdict(list)

    def tap(module, name, key):
        old = getattr(module, name)

        def measured(*args, **kwargs):
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            value = old(*args, **kwargs)
            b.record()
            marks[key].append((a, b))
            return value

        setattr(module, name, measured)

    for graph in runner.graph_runners[0].values():
        tap(graph, "forward", "decoder")
    tap(runner.get_model(), "forward", "prefill")
    tap(runner.get_model(), "compute_logits", "head")
    tap(runner.sampler, "forward", "sampler")
    return marks


def trace(prof):
    import torch

    data = defaultdict(lambda: [0, 0.0])
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            data[e.name][0] += 1
            data[e.name][1] += e.time_range.elapsed_us()
    return dict(data)


def measure(llm, mode, step, rank, folder, marks):
    import torch
    from vllm import SamplingParams

    raw = json.loads((ROOT / "base/steps.jsonl").read_text().splitlines()[step - 1])
    bank = json.loads(Path("results/long/rows.json").read_text())["train"]
    samples = raw["samples"][rank * 4 : rank * 4 + 4]
    seqs = [y for _, _, ys, _ in samples for y in ys]
    engine = llm.llm.llm_engine
    llm.publish(llm.version + 1, str((ROOT / "base" / f"v{step - 1}").resolve()))
    for j, (idx, _, _, _) in enumerate(samples):
        for k in range(4):
            seed = 271000 + (step - 1) * 10000 + idx * 4 + k
            params = SamplingParams(
                n=1,
                seed=seed,
                temperature=1.0,
                top_p=1.0,
                top_k=-1,
                logprobs=0,
                detokenize=False,
                max_tokens=2048,
            )
            engine.add_request(
                str((step - 1) * 16 + 4 * j + k),
                {"prompt_token_ids": bank[idx]["x"]},
                params,
                lora_request=llm.adapter,
            )
    results = {}
    stages = []
    kernels = {}
    cursor = 0
    prof = None
    while engine.has_unfinished_requests():
        cursor += 1
        marks.clear()
        if cursor == 1801 and step == 13:
            prof = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            )
            prof.start()
        start = time.perf_counter()
        outs = engine.step()
        elapsed = (time.perf_counter() - start) * 1000
        if cursor == 1809 and prof is not None:
            prof.stop()
            kernels = trace(prof)
            prof = None
        # Stage events use stream time. Synchronization only in the isolated probe.
        torch.cuda.synchronize()
        dt = {
            name: sum(a.elapsed_time(b) for a, b in pairs)
            for name, pairs in marks.items()
        }
        for out in outs:
            if out.finished:
                key = int(out.request_id) - (step - 1) * 16
                y = out.outputs[0]
                results[key] = [
                    (token, s[token].logprob, s[token].rank)
                    for token, s in zip(y.token_ids, y.logprobs, strict=True)
                ]
        stages.append(dict(cursor=cursor, n=len(outs), elapsed=elapsed, **dt))
    assert len(results) == 16
    diffs = sum([v[0] for v in results[i]] != seq for i, seq in enumerate(seqs))
    digest = hashlib.sha256(
        json.dumps([results[i] for i in range(16)]).encode()
    ).hexdigest()
    runner = engine.model_executor.driver_worker.model_runner
    layers = list(runner.get_model().lora_manager.modules.keys())
    info = {
        "mode": mode,
        "step": step,
        "rank": rank,
        "device": os.environ["CUDA_VISIBLE_DEVICES"],
        "diffs": diffs,
        "digest": digest,
        "layers": len(layers),
        "fast_calls": getattr(runner.sampler, "p23_calls", 0),
        "requests": len(results),
        "tokens": sum(len(v) for v in results.values()),
    }
    print("P23_PROFILE", info, len(stages), len(kernels), flush=True)
    (folder / f"{mode}_{step}.json").write_text(
        json.dumps({"info": info, "stages": stages, "kernels": kernels})
    )


def worker(mode, folder):
    from experiments.long_slime import RolloutEngine
    from experiments.p15_shrink import install as shrink
    from experiments.p23_ops import install

    install(mode)
    shrink(True)
    args = SimpleNamespace(
        hf_checkpoint=os.environ["MODEL"],
        graphs=True,
        gpu_fraction=0.42,
        response_limit=2048,
        engine_seed=0,
    )
    llm = RolloutEngine(args)
    marks = watch(llm.llm.llm_engine)
    for step, rank in [(13, 1), (16, 2)]:
        measure(llm, mode, step, rank, folder, marks)


def launch(folder, modes):
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(modes) <= len(devices) == 6
    folder.mkdir(parents=True, exist_ok=False)
    workers = {}
    for gpu, mode in zip(devices, modes):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
        with (folder / f"{mode}.log").open("x") as f:
            workers[mode] = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "experiments.p23_prof",
                    str(folder),
                    "worker",
                    mode,
                ],
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
            )
    codes = {k: p.wait() for k, p in workers.items()}
    print("PROBE", codes, flush=True)
    assert not any(codes.values()), codes


if __name__ == "__main__":
    if sys.argv[2] == "worker":
        worker(sys.argv[3], Path(sys.argv[1]))
    else:
        launch(Path(sys.argv[1]), sys.argv[2:])
