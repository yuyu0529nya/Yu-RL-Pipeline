"""P3-2 six-way GRPO. Reuse the frozen P3-1 model, rollout and ordered update."""

import argparse
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import ray

from experiments import dispatch, p32_route, p211_route
from experiments.p23_plan import sha
from experiments.p27_task import CAP, WIDTH, read
from experiments.p28_plan import MIN, PEAK
from experiments.p32_compact import compute
from experiments.p211_yu import LOG, Learner, Producer


@ray.remote(num_cpus=0.5, num_gpus=0.5)
class SizedLearner(Learner.__ray_actor_class__):
    def __init__(self, rank, url, args, shared):
        super().__init__(rank, url, args, shared)
        self.kernel = args.kernel

    def backward(self, step, groups, reset=True):
        import torch

        assert self.version == step and len(groups) == 1 and reset
        self.optim.zero_grad(set_to_none=True)
        start = time.perf_counter()
        compute(self, groups[0], self.kernel)
        torch.cuda.synchronize()
        return [start, time.perf_counter(), 1]


def main(path, seed, steps, projection, scheduler, kernel):
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == "0,1,2,3,6,7"
    assert projection in ("native", "stable") and scheduler in (
        "legacy",
        *p32_route.MODES,
    )
    assert kernel in ("dense", "compact", "mlp", "head", "both_aligned", "aligned")
    file = LOG / "mix.json"
    bank = read(file)
    order = read(LOG / f"{seed}.order")[: steps * 24]
    assert len(order) == steps * 24 and seed in (271000, 271041, 271097)
    for row in bank:
        assert 0 < len(row["x"]) <= WIDTH and 151643 not in row["x"]
        row["x"] = [151643] * (WIDTH - len(row["x"])) + row["x"]
    args = SimpleNamespace(
        world=6,
        arm="yu",
        out=str(path.resolve()),
        adapter=str(Path("long/adapter").resolve()),
        hf_checkpoint=os.environ["MODEL"],
        steps=steps,
        seed=seed,
        engine_seed=seed - 271000,
        order=order,
        mode="pool",
        graphs=True,
        logs=True,
        native_dense=True,
        share_mlp=True,
        single_split=projection == "stable",
        gemv=True,
        engine_rng=True,
        gpu_fraction=0.42,
        ordered=True,
        drain_first=True,
        response_limit=CAP,
        rank_only=True,
        cancel_uniform=False,
        scheduler=scheduler,
        kernel=kernel,
        projection=projection,
    )
    cfg = {
        **vars(args),
        "inputs": sha(file),
        "initial": sha(Path(args.adapter) / "adapter_model.safetensors"),
        "stop": "EOS or 1280",
        "width": WIDTH,
        "lr": PEAK,
        "schedule": "cosine",
        "minimum": MIN,
        "stream": "v0_continuous",
        "backend": "p211",
        "sampler": "stratified",
        "shrink": "p15_gemv" if args.single_split else "vllm",
    }
    with (path / "config.json").open("x") as f:
        json.dump(cfg, f, indent=2)
    dispatch.Producer = Producer
    dispatch.Learner = Learner if kernel == "dense" else SizedLearner
    fn = p211_route.run_step if scheduler == "legacy" else p32_route.run_step
    try:
        producers, learners = dispatch.initialize(args)
        with (path / "steps.jsonl").open("x") as f:
            for step in range(steps):
                r = fn(step, args, bank, producers, learners)
                assert not r["canceled"]
                r["lr"] = p211_route.rate(step, steps)
                print(json.dumps(r, separators=(",", ":")), file=f, flush=True)
                nt = sum(len(y) for _, _, ys, _ in r["samples"] for y in ys)
                print(
                    "P32_STEP",
                    step + 1,
                    round(r["seconds"], 3),
                    nt,
                    round(r["gen"], 3),
                    round(r["tail"], 3),
                    len(r["routes"]),
                    r["grad"],
                    flush=True,
                )
        info = ray.get([l.close_shared.remote() for l in learners])
        (path / "shared_end.json").write_text(json.dumps(info, indent=2))
    finally:
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("steps", type=int)
    parser.add_argument("projection")
    parser.add_argument("scheduler")
    parser.add_argument("kernel")
    options = parser.parse_args()
    main(*vars(options).values())
