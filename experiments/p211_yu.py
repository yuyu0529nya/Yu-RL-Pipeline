"""Fixed global 24 x 4 GRPO on a variable number of colocated replicas."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import ray

from experiments import dispatch
from experiments.p23_plan import sha
from experiments.p27_task import CAP, WIDTH, read
from experiments.p27_yu import FullLearner, HandoverProducer
from experiments.p28_plan import MIN, PEAK
from experiments.p211_route import devices, generate, rate, run_step, tail_teams

LOG = Path("long/p211")


@ray.remote(num_cpus=0.5, num_gpus=0.5)
class Producer(HandoverProducer.__ray_actor_class__):
    def __init__(self, args):
        super().__init__(args)
        self.arm = args.arm
        self.width = 24 // args.world
        self.finish_at = args.steps
        self.stream_seed = args.engine_seed
        self.strata = None
        assert self.mode == "fast"
        if self.arm == "yu":
            from experiments.p211_sampler import install

            self.strata = install()
            assert self.strata is not None
        else:
            from experiments.p28_sample import install

            assert self.arm == "iid"
            install()

    def groups(self, step, rows):
        yield from generate(self, step, rows)

    def publish(self, version, path):
        if version == self.finish_at:
            runner = self.llm.llm_engine.model_executor.driver_worker.model_runner
            op = runner.sampler
            calls = getattr(op, "p28_calls", 0)
            module = op.forward.__module__
            assert calls > 0 and not getattr(op, "p23_calls", 0)
            assert module == (
                "experiments.p211_sampler"
                if self.arm == "yu"
                else "experiments.p28_sample"
            )
            info = {
                "calls": calls,
                "mode": self.mode,
                "arm": self.arm,
                "module": module,
            }
            (self.folder / f"sampler_{self.ready()}.json").write_text(json.dumps(info))
        return super().publish(version, path)


@ray.remote(num_cpus=0.5, num_gpus=0.5)
class Learner(FullLearner.__ray_actor_class__):
    def __init__(self, rank, url, args, shared):
        with tail_teams(args.world):
            super().__init__(rank, url, args, shared)
        self.steps = args.steps

    def apply_gradient(self, flat):
        lr = rate(self.version, self.steps)
        for g in self.optim.param_groups:
            g["lr"] = lr
        result = super().apply_gradient(flat)
        assert all(g["lr"] == lr for g in self.optim.param_groups)
        return result


def main(path, seed, n, arm="yu"):
    assert __debug__ and arm in {"yu", "iid"} and n > 0
    ids = devices(os.environ["CUDA_VISIBLE_DEVICES"])
    fraction = float(os.environ.get("P211_GPU_FRACTION", "0.42"))
    assert 0 < fraction < 1
    file = LOG / "mix.json"
    bank = read(file)
    order = read(LOG / f"{seed}.order")[: n * 24]
    assert len(order) == n * 24
    assert all(type(i) is int and 0 <= i < len(bank) for i in order)
    for row in bank:
        assert 0 < len(row["x"]) <= WIDTH and 151643 not in row["x"]
        row["x"] = [151643] * (WIDTH - len(row["x"])) + row["x"]
    args = SimpleNamespace(
        world=len(ids),
        arm=arm,
        out=str(path.resolve()),
        adapter=str(Path("long/adapter").resolve()),
        hf_checkpoint=os.environ["MODEL"],
        steps=n,
        seed=seed,
        engine_seed=seed - 271000,
        order=order,
        mode="pool",
        graphs=True,
        logs=True,
        native_dense=True,
        share_mlp=True,
        single_split=False,
        gemv=True,
        engine_rng=True,
        gpu_fraction=fraction,
        ordered=True,
        drain_first=True,
        response_limit=CAP,
        rank_only=True,
        cancel_uniform=False,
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
        "sampler": "stratified" if arm == "yu" else "compact",
        "shrink": "vllm",
    }
    path.mkdir(parents=True, exist_ok=True)
    with (path / "config.json").open("x") as f:
        json.dump(cfg, f, indent=2)
    dispatch.Producer = Producer
    dispatch.Learner = Learner
    try:
        producers, learners = dispatch.initialize(args)
        with (path / "steps.jsonl").open("x") as f:
            for step in range(n):
                r = run_step(step, args, bank, producers, learners)
                assert not r["canceled"]
                r["lr"] = rate(step, n)
                print(json.dumps(r, separators=(",", ":")), file=f, flush=True)
                nt = sum(len(y) for _, _, ys, _ in r["samples"] for y in ys)
                print(
                    "P211_STEP",
                    step + 1,
                    round(r["seconds"], 3),
                    nt,
                    sum(sum(s[1]) for s in r["samples"]),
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
    parser.add_argument("n", type=int)
    parser.add_argument("arm", choices=("yu", "iid"), nargs="?", default="yu")
    options = parser.parse_args()
    main(options.out, options.seed, options.n, options.arm)
