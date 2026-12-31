"""Stream-matched batched draws with the same cosine LR as the native actor."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import ray

from experiments import dispatch
from experiments.p23_plan import sha
from experiments.p27_route import run_step
from experiments.p27_task import CAP, GPUS, LR, STEPS, WIDTH, read
from experiments.p27_yu import FullLearner, HandoverProducer
from experiments.p28_plan import MIN, PEAK, rate
from experiments.p28_yu import CosineLearner, StreamProducer
from experiments.p29_eval import LOG


@ray.remote(num_cpus=0.5, num_gpus=0.5)
class Producer(HandoverProducer.__ray_actor_class__):
    def __init__(self, args):
        super().__init__(args)
        self.arm = args.arm
        self.finish_at = args.steps
        self.stream_seed = args.engine_seed
        assert self.mode == ("expand" if self.arm == "stock" else "fast")
        if self.arm != "stock":
            from experiments.p28_sample import install

            install()

    def groups(self, step, rows):
        yield from StreamProducer.__ray_actor_class__.groups(self, step, rows)

    def publish(self, version, path):
        if version == self.finish_at:
            runner = self.llm.llm_engine.model_executor.driver_worker.model_runner
            op = runner.sampler
            calls = getattr(op, "p28_calls", 0)
            module = op.forward.__module__
            assert (calls == 0) == (self.arm == "stock")
            assert not getattr(op, "p23_calls", 0)
            (self.folder / f"sampler_{self.ready()}.json").write_text(
                json.dumps(
                    {
                        "calls": calls,
                        "mode": self.mode,
                        "arm": self.arm,
                        "module": module,
                    }
                )
            )
        return super().publish(version, path)


def main(path, seed, n, arm):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == GPUS
    assert arm in {"yu", "lr", "data", "stock"} and n in (2, STEPS)
    base = Path("long/p28") if arm == "data" else LOG
    file = base / ("bank.json" if arm == "data" else "mix.json")
    bank = read(file)[: 192 if arm == "data" else 4800]
    for row in bank:
        assert 151643 not in row["x"]
        row["x"] = [151643] * (WIDTH - len(row["x"])) + row["x"]
    order = read(base / f"{seed}.order")[: n * 24]
    assert len(order) == 24 * n
    args = SimpleNamespace(
        world=6,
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
        # Only the early observer pilot used custom LoRA-A. The timed jobs
        # use stock Punica shrink, retaining P24/P25 backbone kernels.
        single_split=False,
        gemv=True,
        engine_rng=True,
        gpu_fraction=0.42,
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
        "lr": LR if arm == "lr" else PEAK,
        "schedule": "constant" if arm == "lr" else "cosine",
        "minimum": 1.0 if arm == "lr" else MIN,
        "stream": "v0_continuous",
        "backend": "p29",
        "sampler": "stock" if arm == "stock" else "compact",
        "shrink": "vllm",
    }
    (path / "config.json").write_text(json.dumps(cfg, indent=2))
    dispatch.Producer = Producer
    dispatch.Learner = FullLearner if arm == "lr" else CosineLearner
    producers, learners = dispatch.initialize(args)
    with (path / "steps.jsonl").open("x") as f:
        for step in range(n):
            r = run_step(step, args, bank, producers, learners)
            assert not r["canceled"]
            r["lr"] = LR if arm == "lr" else rate(step)
            print(json.dumps(r, separators=(",", ":")), file=f, flush=True)
            nt = sum(len(y) for _, _, ys, _ in r["samples"] for y in ys)
            print(
                "P29_STEP",
                step + 1,
                round(r["seconds"], 3),
                nt,
                sum(sum(s[1]) for s in r["samples"]),
                r["grad"],
                flush=True,
            )
    info = ray.get([l.close_shared.remote() for l in learners])
    (path / "shared_end.json").write_text(json.dumps(info, indent=2))
    ray.shutdown()


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
