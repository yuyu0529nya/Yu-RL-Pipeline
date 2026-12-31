"""Six-GPU variants. The original vLLM sampling and the P3-2 dispatcher stay fixed."""

import json
import os
import sys
import time
from pathlib import Path

import ray

from experiments import p32_yu
from experiments.p33_overlap import Exchange, pipeline
from experiments.p33_sync import apply_gather


@ray.remote(num_cpus=0.5, num_gpus=0.5)
class Learner(p32_yu.SizedLearner.__ray_actor_class__):
    def __init__(self, rank, url, args, shared):
        super().__init__(rank, url, args, shared)
        self.options = json.loads((self.out / "variant.json").read_text())
        self.comm = self.options["comm"]
        self.kernel = self.options["train"]
        if self.comm == "overlap":
            self.exchange = Exchange(self.params)

    def backward(self, step, groups, reset=True):
        if self.kernel == "mlp":
            return super().backward(step, groups, reset)
        import torch

        from experiments.p34_train import compute

        assert self.version == step and len(groups) == 1 and reset
        self.optim.zero_grad(set_to_none=True)
        start = time.perf_counter()
        compute(self, groups[0], self.kernel)
        torch.cuda.synchronize()
        return [start, time.perf_counter(), 1]

    def exchange_one(self, step, slot):
        assert self.version == step and self.comm == "overlap" and slot in self.parts
        self.exchange.advance(self.parts, slot)
        return len(self.exchange.started)

    def ordered_reduce(self, slots):
        if self.comm == "gather":
            return apply_gather(self, slots)
        if self.comm == "overlap":
            flat = self.exchange.finish(getattr(self, "parts", {}), slots)
            return self.apply_gradient(flat)
        assert self.comm == "dense"
        return super().ordered_reduce(slots)


@ray.remote(num_cpus=0.5, num_gpus=0.5)
class Producer(p32_yu.Producer.__ray_actor_class__):
    def __init__(self, args):
        from experiments.p34_decode import configure

        spec = json.loads((Path(args.out) / "variant.json").read_text())
        self.mode34 = configure(spec["decode"])
        super().__init__(args)
        self.mode34.install(self.llm.llm_engine)

    def publish(self, version, path):
        result = super().publish(version, path)
        if version == self.finish_at:
            info = self.mode34.summary(self.llm.llm_engine)
            (self.folder / f"vocab_{self.ready()}.json").write_text(json.dumps(info))
        return result


def main(folder, seed, n, projection, comm, decode, train):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,1,2,3,6,7"
    assert comm in ("gather", "dense", "overlap")
    settings = {"comm": comm, "decode": decode, "train": train}
    with (folder / "variant.json").open("x") as f:
        json.dump(settings, f)
    if decode != "none":
        p32_yu.Producer = Producer
    if comm != "dense" or train != "mlp":
        p32_yu.SizedLearner = Learner
    if comm == "overlap":
        p32_yu.p32_route.run_step = pipeline(p32_yu.p32_route.run_step)
    p32_yu.main(folder, int(seed), int(n), projection, "pool", "mlp")


if __name__ == "__main__":
    main(Path(sys.argv[1]), *sys.argv[2:])
