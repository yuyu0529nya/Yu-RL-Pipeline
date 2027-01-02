"""Yu's P3-4 training and generation kernels on GSM8K, ordinary sampling."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import ray

from experiments import dispatch, p32_route, p34_yu, p44_task, p211_route
from experiments.p44_task import LOG
from experiments.p211_route import rate
from experiments.p421_plan import DEVICES, SEEDS, read, sha


@ray.remote(num_cpus=0.5, num_gpus=0.5)
class Producer(p34_yu.Producer.__ray_actor_class__):
    def __init__(self, args):
        super().__init__(args)
        assert self.arm == "iid" and self.strata is None
        # Only this producer's isolated Ray process uses the new scoring function.
        p211_route.fields = p44_task.fields
        p211_route.reward = p44_task.reward


def main(path, seed, steps):
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == DEVICES
    assert steps in (2, 24) and seed in SEEDS
    file = LOG / f"{seed}.json"
    bank = read(file)["train"][: steps * 24]
    assert len(bank) == steps * 24
    for item in bank:
        assert 0 < len(item["x"]) <= 1536 and 151643 not in item["x"]
        item["x"] = [151643] * (1536 - len(item["x"])) + item["x"]
    args = SimpleNamespace(
        world=6,
        arm="iid",
        out=str(path.resolve()),
        adapter=str(Path("long/adapter").resolve()),
        hf_checkpoint=os.environ["MODEL"],
        steps=steps,
        seed=seed,
        engine_seed=seed - 271000,
        order=list(range(len(bank))),
        mode="pool",
        graphs=True,
        logs=True,
        native_dense=True,
        share_mlp=True,
        single_split=False,
        gemv=True,
        engine_rng=True,
        gpu_fraction=0.42,
        ordered=True,
        drain_first=True,
        response_limit=1280,
        rank_only=True,
        cancel_uniform=False,
        scheduler="pool",
        kernel="mlp",
        projection="native",
    )
    with (path / "config.json").open("x") as f:
        json.dump(
            dict(
                **vars(args),
                task="gsm8k",
                inputs=sha(file),
                initial=sha(Path(args.adapter) / "adapter_model.safetensors"),
                width=1536,
                lr=8e-5,
                schedule="cosine",
                minimum=0.25,
                sampler="compact",
            ),
            f,
            indent=2,
        )
    with (path / "variant.json").open("x") as f:
        json.dump(dict(comm="dense", decode="gate+vocab+final", train="shared+head"), f)
    dispatch.Producer = Producer
    dispatch.Learner = p34_yu.Learner
    try:
        producers, learners = dispatch.initialize(args)
        with (path / "steps.jsonl").open("x") as f:
            for step in range(steps):
                data = p32_route.run_step(step, args, bank, producers, learners)
                assert not data["canceled"]
                data["lr"] = rate(step, steps)
                print(json.dumps(data, separators=(",", ":")), file=f, flush=True)
                print("GSM_STEP", step + 1, data["seconds"], data["grad"], flush=True)
        received = ray.get([actor.close_shared.remote() for actor in learners])
        (path / "shared_end.json").write_text(json.dumps(received))
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
