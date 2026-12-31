"""Switch decoder and scheduler independently without changing the P2-4 defaults."""

import json
import os
import sys
from pathlib import Path

import ray

from experiments import dispatch
from experiments.p24_main import DenseProducer, SharedLearner
from experiments.p25_route import run_step


@ray.remote(num_cpus=0.5, num_gpus=0.5)
class TileProducer(DenseProducer.__ray_actor_class__):
    def __init__(self, args):
        from experiments.p25_install import activate

        info = activate()
        super().__init__(args)
        (Path(args.out) / f"tile_{self.ready()}.json").write_text(
            json.dumps(info.summary())
        )


@ray.remote(num_cpus=0.5, num_gpus=0.5)
class TailLearner(SharedLearner.__ray_actor_class__):
    def __init__(self, rank, url, args, shared=None):
        from experiments.p25_split import initialize

        super().__init__(rank, url, args, shared)
        initialize(self)

    def response_shard(self, step, slot, group, ranks):
        from experiments.p25_split import split

        flat, trace, traffic = split(self, step, group, ranks)
        if self.rank == ranks[0]:
            parts = self.__dict__.setdefault("parts", {})
            assert slot not in parts and flat is not None
            parts[slot] = flat
        else:
            assert flat is None
        return [*trace, traffic]


if __name__ == "__main__":
    mode = os.environ["P25_MODE"]
    assert mode in {"tile", "tail", "both"}
    assert os.environ["P23_MODE"] == "fast" and os.environ["P24_MODE"] == "wide_3"
    dispatch.Producer = TileProducer if mode in ("tile", "both") else DenseProducer
    dispatch.Learner = SharedLearner
    if mode in ("tail", "both"):
        dispatch.Learner = TailLearner
        dispatch.run_step = run_step
    (Path(sys.argv[1]) / "operators.json").write_text(
        json.dumps({"mode": "fast", "p25": mode})
    )
    dispatch.main()
