"""Only install the BF16 decoder path in the inference actor."""

import json
import os
import sys
from pathlib import Path

import ray

from experiments import dispatch
from experiments.p23_main import OperatorProducer


@ray.remote(num_cpus=0.5, num_gpus=0.5)
class DenseProducer(OperatorProducer.__ray_actor_class__):
    def __init__(self, args):
        from experiments.p24_ops import enable

        self.variant = os.environ["P24_MODE"]
        self.dense = None if self.variant == "share" else enable(self.variant)
        super().__init__(args)
        info = (
            self.dense.summary()
            if self.dense
            else {"variant": "share", "layers": 0, "escapes": 0, "bytes": 0}
        )
        gpu = self.ready()
        (Path(args.out) / f"dense_{gpu}.json").write_text(
            json.dumps({"gpu": gpu, **info})
        )
        print("P24_GEMV", gpu, info, flush=True)

    def mlp(self):
        from experiments.p24_share import export_extra

        return super().mlp(), export_extra(self.llm)


@ray.remote(num_cpus=0.5, num_gpus=0.5)
class SharedLearner(dispatch.Learner.__ray_actor_class__):
    def __init__(self, rank, url, args, shared):
        from experiments import p1_share
        from experiments.p24_share import bind_extra

        mlp, extra = shared
        original = p1_share.bind

        def bind(model, payload):
            refs = original(model, payload)
            self.extra = bind_extra(model, extra)
            return refs

        p1_share.bind = bind
        try:
            super().__init__(rank, url, args, mlp)
        finally:
            p1_share.bind = original

    def check_links(self):
        from experiments.p24_share import verify_extra

        return {**super().check_links(), **verify_extra(self.extra)}

    def close_shared(self):
        from experiments.p24_share import verify_extra

        info = verify_extra(self.extra)
        del self.extra
        return {**super().close_shared(), **info}


if __name__ == "__main__":
    assert os.environ["P23_MODE"] == "fast"
    dispatch.Producer = DenseProducer
    dispatch.Learner = SharedLearner
    (Path(sys.argv[1]) / "operators.json").write_text(json.dumps({"mode": "fast"}))
    dispatch.main()
