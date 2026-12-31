"""Only change Producer initialization. Reuse the P2 training and scheduling loop."""

import json
import os
import sys
from pathlib import Path

import ray

from experiments import dispatch
from experiments.p23_ops import MODES


@ray.remote(num_cpus=0.5, num_gpus=0.5)
class OperatorProducer(dispatch.Producer.__ray_actor_class__):
    """The installed Ray version exposes the undecorated P2 actor class."""

    def __init__(self, args):
        from experiments.p23_ops import check_adapter, install

        if not (
            args.gemv
            and args.rank_only
            and args.drain_first
            and args.logs
            and args.share_mlp
        ):
            raise ValueError("This fast path expects P2 safe mode")
        mode = os.environ["P23_MODE"]
        check_adapter(args.adapter)
        install(mode)
        super().__init__(args)
        self.folder = Path(args.out)
        self.mode = mode

    def publish(self, version, path):
        # Write a one-time runtime check after training and before evaluation.
        if version == 24:
            runner = self.llm.llm_engine.model_executor.driver_worker.model_runner
            n = len(runner.get_model().lora_manager.modules)
            calls = getattr(runner.sampler, "p23_calls", 0)
            gpu = self.ready()
            record = {"gpu": gpu, "mode": self.mode, "layers": n, "fast_calls": calls}
            (self.folder / f"worker_{gpu}.json").write_text(json.dumps(record))
        return super().publish(version, path)


def main():
    mode = os.environ["P23_MODE"]
    if mode not in MODES:
        raise ValueError(mode)
    dispatch.Producer = OperatorProducer
    (Path(sys.argv[1]) / "operators.json").write_text(json.dumps({"mode": mode}))
    dispatch.main()


if __name__ == "__main__":
    main()
