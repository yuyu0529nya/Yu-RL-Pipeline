"""Full-history online GRPO with group-dispatched masked backward."""

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import ray

from experiments import dispatch
from experiments.p23_plan import sha
from experiments.p25_main import TailLearner, TileProducer
from experiments.p27_route import run_step
from experiments.p27_task import CAP, GPUS, LOG, LR, WIDTH, fields, read, reward


@ray.remote(num_cpus=0.5, num_gpus=0.5)
class HandoverProducer(TileProducer.__ray_actor_class__):
    def __init__(self, args):
        # The P2 engine reserves 768 + response_limit. Pass the total
        # sequence budget explicitly, while sampling to CAP below.
        engine_args = SimpleNamespace(
            **{**vars(args), "response_limit": WIDTH + CAP - 768}
        )
        super().__init__(engine_args)
        self.response_limit = CAP

    def groups(self, step, rows):
        """Match native EOS/cap exactly. Do not use first-tool reward certificates."""
        from vllm import SamplingParams

        assert self.version == step and len(rows) == 4
        start = time.perf_counter()
        engine = self.llm.llm_engine
        assert not engine.has_unfinished_requests()
        replies = [[None] * 4 for _ in rows]
        for j, (idx, row) in enumerate(rows):
            for k in range(4):
                params = SamplingParams(
                    n=1,
                    seed=self.seed + step * 10000 + idx * 4 + k,
                    temperature=1.0,
                    top_p=1.0,
                    top_k=-1,
                    logprobs=0,
                    detokenize=False,
                    max_tokens=CAP,
                )
                engine.add_request(
                    str(step * 16 + 4 * j + k),
                    {"prompt_token_ids": [v for v in row["x"] if v != 151643]},
                    params,
                    lora_request=self.adapter,
                )
        while engine.has_unfinished_requests():
            for res in engine.step():
                if not res.finished:
                    continue
                j, k = divmod(int(res.request_id) - step * 16, 4)
                seq = list(res.outputs[0].token_ids)
                assert 0 < len(seq) <= CAP and (
                    len(seq) == CAP or seq[-1] in (151643, 151645)
                )
                assert replies[j][k] is None
                replies[j][k] = seq
                if all(replies[j]):
                    texts = self.tok.batch_decode(replies[j], skip_special_tokens=True)
                    scores = [
                        reward(fields(t, rows[j][1]["gold"], self.tok)) for t in texts
                    ]
                    yield j, replies[j], scores, start, time.perf_counter(), []
        assert all(all(q) for q in replies)


@ray.remote(num_cpus=0.5, num_gpus=0.5)
class FullLearner(TailLearner.__ray_actor_class__):
    def __init__(self, rank, url, args, shared):
        super().__init__(rank, url, args, shared)
        for g in self.optim.param_groups:
            g["lr"] = LR

    def backward(self, step, groups, reset=True):
        import torch

        from experiments.p27_loss import backward

        assert self.version == step and len(groups) == 1 and reset
        self.optim.zero_grad(set_to_none=True)
        start = time.perf_counter()
        backward(self, groups[0])
        torch.cuda.synchronize()
        return [start, time.perf_counter(), 1]

    def response_shard(self, step, slot, group, ranks):
        import torch

        from experiments.p25_precision import match_shape
        from experiments.p25_split import OrderedGrad
        from experiments.p27_loss import backward

        assert self.version == step
        start = time.perf_counter()
        self.optim.zero_grad(set_to_none=True)
        with match_shape(self), OrderedGrad(self, ranks) as collector:
            backward(self, group, ranks.index(self.rank), len(ranks))
        flat = collector.flat()
        if self.rank == ranks[0]:
            parts = self.__dict__.setdefault("parts", {})
            assert slot not in parts and flat is not None
            parts[slot] = flat
        else:
            assert flat is None
        torch.cuda.synchronize()
        return [start, time.perf_counter(), int(self.rank == ranks[0]), collector.bytes]


def main(path, seed, n):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == GPUS
    bank = read(LOG / "bank.json")[:192]
    for row in bank:
        assert 151643 not in row["x"]
        row["x"] = [151643] * (WIDTH - len(row["x"])) + row["x"]
    order = read(LOG / f"{seed}.order")[: n * 24]
    assert len(order) == 24 * n
    args = SimpleNamespace(
        world=6,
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
        single_split=True,
        gemv=True,
        engine_rng=False,
        gpu_fraction=0.42,
        ordered=True,
        drain_first=True,
        response_limit=CAP,
        rank_only=True,
        cancel_uniform=False,
    )
    cfg = {
        **vars(args),
        "inputs": sha(LOG / "bank.json"),
        "initial": sha(Path(args.adapter) / "adapter_model.safetensors"),
        "stop": "EOS or 1280",
        "width": WIDTH,
        "lr": LR,
        "backend": "p25_both",
    }
    (path / "config.json").write_text(json.dumps(cfg, indent=2))
    dispatch.Producer = HandoverProducer
    dispatch.Learner = FullLearner
    producers, learners = dispatch.initialize(args)
    with (path / "steps.jsonl").open("x") as f:
        for step in range(n):
            r = run_step(step, args, bank, producers, learners)
            assert not r["canceled"]
            print(json.dumps(r, separators=(",", ":")), file=f, flush=True)
            nt = sum(len(y) for _, _, ys, _ in r["samples"] for y in ys)
            print(
                "P27_STEP",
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
    main(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
