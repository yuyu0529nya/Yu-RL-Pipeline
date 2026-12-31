"""Stream-matched batched draws with the same cosine LR as the native actor."""

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import ray

from experiments import dispatch
from experiments.p23_plan import sha
from experiments.p27_route import run_step
from experiments.p27_task import CAP, GPUS, WIDTH, fields, read, reward
from experiments.p27_yu import FullLearner, HandoverProducer
from experiments.p28_data import LOG
from experiments.p28_plan import MIN, PEAK, rate


@ray.remote(num_cpus=0.5, num_gpus=0.5)
class StreamProducer(HandoverProducer.__ray_actor_class__):
    def __init__(self, args):
        from experiments.p28_sample import install

        super().__init__(args)
        self.stream_seed = args.engine_seed
        install()
        if os.getenv("P28_OBSERVE"):
            from experiments import p28_observer

            p28_observer.install()

    def groups(self, step, rows):
        """Match native EOS/cap exactly. Do not use first-tool reward certificates."""
        import torch
        from vllm import SamplingParams

        if step == 0:
            torch.cuda.manual_seed(self.stream_seed)
        else:
            torch.cuda.set_rng_state(self.draws)
        before = torch.cuda.get_rng_state()
        assert not step or torch.equal(self.draws, before)

        assert self.version == step and len(rows) == 4
        start = time.perf_counter()
        engine = self.llm.llm_engine
        assert not engine.has_unfinished_requests()
        replies = [[None] * 4 for _ in rows]
        for j, (idx, row) in enumerate(rows):
            for k in range(4):
                params = SamplingParams(
                    n=1,
                    seed=None,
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
        self.draws = torch.cuda.get_rng_state()
        assert not torch.equal(before, self.draws)
        with (self.folder / f"draws_{self.ready()}.jsonl").open("a") as f:
            f.write(json.dumps([step + 1, before.tolist(), self.draws.tolist()]) + "\n")


@ray.remote(num_cpus=0.5, num_gpus=0.5)
class CosineLearner(FullLearner.__ray_actor_class__):
    def apply_gradient(self, flat):
        lr = rate(self.version)
        for g in self.optim.param_groups:
            g["lr"] = lr
        result = super().apply_gradient(flat)
        assert all(g["lr"] == lr for g in self.optim.param_groups)
        return result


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
        # Only the early observer pilot used custom LoRA-A. The timed jobs
        # use stock Punica shrink, retaining P24/P25 backbone kernels.
        single_split=n == 3,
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
        "inputs": sha(LOG / "bank.json"),
        "initial": sha(Path(args.adapter) / "adapter_model.safetensors"),
        "stop": "EOS or 1280",
        "width": WIDTH,
        "lr": PEAK,
        "schedule": "cosine",
        "minimum": MIN,
        "stream": "v0_continuous",
        "backend": "p28_stream",
        "shrink": "p15" if n == 3 else "vllm",
    }
    (path / "config.json").write_text(json.dumps(cfg, indent=2))
    dispatch.Producer = StreamProducer
    dispatch.Learner = CosineLearner
    producers, learners = dispatch.initialize(args)
    with (path / "steps.jsonl").open("x") as f:
        for step in range(n):
            r = run_step(step, args, bank, producers, learners)
            assert not r["canceled"]
            r["lr"] = rate(step)
            print(json.dumps(r, separators=(",", ":")), file=f, flush=True)
            nt = sum(len(y) for _, _, ys, _ in r["samples"] for y in ys)
            print(
                "P28_STEP",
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
