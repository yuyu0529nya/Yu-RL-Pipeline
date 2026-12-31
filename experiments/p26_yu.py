"""P2-5 tiled decoder, shared weights and tail scheduling with full completions."""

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
from experiments.p25_route import run_step
from experiments.p26_task import CAP, GPUS, LOG, read, score


@ray.remote(num_cpus=0.5, num_gpus=0.5)
class HandoverProducer(TileProducer.__ray_actor_class__):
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
                    {"prompt_token_ids": row["x"]},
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
                    scores = [score(t, rows[j][1]["gold"]) for t in texts]
                    yield j, replies[j], scores, start, time.perf_counter(), []
        assert all(all(q) for q in replies)


def main(path, seed, n):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == GPUS
    bank = read(LOG / "bank.json")[:192]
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
        "stop": "EOS or 2048",
        "backend": "p25_both",
    }
    (path / "config.json").write_text(json.dumps(cfg, indent=2))
    dispatch.Producer = HandoverProducer
    dispatch.Learner = TailLearner
    producers, learners = dispatch.initialize(args)
    history = {}
    # P2-5's dispatcher expects six-field group records (including a list of cuts).
    # HandoverProducer supplies an empty list and never cancels a request.
    route = SimpleNamespace(**{**vars(args), "cancel_uniform": True})
    with (path / "steps.jsonl").open("x") as f:
        for step in range(n):
            r = run_step(step, route, bank, history, producers, learners)
            assert not r["canceled"]
            print(json.dumps(r, separators=(",", ":")), file=f, flush=True)
            nt = sum(len(y) for _, _, ys, _ in r["samples"] for y in ys)
            print(
                "P26_STEP",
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
