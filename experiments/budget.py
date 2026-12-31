"""Reallocate a fixed 7B sampling budget from past binary rewards only."""

import json
import multiprocessing as mp
import os
import random
import tempfile
import time
from pathlib import Path

from experiments.tool_calls import END, score

PILOT = Path("results/seven/calls")
ARMS = ("uniform", "adaptive")


def plan(arm, step, history):
    rng = random.Random(14871 + step)
    ids = list(range(576))
    rng.shuffle(ids)
    if arm == "uniform":
        chosen = ids[:144]
    else:
        # Rank by posterior mean uncertainty. Maintain a 50% exploration budget.
        def key(i):
            total, count = history[i]
            p = (total + 0.5) / (count + 1)
            return p * (1 - p)

        best = sorted(ids, key=key, reverse=True)[:72]
        chosen = best + [i for i in ids if i not in set(best)][:72]
        rng.shuffle(chosen)
    return chosen


def ingest(history, samples):
    for g in samples:
        k = g["idx"]
        s, n = history.get(k, (0, 0))
        history[k] = (s + sum(a[2] for a in g["scores"]), n + len(g["scores"]))


def initial():
    history = {}
    for f in sorted(PILOT.glob("rank*.json")):
        ingest(history, json.loads(f.read_text())["samples"])
    assert set(history) == set(range(576))
    return history


def worker(rank, devices, barrier, out):
    os.environ.update(
        CUDA_VISIBLE_DEVICES=devices[rank],
        VLLM_USE_V1="1",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_NO_USAGE_STATS="1",
        VLLM_HOST_IP="127.0.0.1",
        VLLM_PORT=str(22150 + rank * 35),
    )
    with tempfile.TemporaryDirectory(prefix="budget-") as rpc:
        os.environ["VLLM_RPC_BASE_PATH"] = rpc
        import torch
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        rows = json.loads((PILOT / "requests.json").read_text())["train"]
        model = os.environ["MODEL"]
        tok = AutoTokenizer.from_pretrained(model)
        (stop,) = tok.encode(END, add_special_tokens=False)
        llm = LLM(
            model=model,
            seed=271,
            dtype="bfloat16",
            enable_prefix_caching=True,
            enforce_eager=True,
            gpu_memory_utilization=0.71,
            max_model_len=1792,
            generation_config="vllm",
            max_num_seqs=96,
            max_num_batched_tokens=8192,
            disable_log_stats=True,
        )

        def sample(ids, step):
            prompts = [{"prompt_token_ids": rows[i]["x"]} for i in ids]
            params = [
                SamplingParams(
                    n=4,
                    temperature=1.0,
                    top_p=1.0,
                    top_k=-1,
                    max_tokens=128,
                    stop_token_ids=[stop],
                    seed=82000 + step * 5000 + 4 * i,
                    detokenize=False,
                    logprobs=0,
                )
                for i in ids
            ]
            requests = llm.generate(prompts, params, use_tqdm=False)
            result = []
            for i, req in zip(ids, requests):
                y = [list(o.token_ids) for o in req.outputs]
                old = [
                    [p[t].logprob for p, t in zip(o.logprobs, o.token_ids)]
                    for o in req.outputs
                ]
                scores = [
                    score(
                        tok.decode(ans, clean_up_tokenization_spaces=False),
                        rows[i]["gold"],
                    )
                    for ans in y
                ]
                result.append({"idx": i, "y": y, "scores": scores, "old": old})
            return result

        try:
            sample([rank, rank + 6], 8)
            state = {arm: initial() for arm in ARMS}
            for step in range(4):
                for arm in ARMS if step % 2 == 0 else ARMS[::-1]:
                    llm.reset_prefix_cache()
                    barrier.wait()
                    start = time.time()
                    ids = plan(arm, step, state[arm])[rank::6]
                    draws = sample(ids, step)
                    torch.cuda.synchronize()
                    # Share observed counts only. Include feedback cost in both arms.
                    tag = out / f"{arm}-{step}"
                    compact = [{"idx": g["idx"], "scores": g["scores"]} for g in draws]
                    (out / f"{tag.name}-{rank}.feedback").write_text(
                        json.dumps(compact)
                    )
                    barrier.wait()
                    for j in range(6):
                        ingest(
                            state[arm],
                            json.loads((out / f"{tag.name}-{j}.feedback").read_text()),
                        )
                    barrier.wait()
                    end = time.time()
                    (out / f"{tag.name}-{rank}.json").write_text(
                        json.dumps(
                            {
                                "start": start,
                                "end": end,
                                "gpu": devices[rank],
                                "samples": draws,
                            }
                        )
                    )
                    if rank == 0:
                        print("result", arm, step, round(end - start, 3), flush=True)
        finally:
            if torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()


if __name__ == "__main__":
    ctx = mp.get_context("spawn")
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(devices) == 6
    barrier = ctx.Barrier(6, timeout=220)
    jobs = [
        ctx.Process(
            target=worker, args=(i, devices, barrier, Path(os.environ["OFFLINE_OUT"]))
        )
        for i in range(6)
    ]
    for j in jobs:
        j.start()
    while any(j.is_alive() for j in jobs):
        if any(j.exitcode not in (None, 0) for j in jobs):
            barrier.abort()
            for j in jobs:
                if j.is_alive():
                    j.terminate()
            break
        time.sleep(0.5)
    for j in jobs:
        j.join()
    if any(j.exitcode for j in jobs):
        raise SystemExit(1)
