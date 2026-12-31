"""One independent native vLLM V1 engine per GPU. No train workers in this arm."""

import json
import multiprocessing as mp
import os
import tempfile
import time
from pathlib import Path


def worker(rank, cards, barrier, out):
    os.environ.update(
        CUDA_VISIBLE_DEVICES=cards[rank],
        VLLM_HOST_IP="127.0.0.1",
        VLLM_PORT=str(21722 + rank * 40),
        VLLM_USE_V1="1",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_NO_USAGE_STATS="1",
        DO_NOT_TRACK="1",
    )
    with tempfile.TemporaryDirectory(prefix="rla-") as path:
        os.environ["VLLM_RPC_BASE_PATH"] = path
        import torch.distributed as dist

        try:
            measure(rank, cards, barrier, out)
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()


def measure(rank, cards, barrier, out):
    from types import SimpleNamespace

    import torch
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    from experiments.actor_data import K, R, digest, rewards
    from experiments.six_rollout import batch_inputs, dataset, sha

    base = Path(os.environ["BASE"])
    adapter = base / "results/dual-balanced-137/adapter"
    name = os.environ["MODEL"]
    tok, rows, _ = dataset(SimpleNamespace(model=name, data=base / "encoded.json"))
    x, gold = batch_inputs(rows, rank, len(cards))
    queries = [{"prompt_token_ids": p} for p in x.tolist()]
    lora = LoRARequest("airline", 1, str(adapter))
    llm = LLM(
        model=name,
        seed=137,
        dtype="bfloat16",
        enable_lora=True,
        max_lora_rank=8,
        generation_config="vllm",
        max_model_len=1024,
        enable_prefix_caching=True,
        enforce_eager=True,
        gpu_memory_utilization=0.54,
        max_num_seqs=128,
        max_num_batched_tokens=16384,
        disable_log_stats=True,
    )

    def run(batch, rep, limit):
        ids, logps, score = [], [], []
        for i in range(0, limit, batch):
            sampling = [
                SamplingParams(
                    n=K,
                    temperature=1,
                    top_p=1,
                    top_k=-1,
                    max_tokens=R,
                    ignore_eos=True,
                    logprobs=0,
                    detokenize=False,
                    seed=137 + rep * 10000 + (len(x) * rank + i + j) * K,
                )
                for j in range(batch)
            ]
            result = llm.generate(
                queries[i : i + batch], sampling, lora_request=lora, use_tqdm=False
            )
            seqs = [o for request in result for o in request.outputs]
            assert len(seqs) == batch * K
            values = [list(o.token_ids) for o in seqs]
            ids.extend(values)
            logps.extend(
                [[v[t].logprob for t, v in zip(o.token_ids, o.logprobs)] for o in seqs]
            )
            score.extend(rewards(tok, values, gold[i : i + batch]))
        return (
            torch.tensor(ids).view(-1, K, R),
            torch.tensor(logps).view(-1, K, R),
            torch.tensor(score).view(-1, K),
        )

    run(16, 100, 16)
    with (out / f"rank{rank}.jsonl").open("x") as stream:
        for rep in range(3):
            for batch in [16, 96] if rep % 2 == 0 else [96, 16]:
                llm.reset_prefix_cache()
                torch.cuda.synchronize()
                barrier.wait()
                start = time.time_ns() / 1e9
                y, lp, s = run(batch, rep, len(x))
                torch.cuda.synchronize()
                barrier.wait()
                end = time.time_ns() / 1e9
                assert y.shape == (len(x), K, R) and lp.isfinite().all()
                mixed = ((s.sum(1) > 0) & (s.sum(1) < K)).sum().item()
                row = {
                    "rank": rank,
                    "world": len(cards),
                    "gpu": int(cards[rank]),
                    "adapter": digest(adapter / "adapter_model.safetensors"),
                    "model": os.path.basename(name),
                    "prompt_sha": sha(x),
                    "output_sha": sha(y),
                    "logp_sha": sha(lp),
                    "arm": f"vllm-{batch}",
                    "rep": rep,
                    "start": start,
                    "end": end,
                    "peak_mib": None,
                    "tokens": y.numel(),
                    "hits": s.sum().item(),
                    "mixed": mixed,
                    "scores": s.tolist(),
                    "ids": y.tolist(),
                }
                print(json.dumps(row), file=stream, flush=True)
                if rank == 0:
                    print("rollout", batch, rep, round(end - start, 3), flush=True)


if __name__ == "__main__":
    ctx = mp.get_context("spawn")
    cards = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    barrier = ctx.Barrier(len(cards), timeout=240)
    out = Path(os.environ["OFFLINE_OUT"])
    jobs = [
        ctx.Process(target=worker, args=(i, cards, barrier, out))
        for i in range(len(cards))
    ]
    for job in jobs:
        job.start()
    while any(job.is_alive() for job in jobs):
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
