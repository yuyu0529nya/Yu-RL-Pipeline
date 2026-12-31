"""Freeze public airline decision points and sample ragged calls on 6 vLLM engines."""

import json
import multiprocessing as mp
import os
import random
import tempfile
import time
from pathlib import Path

START = '<tool_call>\n{"name": "'
END = "</tool_call>"
HELD = {"3", "9", "18", "27", "38", "48"}


def make_rows():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.environ["MODEL"])
    data = json.loads((Path(os.environ["BASE"]) / "encoded.json").read_text())
    assert (
        data["data_sha"]
        == "47ac93ec21f326e5d0124e9496ea15a7d5816c0157e76618bd5f742cb8e992d0"
    )
    (mark,) = tok.encode("<tool_call>", add_special_tokens=False)
    (stop,) = tok.encode(END, add_special_tokens=False)
    head = tok.encode(START, add_special_tokens=False)
    seen = set()
    train, valid = [], []
    rng = random.Random(271)
    for i, row in enumerate(data["rows"]):
        ids = row["ids"]
        for j, z in enumerate(ids):
            if z != mark or j < 504 or stop not in ids[j:]:
                continue
            text = tok.decode(ids[j : ids.index(stop, j)])
            if not text.startswith(START):
                continue
            target = json.loads(text[len("<tool_call>") :])
            prefix = (ids[:j] + head)[-rng.choice([512, 1024, 1536]) :]
            if len(prefix) < 512 or tuple(prefix) in seen:
                continue
            seen.add(tuple(prefix))
            (valid if row["task"] in HELD else train).append(
                {"row": i, "pos": j, "task": row["task"], "x": prefix, "gold": target}
            )
    for group in (train, valid):
        rng.shuffle(group)
    assert len(train) >= 576 and len(valid) >= 96, (len(train), len(valid))
    return train[:576], valid[:96]


def score(text, target):
    complete = text.endswith(END)
    name = int('"' in text and text.split('"')[0] == target["name"])
    try:
        obj = json.loads('{"name": "' + text.removesuffix(END))
    except (ValueError, TypeError):
        return [name, 0, 0]
    return [name, int(complete), int(complete and obj == target)]


def generate(rank, devices, barrier, out):
    os.environ.update(
        CUDA_VISIBLE_DEVICES=devices[rank],
        VLLM_USE_V1="1",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_NO_USAGE_STATS="1",
        DO_NOT_TRACK="1",
        VLLM_HOST_IP="127.0.0.1",
        VLLM_PORT=str(21700 + rank * 38),
    )
    with tempfile.TemporaryDirectory(prefix="gr-") as rpc:
        os.environ["VLLM_RPC_BASE_PATH"] = rpc
        import torch
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        model = os.environ["MODEL"]
        tok = AutoTokenizer.from_pretrained(model)
        (stop,) = tok.encode(END, add_special_tokens=False)
        rows = json.loads((out / "requests.json").read_text())["train"][
            rank :: len(devices)
        ]
        try:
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
            params = [
                SamplingParams(
                    n=4,
                    temperature=1.0,
                    top_p=1.0,
                    top_k=-1,
                    max_tokens=128,
                    stop_token_ids=[stop],
                    seed=17000 + 4 * (rank + i * len(devices)),
                    detokenize=False,
                    logprobs=0,
                )
                for i in range(len(rows))
            ]
            prompts = [{"prompt_token_ids": r["x"]} for r in rows]
            llm.generate(prompts[:2], params[:2], use_tqdm=False)
            llm.reset_prefix_cache()
            barrier.wait()
            t = time.time()
            res = llm.generate(prompts, params, use_tqdm=False)
            samples = []
            for i, (req, r) in enumerate(zip(res, rows)):
                assert len(req.outputs) == 4
                ids = [list(o.token_ids) for o in req.outputs]
                lp = [
                    [v[k].logprob for v, k in zip(o.logprobs, o.token_ids)]
                    for o in req.outputs
                ]
                scores = [
                    score(tok.decode(y, clean_up_tokenization_spaces=False), r["gold"])
                    for y in ids
                ]
                samples.append(
                    {
                        "idx": rank + i * len(devices),
                        "y": ids,
                        "old": lp,
                        "scores": scores,
                    }
                )
            torch.cuda.synchronize()
            barrier.wait()
            end = time.time()
            print("GPU", devices[rank], len(samples), round(end - t, 2), flush=True)
            (out / f"rank{rank}.json").write_text(
                json.dumps(
                    {
                        "rank": rank,
                        "gpu": devices[rank],
                        "start": t,
                        "end": end,
                        "samples": samples,
                    }
                )
            )
        finally:
            if torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()


if __name__ == "__main__":
    out = Path(os.environ["OFFLINE_OUT"])
    train, valid = make_rows()
    (out / "requests.json").write_text(json.dumps({"train": train, "valid": valid}))
    ctx = mp.get_context("spawn")
    cards = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    barrier = ctx.Barrier(len(cards), timeout=300)
    jobs = [
        ctx.Process(target=generate, args=(i, cards, barrier, out))
        for i in range(len(cards))
    ]
    for job in jobs:
        job.start()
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
