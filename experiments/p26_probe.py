"""Run both handover prompts on identical training cases with natural EOS."""

import json
import os
import subprocess
import sys
from pathlib import Path

from experiments.p26_task import (
    CAP,
    LOG,
    SOURCE,
    parsed,
    prompt,
    read,
    score,
    tokenizer,
)


def worker(rank):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    tok = tokenizer()
    bank = read(SOURCE)[:192]
    cases = list(range(0, 192, 4))[rank::6]
    requests = [(i, v) for i in cases for v in ("brief", "full")]
    batch = [{"prompt_token_ids": prompt(tok, bank[i]["x"], v)} for i, v in requests]
    engine = LLM(
        model=os.environ["MODEL"],
        tensor_parallel_size=1,
        dtype="bfloat16",
        max_model_len=768 + CAP,
        max_num_seqs=32,
        gpu_memory_utilization=0.42,
        enable_lora=True,
        max_lora_rank=8,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        max_num_batched_tokens=8192,
        load_format="safetensors",
        seed=0,
        disable_log_stats=True,
    )
    samples = [
        SamplingParams(
            seed=990000 + i, temperature=1.0, max_tokens=CAP, detokenize=False
        )
        for i, v in requests
    ]
    reply = engine.generate(
        batch,
        samples,
        lora_request=LoRARequest("probe", 1, str(Path("long/adapter").resolve())),
        use_tqdm=False,
    )
    data = []
    for (i, v), ans in zip(requests, reply, strict=True):
        ids = ans.outputs[0].token_ids
        t = tok.decode(ids, skip_special_tokens=True)
        data.append(
            {
                "case": i,
                "prompt": v,
                "n": len(ids),
                "parsed": int(parsed(t) != None),
                "hit": score(t, bank[i]["gold"]),
                "text": t,
            }
        )
    (LOG / f"probe/{rank}.json").write_text(json.dumps(data))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        worker(int(sys.argv[1]))
    else:
        p = LOG / "probe"
        p.mkdir(parents=True)
        jobs = []
        for r, gpu in enumerate(os.environ["CUDA_VISIBLE_DEVICES"].split(",")):
            with (p / f"{r}.log").open("x") as f:
                jobs.append(
                    subprocess.Popen(
                        [sys.executable, "-um", "experiments.p26_probe", str(r)],
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                    )
                )
        assert [j.wait() for j in jobs] == [0] * 6
