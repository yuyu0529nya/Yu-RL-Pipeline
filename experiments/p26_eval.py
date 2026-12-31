"""Common greedy inference on 424 task-disjoint cases. Each rank sees the same shard for every policy."""

import json
import os
import subprocess
import sys
from pathlib import Path

from experiments.p23_plan import sha
from experiments.p26_plan import JOBS
from experiments.p26_task import CAP, CHECKS, GPUS, LOG, ROOT, read, score


def checkpoint(name, step):
    if name == "initial":
        assert step == 0
        return Path("long/adapter")
    if name.startswith("verl_"):
        return ROOT / name / f"global_step_{step}/actor/lora_adapter"
    return ROOT / name / f"v{step}"


def policies():
    yield "initial", 0
    for step in CHECKS:
        for arm, seed in JOBS:
            yield f"{arm}_{seed}", step


def worker(rank, folder, limit):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    bank = read(LOG / "bank.json")
    cases = list(range(192, len(bank)))[rank::6]
    inputs = [{"prompt_token_ids": bank[i]["x"]} for i in cases]
    model = LLM(
        model=os.environ["MODEL"],
        tensor_parallel_size=1,
        dtype="bfloat16",
        gpu_memory_utilization=0.64,
        max_model_len=768 + CAP,
        max_num_batched_tokens=8192,
        max_num_seqs=48,
        enable_lora=True,
        max_lora_rank=8,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        seed=0,
        disable_log_stats=True,
        load_format="safetensors",
    )
    tok = model.get_tokenizer()
    with (folder / f"{rank}.jsonl").open("x") as f:
        for v, (name, k) in enumerate(list(policies())[:limit], 1):
            path = checkpoint(name, k)
            digest = sha(path / "adapter_model.safetensors")
            model.reset_prefix_cache()
            if v > 1:
                model.llm_engine.remove_lora(v - 1)
            req = LoRARequest(str(v), v, str(path.resolve()))
            model.llm_engine.add_lora(req)
            answers = model.generate(
                inputs,
                SamplingParams(temperature=0.0, max_tokens=CAP, detokenize=False),
                lora_request=req,
                use_tqdm=False,
            )
            hits = 0
            data = []
            for i, a in zip(cases, answers, strict=True):
                ids = list(a.outputs[0].token_ids)
                assert 0 < len(ids) <= CAP and (
                    len(ids) == CAP or ids[-1] in (151645, 151643)
                )
                text = tok.decode(ids, skip_special_tokens=True)
                h = score(text, bank[i]["gold"])
                hits += h
                data.append([i, h, ids])
            print(
                json.dumps([name, k, digest, data], separators=(",", ":")),
                file=f,
                flush=True,
            )
            print("EVAL", rank, name, k, hits, len(cases), flush=True)


def launch(key, limit):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == GPUS
    folder = ROOT / key
    folder.mkdir()
    jobs = []
    for rank, gpu in enumerate(GPUS.split(",")):
        with (folder / f"{rank}.log").open("x") as out:
            jobs.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-um",
                        "experiments.p26_eval",
                        "worker",
                        str(rank),
                        str(folder),
                        str(limit),
                    ],
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                    stdout=out,
                    stderr=subprocess.STDOUT,
                )
            )
    statuses = [j.wait() for j in jobs]
    print(statuses, flush=True)
    assert statuses == [0] * 6


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(int(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]))
    else:
        launch(sys.argv[1], int(sys.argv[2]))
