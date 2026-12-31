"""One common eval engine per GPU. One adapter at a time, fixed case shards."""

import json
import os
import subprocess
import sys
from pathlib import Path

from experiments.p23_plan import sha
from experiments.p26_task import prompt
from experiments.p27_task import (
    CAP,
    CHECKS,
    GPUS,
    LOG,
    ROOT,
    SEEDS,
    WIDTH,
    N,
    fields,
    read,
)


def checkpoint(name, k):
    if not k:
        return Path("long/adapter")
    return (
        ROOT
        / name
        / (
            f"global_step_{k}/actor/lora_adapter"
            if name.startswith("verl")
            else f"v{k}"
        )
    )


def policies():
    yield "initial", 0
    for k in CHECKS:
        for seed in SEEDS:
            for arm in ["verl", "yu"]:
                yield f"{arm}_{seed}", k


def worker(rank, mode):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    bank = read(LOG / "bank.json")
    llm = LLM(
        model=os.environ["MODEL"],
        tensor_parallel_size=1,
        dtype="bfloat16",
        gpu_memory_utilization=0.64,
        max_model_len=WIDTH + CAP,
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
    t = llm.get_tokenizer()
    pilot = mode == "pilot"
    cases = list(range(96) if pilot else range(N, len(bank)))[rank::6]
    target = ROOT / mode / f"{rank}.jsonl"
    completed = (
        [json.loads(l)[:2] for l in target.read_text().splitlines()]
        if target.exists()
        else []
    )
    schedule = [("legacy", 0), ("full", 0)] if pilot else list(policies())
    assert list(map(tuple, completed)) == schedule[: len(completed)]
    with target.open("a") as f:
        prev = None
        for v, (name, k) in enumerate(schedule, 1):
            if v <= len(completed):
                continue
            path = checkpoint(name, k)
            fingerprint = sha(path / "adapter_model.safetensors")
            llm.reset_prefix_cache()
            if prev:
                llm.llm_engine.remove_lora(prev)
            req = LoRARequest(str(v), v, str(path.resolve()))
            llm.llm_engine.add_lora(req)
            prev = v
            ids = []
            params = []
            indexes = []
            for i in cases:
                x = bank[i]["x"]
                if name == "legacy":
                    from experiments.p27_task import HEAD, TAIL
                    from experiments.tool_calls import START

                    history = (
                        t.decode(x, skip_special_tokens=False)
                        .split(HEAD)[-1]
                        .split(TAIL)[0]
                    )
                    raw = t.encode(history, add_special_tokens=False) + t.encode(
                        START, add_special_tokens=False
                    )
                    if len(raw) < 768:
                        # Use the entire available case when the record is short.
                        base = prompt(t, [151643] * 768 + raw, "full")
                        x = [a for a in base if a != 151643]
                    else:
                        x = prompt(t, raw[-768:], "full")
                for j in range(4 if pilot else 1):
                    ids.append({"prompt_token_ids": x})
                    indexes.append(i)
                    params.append(
                        SamplingParams(
                            temperature=1.0 if pilot else 0.0,
                            max_tokens=CAP,
                            seed=(870000 + 4 * i + j if pilot else None),
                            detokenize=False,
                        )
                    )
            outs = llm.generate(ids, params, lora_request=req, use_tqdm=False)
            rows = []
            for i, o in zip(indexes, outs, strict=True):
                y = list(o.outputs[0].token_ids)
                assert len(y) == CAP or y[-1] in (151643, 151645)
                text = t.decode(y, skip_special_tokens=True)
                rows.append([i, fields(text, bank[i]["gold"], t), y])
            print(
                json.dumps([name, k, fingerprint, rows], separators=(",", ":")),
                file=f,
                flush=True,
            )
            print(
                "EVAL",
                rank,
                name,
                k,
                len(rows),
                sum(row[1]["joint"] for row in rows),
                flush=True,
            )


def run(mode):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == GPUS
    path = ROOT / mode
    path.mkdir(exist_ok=True)
    jobs = []
    for rank, gpu in enumerate(GPUS.split(",")):
        with (path / f"{rank}.log").open("a") as out:
            jobs.append(
                subprocess.Popen(
                    [sys.executable, "-um", "experiments.p27_eval", mode, str(rank)],
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                )
            )
    rc = [j.wait() for j in jobs]
    assert rc == [0] * 6, rc


if __name__ == "__main__":
    if len(sys.argv) > 2:
        worker(int(sys.argv[2]), sys.argv[1])
    else:
        run(sys.argv[1])
