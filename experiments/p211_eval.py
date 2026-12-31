"""Eight fixed shards. Restart each pass and reverse the full adapter order on cold replay."""

import json
import os
import subprocess
import sys

from experiments.p23_plan import sha
from experiments.p27_task import CAP, WIDTH, N, fields, read
from experiments.p211_plan import BASE, DEVICES, EVALS, LOG, ROOT, adapter, schedule


def worker(mode, rank):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    from experiments.p15_shrink import install

    assert mode in EVALS and os.environ["CUDA_VISIBLE_DEVICES"] == str(rank)
    install(False)
    bank = read(BASE)
    if mode.endswith("_stress"):
        for alt in read(LOG / "stress.json"):
            bank[alt["original"]] = alt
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
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        seed=0,
        disable_log_stats=True,
        load_format="safetensors",
    )
    t = llm.get_tokenizer()
    cases = list(range(N, len(bank)))[rank::8]
    target = ROOT / mode / f"{rank}.jsonl"
    todo = schedule(mode)
    done = (
        [tuple(json.loads(line)[:2]) for line in target.read_text().splitlines()]
        if target.exists()
        else []
    )
    assert todo[: len(done)] == done
    with target.open("a") as f:
        for v, (name, k) in enumerate(todo):
            if v < len(done):
                continue
            path = adapter(name, k)
            fp = sha(path / "adapter_model.safetensors")
            assert not llm.llm_engine.has_unfinished_requests()
            llm.request_counter.counter = 0
            req = LoRARequest(str(v + 1), v + 1, str(path.resolve()))
            llm.llm_engine.add_lora(req)
            ids = [{"prompt_token_ids": bank[i]["x"]} for i in cases]
            params = SamplingParams(temperature=0.0, max_tokens=CAP, detokenize=False)
            outs = llm.generate(ids, params, lora_request=req, use_tqdm=False)
            rows = []
            for i, o in zip(cases, outs, strict=True):
                y = list(o.outputs[0].token_ids)
                assert len(y) == CAP or y[-1] in (151643, 151645)
                text = t.decode(y, skip_special_tokens=True)
                rows.append([i, fields(text, bank[i]["gold"], t), y])
            print(
                json.dumps([name, k, fp, rows], separators=(",", ":")),
                file=f,
                flush=True,
            )
            print(
                "EVAL",
                rank,
                name,
                k,
                len(rows),
                sum(q[1]["joint"] for q in rows),
                flush=True,
            )
            llm.llm_engine.remove_lora(v + 1)


def run(mode):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == DEVICES
    path = ROOT / mode
    path.mkdir(exist_ok=True)
    jobs = []
    for rank, gpu in enumerate(DEVICES.split(",")):
        with (path / f"{rank}.log").open("a") as out:
            jobs.append(
                subprocess.Popen(
                    [sys.executable, "-um", "experiments.p211_eval", mode, str(rank)],
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    env=dict(
                        os.environ,
                        CUDA_VISIBLE_DEVICES=gpu,
                        VLLM_PORT=str(35400 + rank * 100),
                    ),
                )
            )
    assert [j.wait() for j in jobs] == [0] * 8


if __name__ == "__main__":
    if len(sys.argv) == 3:
        worker(sys.argv[1], int(sys.argv[2]))
    else:
        run(sys.argv[1])
