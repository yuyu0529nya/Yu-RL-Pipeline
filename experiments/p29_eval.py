"""Fixed GPU shards, request IDs, decoding configuration and non-atomic LoRA-A."""

import json
import os
import subprocess
import sys
from pathlib import Path

from experiments.p23_plan import sha
from experiments.p27_task import CAP, GPUS, WIDTH, N, fields, read
from experiments.p28_plan import checkpoint as previous

ROOT = Path("results/p29")
LOG = Path("long/p29")
OUT = ROOT / "report"


def schedule(mode):
    if mode.startswith("probe"):
        return [("yu_271000", 200)] * 2
    from experiments.p29_plan import evaluations

    return list(evaluations(mode))


def worker(mode, rank):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    if mode != "probe_stock":
        from experiments.p15_shrink import install

        install(False)
    bank = read(Path("long/p28/bank.json"))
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
    cases = list(range(N, len(bank)))[rank::6]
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
            if mode.startswith("probe") or name.startswith("prior_"):
                path = previous(name.removeprefix("prior_"), k)
            else:
                from experiments.p29_plan import checkpoint

                path = checkpoint(name, k)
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
    assert os.environ["CUDA_VISIBLE_DEVICES"] == GPUS
    path = ROOT / mode
    path.mkdir(exist_ok=True)
    jobs = []
    for rank, gpu in enumerate(GPUS.split(",")):
        with (path / f"{rank}.log").open("a") as out:
            jobs.append(
                subprocess.Popen(
                    [sys.executable, "-um", "experiments.p29_eval", mode, str(rank)],
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                )
            )
    assert [j.wait() for j in jobs] == [0] * 6
    if mode.startswith("probe"):
        pairs = []
        for rank in range(6):
            a, b = [
                json.loads(line)
                for line in (path / f"{rank}.jsonl").read_text().splitlines()
            ]
            assert a[:3] == b[:3]
            pairs.extend(zip(a[3], b[3], strict=True))
        print(
            mode,
            len(pairs),
            sum(x[2] == y[2] for x, y in pairs),
            sum(x[1]["joint"] == y[1]["joint"] for x, y in pairs),
            flush=True,
        )


if __name__ == "__main__":
    if len(sys.argv) == 3:
        worker(sys.argv[1], int(sys.argv[2]))
    else:
        run(sys.argv[1])
