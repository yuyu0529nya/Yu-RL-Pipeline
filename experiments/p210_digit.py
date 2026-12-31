"""Post-hoc, frozen policy probe. No updates or changes to the six-card protocol."""

import csv
import json
import math
import os
import sys
import time
from pathlib import Path

from experiments.p23_plan import sha
from experiments.p210_plan import BASE, JOBS, LOG, checkpoint, read, rows

DIR = Path("results/p210_probe")
PREFIX = [5212, 872, 37274, 82, 788]
DIGITS = range(15, 25)


def bank():
    mix = rows("mix")
    used = set()
    cases = []
    for idx, z in enumerate(mix):
        if z["history"] not in used:
            cases.append(("train", idx, z))
            used.add(z["history"])
    assert len(used) == 1262
    for idx, z in enumerate(rows("cases")):
        if z["split"] != "train":
            assert z["history"] not in used
            cases.append(("held", idx, z))
    assert len(cases) == 2032
    return cases


def sources():
    return {"train": read(LOG / "mix.json"), "held": read(BASE)}


def engine():
    from vllm import LLM

    from experiments.p15_shrink import install

    install(False)
    llm = LLM(
        model=os.environ["MODEL"],
        tensor_parallel_size=1,
        dtype="bfloat16",
        gpu_memory_utilization=0.64,
        max_model_len=2816,
        max_num_batched_tokens=8192,
        max_num_seqs=48,
        enable_lora=True,
        max_lora_rank=8,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        seed=0,
        disable_log_stats=True,
        load_format="safetensors",
        max_logprobs=100,
    )
    t = llm.get_tokenizer()
    assert t.encode(' {"user_turns":', add_special_tokens=False) == PREFIX
    assert all(
        t.encode(str(k), add_special_tokens=False) == [i] for k, i in enumerate(DIGITS)
    )
    return llm


def adapter(llm, j, name):
    from vllm.lora.request import LoRARequest

    p = checkpoint(name, 200)
    assert not llm.llm_engine.has_unfinished_requests()
    llm.request_counter.counter = 0
    req = LoRARequest(str(j + 1), j + 1, str(p.resolve()))
    llm.llm_engine.add_lora(req)
    return req, sha(p / "adapter_model.safetensors")


def digit(rank):
    from vllm import SamplingParams

    assert os.environ["CUDA_VISIBLE_DEVICES"] == ("2", "6")[rank]
    start = time.time()
    llm = engine()
    src = sources()
    cases = bank()[rank::2]
    inputs = [{"prompt_token_ids": src[part][i]["x"] + PREFIX} for part, i, _ in cases]
    params = SamplingParams(temperature=0, max_tokens=1, logprobs=100, detokenize=False)
    with (DIR / f"digits_{rank}.csv").open("x") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "arm",
                "seed",
                "adapter",
                "part",
                "idx",
                "actual",
                "top",
                "available",
                "tail",
                *[f"p{k}" for k in range(10)],
            ]
        )
        previous = DIR / "initial" / f"digits_{rank}.csv"
        known = {}
        if previous.is_file():
            with previous.open() as stream:
                for r in csv.DictReader(stream):
                    known[r["arm"], int(r["seed"]), r["part"], int(r["idx"])] = r
        for j, (a, s) in enumerate(JOBS):
            if all((a, s, part, i) in known for part, i, _ in cases):
                fp = sha(checkpoint(f"{a}_{s}", 200) / "adapter_model.safetensors")
                for part, i, z in cases:
                    r = known[a, s, part, i]
                    assert r["adapter"] == fp and r["actual"] == z["turns"]
                    w.writerow(list(r.values()))
                f.flush()
                print("REUSED", rank, a, s, len(cases), flush=True)
                continue
            req, fp = adapter(llm, j, f"{a}_{s}")
            out = llm.generate(inputs, params, lora_request=req, use_tqdm=False)
            for (part, i, z), result in zip(cases, out, strict=True):
                g = result.outputs[0]
                lp = g.logprobs[0]
                probs = [math.exp(lp[k].logprob) if k in lp else 0.0 for k in DIGITS]
                assert 0 < sum(probs) <= 1.00001 and len(lp) >= 100
                top = g.token_ids[0]
                assert (
                    top in lp
                    and lp[top].logprob >= max(v.logprob for v in lp.values()) - 1e-5
                )
                if top not in DIGITS:
                    print(
                        "OTHER_TOKEN",
                        rank,
                        a,
                        s,
                        part,
                        i,
                        top,
                        round(sum(probs), 6),
                        flush=True,
                    )
                w.writerow(
                    [
                        a,
                        s,
                        fp,
                        part,
                        i,
                        z["turns"],
                        top - 15 if top in DIGITS else f"token_{top}",
                        sum(k in lp for k in DIGITS),
                        max(0, 1 - sum(probs)),
                        *probs,
                    ]
                )
            f.flush()
            llm.llm_engine.remove_lora(j + 1)
            print(
                "DIGITS",
                rank,
                a,
                s,
                len(out),
                round(time.time() - start, 3),
                flush=True,
            )
    print(json.dumps({"seconds": time.time() - start}), flush=True)


if __name__ == "__main__":
    digit(int(sys.argv[1]))
