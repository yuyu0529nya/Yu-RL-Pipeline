"""Equal-budget frozen policy replay, independent vs stratified count draws.

Both conditions use the exact same digit distribution, five-token JSON prefix,
prompt set, adapter and matched continuation seed. The output is scored only
after a full stochastic continuation. No ground truth enters the sampling rule.
"""

import csv
import math
import os
import random
import sys
import time
from bisect import bisect_right
from itertools import accumulate

from experiments.p27_task import CAP, digest, fields, reward
from experiments.p28_counts import predicted
from experiments.p29_train_signal import band
from experiments.p210_digit import DIR, JOBS, PREFIX, adapter, bank, engine, sources

MODES = ("iid", "strata")
REPEATS = 4
SHARDS = 8


def selection():
    train = [(i, z) for part, i, z in bank() if part == "train"]
    chosen = []
    for b, n in (("1", 21), ("2", 63), ("3", 63), ("4+", 63)):
        part = sorted(
            (digest("p210-count-v1/" + z["history"]), i)
            for i, z in train
            if band(z["turns"]) == b
        )
        assert len(part) >= n
        chosen.extend(i for _, i in part[:n])
    assert len(set(chosen)) == len(chosen) == 210
    return sorted(chosen, key=lambda i: digest(f"shard-v1/{i}"))


def digits():
    data = {}
    for rank in range(2):
        with (DIR / f"digits_{rank}.csv").open() as f:
            for r in csv.DictReader(f):
                key = r["arm"], int(r["seed"]), r["part"], int(r["idx"])
                assert key not in data
                data[key] = r
    assert len(data) == 2032 * len(JOBS)
    return data


def probabilities(row):
    p = [float(row[f"p{k}"]) for k in range(10)]
    assert all(0 <= q <= 1.00001 for q in p) and 0 < sum(p) <= 1.00001
    return [q / sum(p) for q in p]


def design(probs, seed, i):
    # Use a random circular offset, so each labelled answer has the same marginal.
    # Couple the first draw to reduce noise between methods. Coupling is also
    # shared between frameworks using the same training seed and question.
    rng = random.Random(f"p210-count-v1/{seed}/{i}")
    iid = [rng.random() for _ in range(REPEATS)]
    strata = [(iid[0] + j / REPEATS) % 1 for j in range(REPEATS)]
    cdf = list(accumulate(probs))
    assert math.isclose(cdf[-1], 1.0)
    cdf[-1] = 1.0
    draws = [[bisect_right(cdf, u) for u in seq] for seq in [iid, strata]]
    return draws, [rng.randrange(1, 2**31) for _ in range(REPEATS)]


def replay(rank):
    from vllm import SamplingParams

    assert 0 <= rank < SHARDS and os.environ["CUDA_VISIBLE_DEVICES"] == str(rank)
    start = time.time()
    subset = selection()[rank::SHARDS]
    data = digits()
    src = sources()["train"]
    llm = engine()
    t = llm.get_tokenizer()
    with (DIR / f"replay_{rank}.csv").open("x") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "arm",
                "seed",
                "adapter",
                "idx",
                "mode",
                "slot",
                "digit",
                "rng",
                "tokens",
                "prediction",
                "call",
                "facts",
                "format",
                "joint",
                "score",
                "sha",
            ]
        )
        for j, (arm, seed) in enumerate(JOBS):
            req, fp = adapter(llm, j, f"{arm}_{seed}")
            order = (0, 1) if (rank + j) % 2 == 0 else (1, 0)
            for mode in order:
                prompts, params, keys = [], [], []
                for i in subset:
                    r = data[arm, seed, "train", i]
                    assert r["adapter"] == fp
                    draws, seeds = design(probabilities(r), seed, i)
                    for slot, (k, rng) in enumerate(
                        zip(draws[mode], seeds, strict=True)
                    ):
                        pre = PREFIX + [15 + k]
                        prompts.append({"prompt_token_ids": src[i]["x"] + pre})
                        params.append(
                            SamplingParams(
                                temperature=1.0,
                                seed=rng,
                                max_tokens=CAP - len(pre),
                                detokenize=False,
                            )
                        )
                        keys.append((i, slot, k, rng))
                llm.request_counter.counter = 0
                outs = llm.generate(prompts, params, lora_request=req, use_tqdm=False)
                for (i, slot, k, rng), o in zip(keys, outs, strict=True):
                    y = PREFIX + [15 + k] + list(o.outputs[0].token_ids)
                    assert len(y) <= CAP and (
                        len(y) == CAP or y[-1] in (151643, 151645)
                    )
                    text = t.decode(y, skip_special_tokens=True)
                    gold = src[i]["gold"]
                    stats = fields(text, gold, t)
                    pred = predicted(text, gold["evidence"])
                    w.writerow(
                        [
                            arm,
                            seed,
                            fp,
                            i,
                            MODES[mode],
                            slot,
                            k,
                            rng,
                            len(y),
                            pred,
                            *[stats[u] for u in ("call", "facts", "format", "joint")],
                            int(8 * reward(stats)),
                            digest(text),
                        ]
                    )
                f.flush()
                print(
                    "REPLAY",
                    rank,
                    arm,
                    seed,
                    MODES[mode],
                    len(outs),
                    round(time.time() - start, 2),
                    flush=True,
                )
            llm.llm_engine.remove_lora(j + 1)


if __name__ == "__main__":
    replay(int(sys.argv[1]))
