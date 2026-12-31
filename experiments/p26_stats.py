"""Pure-Python P2-6 statistics shared by the export, offline audit and figures."""

import csv
import math
import random
import statistics as st
from collections import defaultdict

from experiments.p26_task import CHECKS, OUT, SEEDS


def read_csv(key):
    with (OUT / f"{key}.csv").open() as f:
        return list(csv.DictReader(f))


def group(rows, *fields):
    result = defaultdict(list)
    for r in rows:
        result[tuple(r[k] for k in fields)].append(r)
    return result


def p95(values):
    return sorted(values)[math.ceil(len(values) * 0.95) - 1]


def totals(rows):
    count = len(rows)
    wall = [float(t["seconds"]) for t in rows]
    sec = sum(wall)
    n = count * 96
    gen = sum(float(r["gen"]) for r in rows)

    def total(k):
        return sum(int(r[k]) for r in rows)

    tokens = total("tokens")
    sizes = [int(n) for r in rows for n in r["text_sizes"].split()]
    assert len(sizes) == n
    return {
        "steps": count,
        "answers": n,
        "seconds": sec,
        "gpu_h": sec / 600,
        "tokens": tokens,
        "tokens_s": tokens / sec,
        "answers_s": n / sec,
        "avg_len": tokens / n,
        "text_median": st.median(sizes),
        "text_p95": p95(sizes),
        "text512": sum(t >= 512 for t in sizes) / n,
        "text1024": sum(t >= 1024 for t in sizes) / n,
        "name_rate": total("tool") / n,
        "capped": total("capped"),
        "mean_s": sec / count,
        "median": st.median(wall),
        "p95": p95(wall),
        "worst": max(wall),
        "gen_s": gen / count,
        "post_s": (sec - gen) / count,
        "gen_tokens_s": tokens / gen,
        "hits": total("hits"),
        "reward": total("hits") / n,
        "parse_rate": total("parsed") / n,
        "mixed": total("mixed"),
        "mixed_rate": total("mixed") / (24 * count),
        "mixed_s": total("mixed") / sec,
        "splits": total("splits"),
        "nonzero_grad": sum(float(r["grad"]) > 0 for r in rows),
    }


def eval_totals(rows):
    lens = [int(r["tokens"]) for r in rows]

    def total(k):
        return sum(int(r[k]) for r in rows)

    n = len(lens)
    return {
        "n": n,
        "hits": total("hit"),
        "exact": total("hit") / n,
        "tool": total("tool") / n,
        "parse_rate": total("parsed") / n,
        "mean_len": st.mean(lens),
        "median_len": st.median(lens),
        "p95_len": p95(lens),
        "min512": sum(t >= 512 for t in lens) / n,
        "min1024": sum(t >= 1024 for t in lens) / n,
        "cap": lens.count(2048) / n,
        "long_exact": sum(int(t["hit"]) and int(t["tokens"]) >= 512 for t in rows) / n,
    }


def compare(rows, eval_rows):
    output = []
    for seed in [*map(str, SEEDS), "all"]:

        def get(arm, data, seed=seed):
            return [
                r
                for r in data
                if r["arm"] == arm and (seed == "all" or str(r["seed"]) == seed)
            ]

        a, b = [totals(get(arm, rows)) for arm in ["verl", "yu"]]
        d = {"seed": seed}
        for k in (
            "tokens_s",
            "p95",
            "answers_s",
            "seconds",
            "gpu_h",
            "avg_len",
            "mean_s",
            "gen_s",
            "post_s",
            "mixed_s",
            "reward",
        ):
            d["verl_" + k] = a[k]
            d["yu_" + k] = b[k]
        d.update(
            token_ratio=b["tokens_s"] / a["tokens_s"],
            answer_ratio=b["answers_s"] / a["answers_s"],
            p95_drop=1 - b["p95"] / a["p95"],
        )
        for arm in ["verl", "yu"]:
            part = get(arm, eval_rows)
            for k in CHECKS:
                d[arm + "_exact_" + str(k)] = eval_totals(
                    [r for r in part if int(r["step"]) == k]
                )["exact"]
        d["final_pp"] = 100 * (d["yu_exact_200"] - d["verl_exact_200"])
        output.append(d)
    return output


def coverage(rows, order):
    """Count which of the 192 prompts ever yield a within-group contrast."""
    output = []
    for (arm, seed), block in group(rows, "arm", "seed").items():
        indices = order[str(seed)]
        counts = [[0, 0, 0] for _ in range(192)]
        for step in block:
            j = (int(step["step"]) - 1) * 24
            for i, case in enumerate(indices[j : j + 24]):
                hits = step["outcomes"][4 * i : 4 * i + 4].count("1")
                counts[case][0] += 1
                counts[case][1] += hits
                counts[case][2] += int(0 < hits < 4)
        for i, (visits, hits, mixed) in enumerate(counts):
            output.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "case": i,
                    "visits": visits,
                    "hits": hits,
                    "mixed": mixed,
                }
            )
    return output


def paired_eval(data, draws=20000, initial_vs=None):
    """Crossed resampling of shared task IDs and paired training seeds."""
    end = {
        (r["arm"], int(r["seed"]), int(r["case"])): r
        for r in data
        if int(r["step"]) == 200
    }
    cases = sorted({i for _, _, i in end})
    if initial_vs is not None:
        assert initial_vs in ("yu", "verl")
        base = {int(r["case"]): r for r in data if r["arm"] == "initial"}
        assert sorted(base) == cases
    tasks = defaultdict(list)
    for i in cases:
        tasks[str(end["verl", SEEDS[0], i]["task"])].append(i)
    blocks = [tasks[k] for k in sorted(tasks)]
    gain = loss = shared = miss = 0
    delta = []
    task_rows = []
    for seed in SEEDS:
        diffs = []
        for block in blocks:
            pairs = []
            for i in block:
                ref = base[i] if initial_vs else end["verl", seed, i]
                candidate = end[initial_vs or "yu", seed, i]
                assert str(ref["task"]) == str(candidate["task"])
                pairs.append((int(ref["hit"]), int(candidate["hit"])))
            delta_hits = sum(y - x for x, y in pairs)
            diffs.append(delta_hits)
            task_rows.append(
                {
                    "seed": seed,
                    "task": end["verl", seed, block[0]]["task"],
                    "n": len(block),
                    "initial" if initial_vs else "verl": sum(x for x, y in pairs),
                    initial_vs or "yu": sum(y for x, y in pairs),
                    "gain": pairs.count((0, 1)),
                    "loss": pairs.count((1, 0)),
                }
            )
            gain += pairs.count((0, 1))
            loss += pairs.count((1, 0))
            shared += pairs.count((1, 1))
            miss += pairs.count((0, 0))
        delta.append(diffs)
    rng = random.Random(271000)
    samples = []
    for _ in range(draws):
        chosen = rng.choices(delta, k=len(SEEDS))
        ids = rng.choices(range(len(blocks)), k=len(blocks))
        samples.append(
            100
            * sum(row[i] for row in chosen for i in ids)
            / (len(SEEDS) * sum(len(blocks[i]) for i in ids))
        )
    samples.sort()
    return {
        "gain": gain,
        "loss": loss,
        "both": shared,
        "neither": miss,
        "n": len(end) // 2,
        "pp": 100 * (gain - loss) / (len(end) // 2),
        "lo": samples[math.ceil(draws * 0.025) - 1],
        "hi": samples[math.ceil(draws * 0.975) - 1],
        "draws": draws,
    }, task_rows
