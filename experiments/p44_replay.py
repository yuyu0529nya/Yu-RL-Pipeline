"""Verify the GSM8K comparison offline from anonymous counters and output digests."""

import argparse
import json
import math
import random
import re

from experiments.p27_task import compact, digest
from experiments.p42_replay import check_csv
from experiments.p44_diagnostics import baseline_changes, group_stats
from experiments.p44_eval import summarize
from experiments.p44_task import FILES, REPORT, SYSTEM
from experiments.p44_train import PLUGIN, args_for, stats
from experiments.p421_plan import FORMAL, SEEDS, Config, read, sha
from experiments.p421_plan import REPORT as TUNING
from experiments.p421_replay import load_csv, verify_totals
from experiments.p421_stats import compare


def inputs():
    info = read(REPORT / "inputs.json")
    assert info["raw"] == {
        k: dict(rows=count, sha256=h) for k, (count, h) in FILES.items()
    }
    assert info["system"] == SYSTEM and info["split_overlap"] == 0
    assert info["steps"] == info["groups"] == 24 and info["samples"] == 4
    hashes = info["inputs"]
    assert len(hashes) == 7 and "test" in hashes
    assert all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes.values())
    for seed in SEEDS:
        order = random.Random(seed).sample(range(FILES["train"][0]), 576)
        assert len(set(order)) == 576 and str(seed) in hashes
        assert hashes[f"{seed}.order"] == digest(compact(order))
    return Config(**read(TUNING / "winner.json")["config"])


def normalized(argv):
    """The absolute server prefix is machine-specific. Check both plugin paths."""
    if argv[1] != "experiments/p421_verl.sh":
        return argv
    custom, reward = (s.split("=", 1) for s in argv[-2:])
    assert custom[0] == "data.custom_cls.path"
    assert reward[0] == "custom_reward_function.path"
    assert custom[1] == reward[1] and custom[1].endswith("/" + PLUGIN)
    return argv[:-2] + [PLUGIN]


def audit(name, cfg):
    n = 24 if name in FORMAL else 2
    seed = SEEDS["abc".index(name[-1])] if n == 24 else SEEDS[0]
    plan = read(REPORT / f"{name}_plan.json")
    assert plan["seed"] == seed and plan["steps"] == n
    assert plan["inputs"] == sha(REPORT / "inputs.json")
    assert normalized(plan["argv"]) == normalized(args_for(name, seed, n, cfg))
    data = read(REPORT / f"{name}_audit.json")
    assert data["seed"] == seed and data["name"] == name and len(data["steps"]) == n
    assert re.fullmatch("[0-9a-f]{64}", data["checkpoint"])
    assert -1.2 < data["outer"] - data["wall"] < 30
    assert 0 <= data["job_busy"] <= 100 and data["peak_gib"] > 0
    for i, row in enumerate(data["steps"], 1):
        assert row["step"] == i and 96 <= row["tokens"] <= 96 * 1280
        assert math.isfinite(row["seconds"]) and 0 < row["gen"] <= row["seconds"]
        assert 0 <= row["correct"] <= row["parsed"] <= 96
        assert 0 <= row["mixed"] <= min(24, row["correct"], 96 - row["correct"])
    stats([data])
    return data


def quality(rows):
    valid = {"initial", *FORMAL}
    known = {}
    for row in rows:
        assert row["mode"] in ("primary", "reverse") and row["job"] in valid
        assert 0 <= int(row["case"]) < 1319 and 0 < int(row["tokens"]) <= 1280
        assert 0 <= int(row["correct"]) <= int(row["parsed"]) <= 1
        assert re.fullmatch("[0-9a-f]{64}", row["sha"])
        key = (row["case"], row["sha"])
        values = (row["tokens"], row["correct"], row["parsed"])
        assert known.setdefault(key, values) == values
    # summarize also checks 14 complete passes, unique question IDs and pairing.
    return summarize(rows)


def paired_interval(rows, draws=20000):
    """Exploratory crossed bootstrap over paired seeds and test questions."""
    scores = {
        (r["job"], int(r["case"])): int(r["correct"])
        for r in rows
        if r["mode"] == "primary"
    }
    count = FILES["test"][0]
    diffs = [
        [scores["fast_" + seed, i] - scores["verl_" + seed, i] for i in range(count)]
        for seed in "abc"
    ]
    rng = random.Random(271000)
    values = []
    # Draw a common set of questions for all three seeds. Reuse the ten
    # possible multisets of three paired seeds, without resampling the reverse pass.
    cache = {}
    for _ in range(draws):
        seeds = tuple(sorted(rng.choices(range(3), k=3)))
        if seeds not in cache:
            cache[seeds] = [sum(diffs[s][i] for s in seeds) for i in range(count)]
        values.append(sum(rng.choices(cache[seeds], k=count)))
    values.sort()
    return dict(
        draws=draws,
        delta_pp=100 * sum(map(sum, diffs)) / (count * 3),
        lo95=100 * values[math.ceil(draws * 0.025) - 1] / (count * 3),
        hi95=100 * values[math.ceil(draws * 0.975) - 1] / (count * 3),
    )


def verify(partial=False):
    cfg = inputs()
    trials = sorted(
        p.name.removesuffix("_audit.json") for p in REPORT.glob("*_smoke*_audit.json")
    )
    for trial in trials:
        audit(trial, cfg)
    jobs = {}
    for name in FORMAL:
        if partial and not (REPORT / f"{name}_audit.json").exists():
            break
        jobs[name] = audit(name, cfg)
    result = dict(smoke=trials, verified_jobs=list(jobs), steps=len(jobs) * 24)
    if partial and len(jobs) < len(FORMAL):
        return result
    assert any(
        name.startswith("verl_") and "fast_" + name[5:] in trials for name in trials
    )
    perf, ratios = [], []
    for label in ("a", "b", "c", "all"):
        for arm in ("verl", "fast"):
            keys = "abc" if label == "all" else label
            blocks = [jobs[f"{arm}_{i}"] for i in keys]
            perf.append(dict(job=f"{arm}_{label}", **stats(blocks)))
        ratios.append(dict(pair=label, **compare(*perf[-2:])))
    check_csv(load_csv(REPORT, "performance"), perf)
    check_csv(load_csv(REPORT, "pairs"), ratios)
    verify_totals(ratios[-1], read(REPORT / "trained.json"))
    if partial:
        return dict(**result, comparison=ratios[-1])
    rows = load_csv(REPORT, "eval")
    summary, pairs, same = quality(rows)
    check_csv(load_csv(REPORT, "quality"), summary)
    check_csv(load_csv(REPORT, "differences"), pairs)
    value = read(REPORT / "complete.json")
    verify_totals(ratios[-1], value.pop("performance"))
    totals = dict(
        repeat_identical=same,
        repeat_count=7 * 1319,
        paired_delta_pp=sum(p["delta_pp"] for p in pairs) / 3,
    )
    verify_totals(totals, value)
    interval = paired_interval(rows)
    assert math.isclose(interval["delta_pp"], totals["paired_delta_pp"], abs_tol=1e-12)
    return dict(
        **result,
        comparison=ratios[-1],
        **totals,
        exploratory=interval,
        **group_stats(jobs),
        initial_transitions=baseline_changes(rows),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify", action="store_true")
    group.add_argument("--partial", action="store_true")
    print(json.dumps(verify(parser.parse_args().partial)))
