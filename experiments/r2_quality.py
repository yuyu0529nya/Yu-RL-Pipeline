"""Aggregate the locked matrix without choosing a checkpoint by maximum score."""

import csv
import gzip
import json
import math
import random
import statistics as st
from pathlib import Path

from experiments.r2_long import P4, SEEDS, STEPS, eval_policies, matrix
from experiments.r2_stats import records, save


def read_scores(mode, size, policies=eval_policies, output=P4):
    compact = output / (mode + ".json.gz")
    if not (output / mode).is_dir() and compact.exists():
        with gzip.open(compact, "rt", encoding="utf-8") as f:
            value = {(a, k): v for a, k, v in json.load(f)}
        assert list(value) == [(a, k) for a, k, _ in policies(mode)]
        assert all(len(v) == size for v in value.values())
        return value
    scores = {(a, k): [None] * size for a, k, _ in policies(mode)}
    for rank in range(6):
        parts = records(output / mode / f"rank{rank}.jsonl")
        assert [(a, k) for a, k, _ in parts] == list(scores)
        for arm, step, values in parts:
            assert len(values) == len(range(rank, size, 6))
            scores[arm, step][rank::6] = values
    if not compact.exists():
        with gzip.open(compact, "wt", encoding="utf-8") as f:
            json.dump(
                [
                    [a, k, [r[:3] for r in v] if mode == "greedy" else v]
                    for (a, k), v in scores.items()
                ],
                f,
                separators=(",", ":"),
            )
    return scores


def confirmed(hits, target=178):
    for j in range(1, len(hits)):
        if min(hits[j - 1 : j + 1]) >= target:
            return j * 8
    return None


def paired_interval(base, trial, tasks):
    """Paired bootstrap resampling whole training seeds and task IDs across methods."""
    ids = sorted(set(tasks))
    groups = [[i for i, t in enumerate(tasks) if t == name] for name in ids]
    diffs = [
        [sum(y[i] - x[i] for i in group) for group in groups]
        for x, y in zip(base, trial)
    ]
    assert len(diffs) == 3 and len(groups) == 7
    rng = random.Random(271000)
    draws = []
    for _ in range(20000):
        seeds = rng.choices(diffs, k=3)
        clusters = rng.choices(range(len(groups)), k=len(groups))
        num = sum(row[j] for row in seeds for j in clusters)
        den = 3 * sum(len(groups[j]) for j in clusters)
        draws.append(100 * num / den)
    draws.sort()
    return {
        "delta_pp": 100 * sum(map(sum, diffs)) / (3 * len(tasks)),
        "lo": draws[499],
        "hi": draws[19499],
    }


def main():
    tasks = json.loads(Path("results/p0/tasks.json").read_text())
    assert len(tasks) == 616 and not {x[0] for x in tasks[:192]} & {
        x[0] for x in tasks[192:]
    }
    labels = [r[0] for r in tasks[192:]]
    lengths = [r[2] for r in tasks[192:]]
    scores = read_scores("greedy", 616)
    nll = read_scores("nll", 616)
    with (P4 / "steps.csv").open() as f:
        data = list(csv.DictReader(f))
    with (P4 / "training.csv").open() as f:
        stats = {r["arm"]: r for r in csv.DictReader(f)}
    m = matrix()
    curves = []
    totals = {}
    endpoints = {}
    task_rows = []
    for job in m["jobs"]:
        name = job["name"]
        ss = [float(x["seconds"]) for x in data if x["arm"] == name]
        assert len(ss) == STEPS
        hits = []
        for k in range(0, STEPS + 1, 8):
            key = (name, k) if k else ("initial", 0)
            held = [r[0] for r in scores[key][192:]]
            assert len(held) == 424 and set(held) <= {0, 1}
            hits.append(sum(held))
            loss = ""
            if key in nll:
                loss = sum(v * l for v, l in zip(nll[key][192:], lengths)) / sum(
                    lengths
                )
                assert math.isfinite(loss) and loss > 0
            curves.append(
                {
                    "arm": name,
                    "step": k,
                    "seconds": sum(ss[:k]),
                    "gpu_hours": sum(ss[:k]) / 600,
                    "hits": sum(held),
                    "accuracy": sum(held) * 100 / 424,
                    "nll": loss,
                }
            )
            if k == STEPS:
                endpoints[name] = held
                for task in sorted(set(labels)):
                    task_rows.append(
                        {
                            "arm": name,
                            "task": task,
                            "n": labels.count(task),
                            "hits": sum(v for v, t in zip(held, labels) if t == task),
                        }
                    )
        when = confirmed(hits)
        totals[name] = {
            "arm": name,
            "hits": hits[-1],
            "nll": curves[-1]["nll"],
            "confirmed_step": when,
            "gpu_hours_to_target": sum(ss[:when]) / 600 if when else None,
            "total_gpu_hours": sum(ss) / 600,
            "tokens_s": float(stats[name]["tokens_s"]),
        }
    save(P4 / "curves.csv", curves)
    save(P4 / "quality.csv", list(totals.values()))
    save(P4 / "tasks.csv", task_rows)
    paired = []
    intervals = []
    arms = {job["arm"] for job in m["jobs"]}
    for b in sorted(arms & {"base", "tuned"}):
        for a in sorted(arms & {"yu", "new"}):
            costs = []
            through = []
            base = []
            trial = []
            comparable = a == "yu" or not m["corrected"]
            for seed in SEEDS:
                u = f"{b}_{seed}"
                v = f"{a}_{seed}"
                x, y = endpoints[u], endpoints[v]
                base.append(x)
                trial.append(y)
                speed = None
                if totals[u]["confirmed_step"] and totals[v]["confirmed_step"]:
                    speed = (
                        totals[u]["gpu_hours_to_target"]
                        / totals[v]["gpu_hours_to_target"]
                    )
                    costs.append(speed)
                tok = (
                    totals[v]["tokens_s"] / totals[u]["tokens_s"]
                    if comparable
                    else None
                )
                if comparable:
                    through.append(tok)
                paired.append(
                    {
                        "baseline": b,
                        "arm": a,
                        "seed": seed,
                        "won": sum(j > i for i, j in zip(x, y)),
                        "lost": sum(j < i for i, j in zip(x, y)),
                        "same_order": comparable,
                        "token_ratio": tok,
                        "time_to_quality_ratio": speed,
                    }
                )
            diff = paired_interval(base, trial, labels)
            intervals.append(
                {
                    "baseline": b,
                    "arm": a,
                    **diff,
                    "noninferior": diff["lo"] > -2,
                    "median_token_ratio": st.median(through) if through else None,
                    "target_pairs": len(costs),
                    "median_time_ratio": st.median(costs) if len(costs) == 3 else None,
                }
            )
    save(P4 / "paired.csv", paired)
    save(P4 / "intervals.csv", intervals)
    # Post hoc robustness display only. The primary threshold remains 178.
    sweep = []
    for threshold in range(176, 181):
        times = {}
        for arm in totals:
            curve = [row for row in curves if row["arm"] == arm]
            k = confirmed([p["hits"] for p in curve], threshold)
            if k:
                times[arm] = curve[k // 8]["gpu_hours"]
        for b in sorted(arms & {"base", "tuned"}):
            for a in sorted(arms & {"yu", "new"}):
                ratios = [
                    times[f"{b}_{s}"] / times[f"{a}_{s}"]
                    for s in SEEDS
                    if f"{b}_{s}" in times and f"{a}_{s}" in times
                ]
                sweep.append(
                    {
                        "target": threshold,
                        "control": b,
                        "arm": a,
                        "pairs": len(ratios),
                        "median": st.median(ratios) if len(ratios) == 3 else None,
                    }
                )
    save(P4 / "sensitivity.csv", sweep)
    print(intervals)


if __name__ == "__main__":
    main()
