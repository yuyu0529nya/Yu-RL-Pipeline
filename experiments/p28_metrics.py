"""Pure standard-library analysis shared by the server exporter and portable verifier."""

import statistics as st
from collections import Counter

from experiments.p26_stats import group, p95, paired_eval
from experiments.p27_metrics import quality, totals
from experiments.p27_task import SEEDS
from experiments.p28_plan import MARGIN, method

ARMS = ("verl", "yu")
SPLITS = ("all", "old", "new")


def subset(records, split):
    assert split in SPLITS
    return records if split == "all" else [r for r in records if r["split"] == split]


def curves(evals, steps):
    seconds = Counter()
    times = {}
    for r in steps:
        run = (r["arm"], int(r["seed"]))
        seconds[run] += float(r["seconds"])
        times[run + (int(r["step"]),)] = seconds[run] / 600
    rows = []
    for (version, arm, seed, k), part in group(
        evals, "version", "arm", "seed", "step"
    ).items():
        for split in SPLITS:
            b = subset(part, split)
            errs = Counter(r["history_check"] for r in b)
            rows.append(
                {
                    "version": version,
                    "arm": arm,
                    "seed": seed,
                    "step": k,
                    "split": split,
                    "gpu_h": times[arm, int(seed), int(k)] if version == "p28" else "",
                    **quality(b),
                    "turn_errors": errs["turns"] + errs["both"],
                    "list_errors": errs["calls"] + errs["both"],
                    "invalid": errs["invalid"],
                }
            )
    return rows


def paired(evals):
    summary = []
    blocks = []
    for version in ("p27", "p28"):
        end = [r for r in evals if r["version"] == version and int(r["step"]) == 200]
        for split in SPLITS:
            for key in ("joint", "call"):
                z = [{**t, "hit": t[key]} for t in subset(end, split)]
                stats, by_task = paired_eval(z)
                summary.append(
                    {
                        "version": version,
                        "split": split,
                        "metric": key,
                        **stats,
                        "passed": int(stats["lo"] > -MARGIN),
                    }
                )
                if split == "all":
                    blocks += [
                        {"version": version, "metric": key, **row} for row in by_task
                    ]
    return summary, blocks


def cost(jobs):
    result = []
    for s in [*map(str, SEEDS), "all"]:
        pairs = [
            [r for r in jobs if (s == "all" or s == str(r["seed"])) and r["arm"] == a]
            for a in ARMS
        ]
        assert all(len(b) == (3 if s == "all" else 1) for b in pairs)
        for scope, field in [("steps", "seconds"), ("job", "monitor_s")]:
            v, y = [sum(float(r[field]) for r in j) / 600 for j in pairs]
            result.append(
                {
                    "seed": s,
                    "scope": scope,
                    "verl_gpu_h": v,
                    "yu_gpu_h": y,
                    "saved_h": v - y,
                    "fraction": 1 - y / v,
                    "speedup": v / y,
                }
            )
    return result


def verdict(intervals, costs):
    q = {
        t["metric"]: float(t["lo"])
        for t in intervals
        if t["version"] == "p28" and t["split"] == "all"
    }
    h = {t["scope"]: float(t["fraction"]) for t in costs if t["seed"] == "all"}
    assert set(q) == {"call", "joint"} and set(h) == {"job", "steps"}
    quality_ok = min(q.values()) > -MARGIN
    budget_ok = min(h.values()) >= method()["target"]
    return {
        "lower_pp": q,
        "savings": h,
        "noninferior": quality_ok,
        "halved": budget_ok,
        "passed": quality_ok and budget_ok,
    }


def distributions(values):
    result = []
    for (k, loc), b in group(values, "step", "loc").items():
        v = [float(t["tv"]) for t in b]
        result.append(
            {
                "step": k,
                "region": loc,
                "n": len(v),
                "vocab": b[0]["vocab"],
                "tv": st.mean(v),
                "p95": p95(v),
                "max": max(v),
                "mean_kl": st.mean(float(t["kl"]) for t in b),
                "top1_changes": sum(int(t["top1"]) for t in b),
            }
        )
    return result


def training_tables(steps):
    pooled = [{"arm": a, **totals([t for t in steps if t["arm"] == a])} for a in ARMS]
    windows = [
        {"arm": a, "seed": s, "end": i + 20, **totals(b[i : i + 20])}
        for (a, s), b in group(steps, "arm", "seed").items()
        for i in range(0, 200, 20)
    ]
    return pooled, windows


def user_counts(evals):
    rows = []
    for (version, arm, seed, k, split), block in group(
        [t for t in evals if int(t["step"]) >= 160],
        "version",
        "arm",
        "seed",
        "step",
        "split",
    ).items():
        for (task,), b in group(block, "task").items():
            c = Counter(t["history_check"] for t in b)
            rows.append(
                {
                    "version": version,
                    "arm": arm,
                    "seed": seed,
                    "step": k,
                    "split": split,
                    "task": task,
                    "n": len(b),
                    **{k: c[k] for k in ("ok", "turns", "calls", "both", "invalid")},
                    "joint": sum(int(t["joint"]) for t in b),
                    "call": sum(int(t["call"]) for t in b),
                }
            )
    return rows
