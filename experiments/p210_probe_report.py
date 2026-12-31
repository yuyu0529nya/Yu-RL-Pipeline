"""Recompute the post-hoc diagnostic only. No model quality gate is evaluated here."""

import csv
import math
import sys
from collections import Counter, defaultdict

from experiments.p27_task import reward
from experiments.p29_train_signal import band
from experiments.p210_digit import DIR, JOBS, bank, rows
from experiments.p210_strata import (
    MODES,
    SHARDS,
    design,
    digits,
    probabilities,
    selection,
)
from experiments.p210_training import count_signal
from experiments.r2_stats import save


def expected(p):
    """For an interval with mass p, four equispaced draws make floor/ceil(4p) hits."""
    assert 0 <= p <= 1
    return {
        "iid_mixed": 1 - p**4 - (1 - p) ** 4,
        "strata_mixed": min(1.0, 4 * p, 4 * (1 - p)),
        "iid_miss": (1 - p) ** 4,
        "strata_miss": max(0.0, 1 - 4 * p),
    }


def verify_digits(data):
    locked = {
        (r["arm"], int(r["seed"])): r["adapter"]
        for r in rows("snapshots")
        if r["step"] == "200"
    }
    greedy = {
        (r["arm"], int(r["seed"]), int(r["case"])): r["prediction"]
        for r in rows("eval")
        if r["step"] == "200"
    }
    assert len(greedy) == 4620
    case = bank()
    bins = defaultdict(Counter)
    for a, s in JOBS:
        for part, i, z in case:
            d = data[a, s, part, i]
            assert d["actual"] == z["turns"] and d["adapter"] == locked[a, s]
            probs = probabilities(d)
            if d["top"].startswith("token_"):
                assert float(d["tail"]) + 1e-5 >= max(
                    float(d[f"p{k}"]) for k in range(10)
                )
            else:
                assert probs[int(d["top"])] == max(probs)
            mass = sum(float(d[f"p{k}"]) for k in range(10))
            assert math.isclose(float(d["tail"]), max(0.0, 1 - mass), abs_tol=1e-12)
            assert int(d["available"]) == sum(x > 0 for x in probs)
            p = probs[int(d["actual"])]
            c = Counter(
                n=1,
                top_correct=int(d["actual"] == d["top"]),
                top_two=int(d["top"] == "2"),
                nondigit_top=int(d["top"].startswith("token_")),
                p_true=p,
                omitted=float(d["tail"]),
                omitted_gt_01=int(float(d["tail"]) > 0.01),
                p_lt_05=int(p < 0.05),
                p_lt_01=int(p < 0.01),
                **expected(p),
            )
            if part == "held":
                c["matches_greedy"] = int(greedy[a, s, i] == d["top"])
            for b in ("all", band(d["actual"])):
                bins[a, part, b].update(c)
    # Training rows have no matched greedy endpoint.
    result = []
    for (a, part, b), c in sorted(bins.items()):
        result.append(
            dict(
                arm=a,
                part=part,
                turns=b,
                **{
                    k: v
                    if k in ("n", "top_correct", "top_two", "p_lt_05", "p_lt_01")
                    else v / c["n"]
                    for k, v in c.items()
                    if k != "matches_greedy"
                },
                matches_greedy=c["matches_greedy"] if part == "held" else "",
            )
        )
    save(DIR / "probability.csv", result)
    print(
        "Positions",
        len(data),
        "omitted mass max",
        max(float(r["tail"]) for r in data.values()),
        "matched endpoint",
        sum(c["matches_greedy"] for (a, p, b), c in bins.items() if b == "all"),
    )


def replay_groups(data):
    chosen = selection()
    groups = defaultdict(dict)
    for rank in range(SHARDS):
        with (DIR / f"replay_{rank}.csv").open() as f:
            for r in csv.DictReader(f):
                a, s, i, m, j = (
                    r["arm"],
                    int(r["seed"]),
                    int(r["idx"]),
                    r["mode"],
                    int(r["slot"]),
                )
                assert (
                    (a, s) in JOBS
                    and i in chosen[rank::SHARDS]
                    and m in MODES
                    and 0 <= j < 4
                )
                d = data[a, s, "train", i]
                draws, seeds = design(probabilities(d), s, i)
                assert draws[MODES.index(m)][j] == int(r["digit"]) and seeds[j] == int(
                    r["rng"]
                )
                assert r["adapter"] == d["adapter"] and 6 < int(r["tokens"]) <= 1280
                t = {k: int(r[k]) for k in ("joint", "call", "facts", "format")}
                assert (
                    set(t.values()) <= {0, 1}
                    and t["joint"] == t["call"] * t["facts"] * t["format"]
                )
                assert 8 * reward(t) == int(r["score"])
                assert len(r["sha"]) == 64 and j not in groups[a, s, i, m]
                groups[a, s, i, m][j] = r
    assert len(groups) == len(chosen) * len(JOBS) * len(MODES)
    return groups


def replay_summary(data):
    groups = replay_groups(data)
    bins = defaultdict(Counter)
    paired = defaultdict(Counter)
    for a, s in JOBS:
        for i in selection():
            z = data[a, s, "train", i]
            b = band(z["actual"])
            measurements = []
            for m in MODES:
                batch = [groups[a, s, i, m][j] for j in range(4)]
                scores = [r["score"] for r in batch]
                pred = [r["prediction"] for r in batch]
                c = count_signal(z["actual"], pred, scores)
                c.update(
                    {
                        "tokens": sum(int(r["tokens"]) for r in batch),
                        "points": sum(map(int, scores)),
                        "next_hits": sum(int(r["call"]) for r in batch),
                        "changed_digit": sum(
                            r["prediction"] != r["digit"] for r in batch
                        ),
                    }
                )
                measurements.append(c)
                for arm in ("all", a):
                    for k in ("all", b):
                        for seed in ("all", str(s)):
                            bins[arm, seed, k, m].update(c)
            baseline, new = measurements
            for metric in ("effective", "mixed_count", "flat_all_wrong", "all_wrong"):
                x, y = baseline[metric], new[metric]
                for arm in ("all", a):
                    for k in ("all", b):
                        paired[arm, k, metric].update(
                            n=1,
                            both=x * y,
                            added=(1 - x) * y,
                            removed=x * (1 - y),
                            neither=(1 - x) * (1 - y),
                        )
    output = [
        dict(arm=a, seed=s, turns=b, mode=m, **c)
        for (a, s, b, m), c in sorted(bins.items())
    ]
    contrasts = [
        dict(arm=a, turns=b, metric=k, **c) for (a, b, k), c in sorted(paired.items())
    ]
    save(DIR / "replay_summary.csv", output)
    save(DIR / "transitions.csv", contrasts)
    for m in MODES:
        print(m, dict(bins["all", "all", "all", m]))


def matched_suffix(data):
    """Sensitivity analysis, keeping an entire answer fixed whenever the digit agrees.

    Pick the common completion by policy name, without inspecting its quality.
    Do this twice, once with each policy as the source of common completions.
    """
    groups = replay_groups(data)
    totals = defaultdict(Counter)
    for a, s in JOBS:
        for i in selection():
            iid, strata = [groups[a, s, i, m] for m in MODES]
            same = [j for j in range(4) if iid[j]["digit"] == strata[j]["digit"]]
            assert 0 in same
            shared = Counter(
                same_digit=len(same),
                same_text=sum(iid[j]["sha"] == strata[j]["sha"] for j in same),
                same_reward=sum(iid[j]["score"] == strata[j]["score"] for j in same),
            )
            for source in MODES:
                common = groups[a, s, i, source]
                for mode in MODES:
                    batch = [
                        common[j] if j in same else groups[a, s, i, mode][j]
                        for j in range(4)
                    ]
                    stats = count_signal(
                        data[a, s, "train", i]["actual"],
                        [r["prediction"] for r in batch],
                        [r["score"] for r in batch],
                    )
                    for arm in (a, "all"):
                        c = totals[arm, source, mode]
                        c.update(shared)
                        c.update(
                            {
                                k: stats[k]
                                for k in (
                                    "groups",
                                    "effective",
                                    "flat_all_wrong",
                                    "joint_hits",
                                    "mixed_count",
                                )
                            }
                        )
    save(
        DIR / "suffix_control.csv",
        [
            dict(arm=a, source=source, mode=m, **c)
            for (a, source, m), c in sorted(totals.items())
        ],
    )


def costs():
    # Include compute from interrupted probes, even if the partial data were not used.
    plans = [("digit", 2), ("strata", 8)]
    if (DIR / "initial").exists():
        plans.insert(0, ("initial/digit", 2))
    for kind, n in plans:
        seconds = []
        for rank in range(n):
            base = DIR / f"{kind}_{rank}"
            assert base.with_suffix(".exit").read_text().strip() == (
                "1" if kind.startswith("initial") else "0"
            )
            seconds.append(
                int(base.with_suffix(".end").read_text())
                - int(base.with_suffix(".start").read_text())
            )
        assert min(seconds) > 0
        print(kind, seconds, sum(seconds) / 3600, "GPU hours")


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] in ([], ["digits"])
    raw = digits()
    verify_digits(raw)
    if not sys.argv[1:]:
        replay_summary(raw)
        matched_suffix(raw)
        costs()
