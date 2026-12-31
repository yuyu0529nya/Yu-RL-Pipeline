"""P2-9 analysis for raw exports and CSV replays. No model or GPU dependencies.

All signed differences compare the main Yu arm to the named reference.
Only the complete 200-step Yu vs veRL comparison enters the decision.
"""

import math
import re
from collections import Counter

from experiments.p26_stats import group, paired_eval
from experiments.p27_task import SEEDS, STEPS, N
from experiments.p28_metrics import SPLITS, subset
from experiments.p28_plan import MARGIN

PRIMARY = ("verl", "yu")
REFERENCES = ("verl", "data", "lr", "stock")
ARMS = (*PRIMARY, *REFERENCES[1:])
SEED_ROWS = (*map(str, SEEDS), "all")
CASES = range(N, N + 770)
METRICS = ("joint", "call", "count")
HISTORY = {"ok", "turns", "calls", "both", "invalid"}
TARGET = 0.5


def _key(r):
    return r["arm"], int(r["seed"]), int(r["case"])


def _hit(row, metric):
    if metric == "count":
        # A wrong tool history can coexist with the correct USER count.
        return int(row["history_check"] in ("ok", "calls"))
    return int(row[metric])


def _endpoints(evals):
    """Reject repeated passes, varying case membership or inconsistent labels."""
    metadata = {}
    coverage = group(evals, "arm", "step")
    present = set()
    expected = {(s, i) for s in SEEDS for i in CASES}
    for (arm, step), rows in coverage.items():
        step = int(step)
        assert arm in ARMS and 0 < step <= STEPS
        assert len(rows) == len(expected)
        assert {(int(r["seed"]), int(r["case"])) for r in rows} == expected
        assert (arm, step) not in present
        present.add((arm, step))
        for r in rows:
            i = int(r["case"])
            meta = (str(r["task"]), r["split"])
            assert metadata.setdefault(i, meta) == meta
            assert r["split"] == ("old" if i < N + 245 else "new")
            assert r["history_check"] in HISTORY
            assert int(r["facts"]) == int(r["history_check"] == "ok")
            assert int(r["call"]) in (0, 1) and int(r["format"]) in (0, 1)
            assert int(r["joint"]) == int(r["call"]) * int(r["facts"]) * int(
                r["format"]
            )
            assert int(r["tokens"]) > 0 and re.fullmatch("[0-9a-f]{64}", r["sha"])
    assert all((a, STEPS) in present for a in ARMS)
    assert {k for a, k in present if a == "verl"} == {
        k for a, k in present if a == "yu"
    }
    old, new = [
        {t for t, part in metadata.values() if part == s} for s in ("old", "new")
    ]
    assert len(old) == 7 and len(new) == 12 and old.isdisjoint(new)
    return [r for r in evals if int(r["step"]) == STEPS]


def curves(evals):
    result = []
    for (arm, k), rows in sorted(
        group(evals, "arm", "step").items(),
        key=lambda item: (int(item[0][1]), ARMS.index(item[0][0])),
    ):
        for split in SPLITS:
            data = subset(rows, split)
            batches = group(data, "seed")
            batches = {str(s): b for (s,), b in batches.items()}
            batches["all"] = data
            for seed in SEED_ROWS:
                b = batches[seed]
                n = len(b)
                errs = Counter(r["history_check"] for r in b)
                hits = {
                    key: sum(_hit(r, key) for r in b)
                    for key in (*METRICS, "facts", "format")
                }
                result.append(
                    {
                        "arm": arm,
                        "seed": seed,
                        "step": int(k),
                        "split": split,
                        "n": n,
                        "hits": hits["joint"],
                        "calls": hits["call"],
                        "count_hits": hits["count"],
                        **{key: v / n for key, v in hits.items()},
                        "turn_errors": errs["turns"] + errs["both"],
                        "list_errors": errs["calls"] + errs["both"],
                        "invalid": errs["invalid"],
                        "tokens": sum(int(r["tokens"]) for r in b) / n,
                    }
                )
    return result


def paired(end, draws=20000):
    """Reuse the exact P2-8 paired seed × task draws, relabeling one control at a time."""
    assert draws > 0
    summary, tasks, seeds = [], [], []
    for ref in REFERENCES:
        for split in SPLITS:
            b = [r for r in subset(end, split) if r["arm"] in (ref, "yu")]
            for metric in METRICS:
                paired_rows = [
                    {
                        "arm": "yu" if r["arm"] == "yu" else "verl",
                        "seed": int(r["seed"]),
                        "task": str(r["task"]),
                        "case": int(r["case"]),
                        "step": int(r["step"]),
                        "hit": _hit(r, metric),
                    }
                    for r in b
                ]
                stats, by_task = paired_eval(paired_rows, draws=draws)
                assert 2 * stats["n"] == len(b)
                info = {"reference": ref, "split": split, "metric": metric}
                summary.append(
                    {
                        **info,
                        **stats,
                        "ref_hits": stats["both"] + stats["loss"],
                        "yu_hits": stats["both"] + stats["gain"],
                        "primary": int(
                            ref == "verl"
                            and split == "all"
                            and metric in ("joint", "call")
                        ),
                    }
                )
                for (seed,), parts in group(by_task, "seed").items():
                    t = {
                        key: sum(p[key] for p in parts)
                        for key in ("n", "verl", "yu", "gain", "loss")
                    }
                    seeds.append(
                        {
                            **info,
                            "seed": seed,
                            "n": t["n"],
                            "ref_hits": t["verl"],
                            "yu_hits": t["yu"],
                            "gain": t["gain"],
                            "loss": t["loss"],
                            "pp": 100 * (t["gain"] - t["loss"]) / t["n"],
                        }
                    )
                    if split == "all":
                        for p in parts:
                            tasks.append(
                                {
                                    "reference": ref,
                                    "metric": metric,
                                    "seed": seed,
                                    "task": p["task"],
                                    "n": p["n"],
                                    "ref_hits": p["verl"],
                                    "yu_hits": p["yu"],
                                    "gain": p["gain"],
                                    "loss": p["loss"],
                                }
                            )
    return {"intervals": summary, "paired_tasks": tasks, "paired_seeds": seeds}


def cost(jobs):
    lookup = {(r["arm"], int(r["seed"])): r for r in jobs}
    assert len(lookup) == len(jobs) and set(lookup) == {
        (a, s) for a in ARMS for s in SEEDS
    }
    for r in jobs:
        assert int(r["steps"]) == STEPS
        assert math.isfinite(float(r["monitor_s"]))
        assert 0 < float(r["seconds"]) <= float(r["monitor_s"])
    result = []
    for ref in REFERENCES:
        for seed in SEED_ROWS:
            ids = SEEDS if seed == "all" else (int(seed),)
            for scope, key in (("steps", "seconds"), ("job", "monitor_s")):
                a, b = [
                    sum(float(lookup[arm, s][key]) for s in ids) / 600
                    for arm in (ref, "yu")
                ]
                result.append(
                    {
                        "reference": ref,
                        "seed": seed,
                        "scope": scope,
                        "ref_gpu_h": a,
                        "yu_gpu_h": b,
                        "saved_h": a - b,
                        "fraction": 1 - b / a,
                        "speedup": a / b,
                    }
                )
    return result


def determinism(end, repeats):
    """Full token digest agreement, separate from agreement on score labels."""
    first = {_key(r): r for r in end}
    second = {_key(r): r for r in repeats}
    assert len(first) == len(end) and len(second) == len(repeats)
    assert first.keys() == second.keys()
    assert all(int(r.get("step", STEPS)) == STEPS for r in repeats)
    groups = Counter()
    for (arm, seed, i), r in first.items():
        z = second[arm, seed, i]
        assert re.fullmatch("[0-9a-f]{64}", z["sha"])
        for field in ("task", "split", "adapter"):
            if field in r and field in z:
                assert str(r[field]) == str(z[field])
        equal = int(r["sha"] == z["sha"])
        if equal:
            for field in ("joint", "call", "history_check", "tokens"):
                if field in z:
                    assert str(r[field]) == str(z[field])
        for key in (str(seed), "all"):
            groups[arm, key, "n"] += 1
            groups[arm, key, "equal"] += equal
    result = []
    for arm in ARMS:
        for seed in SEED_ROWS:
            n = groups[arm, seed, "n"]
            equal = groups[arm, seed, "equal"]
            assert n == len(CASES) * (len(SEEDS) if seed == "all" else 1)
            result.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "n": n,
                    "equal": equal,
                    "changed": n - equal,
                    "agreement": equal / n,
                }
            )
    return result


def _prediction(value):
    if value == "invalid":
        return None
    assert re.fullmatch(r"-?\d+", str(value))
    return int(value)


def stress_summary(stress, end):
    """Two correct absolute counts and the correct change are distinct diagnostics."""
    case_tasks = {int(r["case"]): str(r["task"]) for r in end}
    labels = {}
    seen = set()
    for r in stress:
        arm, s, i = _key(r)
        assert arm in ARMS and s in SEEDS and (arm, s, i) not in seen
        seen.add((arm, s, i))
        assert case_tasks[i] == str(r["task"])
        before = int(r["turns"])
        assert before > 0 and int(r["changed_turns"]) == before + 1
        assert labels.setdefault(i, before) == before
    assert len(labels) == 748 and len(seen) == len(labels) * len(ARMS) * len(SEEDS)
    result = []
    for arm in ARMS:
        by_seed = {
            str(s): b
            for (s,), b in group([r for r in stress if r["arm"] == arm], "seed").items()
        }
        by_seed["all"] = [r for r in stress if r["arm"] == arm]
        for seed in SEED_ROWS:
            b = by_seed[seed]
            hits = Counter()
            for r in b:
                a, c = (_prediction(r[k]) for k in ("prediction", "changed_prediction"))
                first = a == int(r["turns"])
                second = c == int(r["changed_turns"])
                hits[first, second] += 1
                if a is None or c is None:
                    hits["invalid"] += 1
                else:
                    hits["plus_one"] += int(c == a + 1)
                    hits["unchanged"] += int(c == a)
            n = len(b)
            both = hits[True, True]
            gain, loss = hits[False, True], hits[True, False]
            result.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "n": n,
                    "original_hits": both + loss,
                    "changed_hits": both + gain,
                    "gain": gain,
                    "loss": loss,
                    "both": both,
                    "neither": hits[False, False],
                    "plus_one": hits["plus_one"],
                    "unchanged": hits["unchanged"],
                    "invalid": hits["invalid"],
                    "original": (both + loss) / n,
                    "changed": (both + gain) / n,
                    "both_rate": both / n,
                    "plus_one_rate": hits["plus_one"] / n,
                }
            )
    return result


def verdict(intervals, costs, repeat_stats):
    """Ablations, stress tests and earlier checkpoints cannot replace the locked test."""
    tests = [
        r
        for r in intervals
        if r["reference"] == "verl"
        and r["split"] == "all"
        and r["metric"] in ("joint", "call")
    ]
    budget = [r for r in costs if r["reference"] == "verl" and str(r["seed"]) == "all"]
    agreement = [
        r for r in repeat_stats if r["arm"] in PRIMARY and str(r["seed"]) == "all"
    ]
    q = {r["metric"]: float(r["lo"]) for r in tests}
    h = {r["scope"]: float(r["fraction"]) for r in budget}
    assert len(tests) == len(budget) == len(agreement) == 2
    assert set(q) == {"joint", "call"} and set(h) == {"steps", "job"}
    assert all(math.isfinite(v) for v in (*q.values(), *h.values()))
    assert {r["arm"] for r in agreement} == set(PRIMARY)
    assert all(int(r["n"]) == len(SEEDS) * len(CASES) for r in agreement)
    quality_ok = min(q.values()) > -MARGIN
    budget_ok = min(h.values()) >= TARGET
    deterministic = all(int(r["equal"]) == int(r["n"]) for r in agreement)
    return {
        "lower_pp": q,
        "savings": h,
        "noninferior": quality_ok,
        "halved": budget_ok,
        "deterministic": deterministic,
        "passed": quality_ok and budget_ok and deterministic,
    }


def tables(evals, jobs, repeats, stress=None, *, draws=20000):
    """Return portable CSV tables plus the registered decision, given lists of rows."""
    end = _endpoints(evals)
    results = {
        "curve": curves(evals),
        "cost": cost(jobs),
        "determinism": determinism(end, repeats),
    }
    if stress is not None:
        results["stress_summary"] = stress_summary(stress, end)
    results.update(paired(end, draws))
    return results, verdict(
        results["intervals"], results["cost"], results["determinism"]
    )
