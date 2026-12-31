"""Two-arm P2-10 analysis. Keep the P2-9 comparison, cost and decision protocol."""

import math
import re
from collections import Counter

from experiments import p29_metrics as previous
from experiments.p26_stats import group, paired_eval
from experiments.p27_task import CAP, SEEDS, STEPS, N
from experiments.p28_metrics import SPLITS, subset
from experiments.p28_metrics import cost as training_cost
from experiments.p28_plan import CHECKS
from experiments.p29_breakdown import by_count as count_buckets
from experiments.p29_metrics import CASES, PRIMARY, SEED_ROWS, verdict

ARMS = PRIMARY
STRESS_CASES = 748
BUCKETS = ("1", "2", "3", "4+")


def _endpoints(evals):
    """Require one full first pass for every paired seed at each checkpoint."""
    expected = {(arm, s, k) for arm in ARMS for s in SEEDS for k in CHECKS}
    blocks = group(evals, "arm", "seed", "step")
    assert len(blocks) == len(expected)
    assert {(a, int(s), int(k)) for a, s, k in blocks} == expected
    metadata = {}
    for rows in blocks.values():
        assert len(rows) == len(CASES) and sorted(int(r["case"]) for r in rows) == list(
            CASES
        )
        for r in rows:
            i = int(r["case"])
            turns = int(r["turns"])
            meta = str(r["task"]), r["split"], turns
            assert turns > 0 and metadata.setdefault(i, meta) == meta
            assert r["split"] == ("old" if i < N + 245 else "new")
            assert r["history_check"] in previous.HISTORY
            assert int(r["facts"]) == int(r["history_check"] == "ok")
            assert (turns == previous._prediction(r["prediction"])) == bool(
                previous._hit(r, "count")
            )
            assert int(r["call"]) in (0, 1) and int(r["format"]) in (0, 1)
            assert int(r["joint"]) == int(r["call"]) * int(r["facts"]) * int(
                r["format"]
            )
            assert 0 < int(r["tokens"]) <= CAP and re.fullmatch(
                "[0-9a-f]{64}", r["sha"]
            )
    old, new = [
        {t for t, split, _ in metadata.values() if split == name}
        for name in ("old", "new")
    ]
    assert len(old) == 7 and len(new) == 12 and old.isdisjoint(new)
    return [r for r in evals if int(r["step"]) == STEPS]


def _counts(rows):
    """Aggregate only rows with matching case, training seed and metric."""
    return {
        "n": sum(r["n"] for r in rows),
        "ref_hits": sum(r["verl"] for r in rows),
        "yu_hits": sum(r["yu"] for r in rows),
        "gain": sum(r["gain"] for r in rows),
        "loss": sum(r["loss"] for r in rows),
    }


def paired(end, draws=20000):
    """The crossed bootstrap resamples paired training seeds and entire tasks."""
    assert draws > 0
    intervals, tasks, seeds = [], [], []
    for split in SPLITS:
        b = subset(end, split)
        for metric in previous.METRICS:
            pairs = [dict(r, hit=previous._hit(r, metric)) for r in b]
            stats, by_task = paired_eval(pairs, draws=draws)
            assert stats["n"] * 2 == len(b)
            info = {"reference": "verl", "split": split, "metric": metric}
            intervals.append(
                {
                    **info,
                    **stats,
                    "ref_hits": stats["both"] + stats["loss"],
                    "yu_hits": stats["both"] + stats["gain"],
                    "primary": int(split == "all" and metric in ("joint", "call")),
                }
            )
            for (s,), rows in group(by_task, "seed").items():
                totals = _counts(rows)
                seeds.append(
                    {
                        **info,
                        "seed": s,
                        **totals,
                        "pp": 100 * (totals["gain"] - totals["loss"]) / totals["n"],
                    }
                )
                if split == "all":
                    tasks.extend(
                        {
                            "reference": "verl",
                            "metric": metric,
                            "seed": s,
                            "task": str(r["task"]),
                            **_counts([r]),
                        }
                        for r in rows
                    )
    return {"intervals": intervals, "paired_tasks": tasks, "paired_seeds": seeds}


def cost(jobs):
    assert len(jobs) == len(ARMS) * len(SEEDS)
    assert {(r["arm"], int(r["seed"])) for r in jobs} == {
        (a, s) for a in ARMS for s in SEEDS
    }
    for r in jobs:
        assert int(r["steps"]) == STEPS and math.isfinite(float(r["monitor_s"]))
        assert 0 < float(r["seconds"]) <= float(r["monitor_s"])
    budget = training_cost(sorted(jobs, key=lambda r: int(r["seed"])))
    return [
        {
            "reference": "verl",
            **{("ref_gpu_h" if k == "verl_gpu_h" else k): v for k, v in r.items()},
        }
        for r in budget
    ]


def _batches(rows):
    """Group by arm and training seed. 'all' pools numerators and denominators."""
    by_seed = group(rows, "arm", "seed")
    for a in ARMS:
        parts = {str(s): b for (arm, s), b in by_seed.items() if arm == a}
        assert set(parts) == set(SEED_ROWS[:-1])
        parts["all"] = [r for b in parts.values() for r in b]
        for s in SEED_ROWS:
            yield a, s, parts[s]


def determinism(end, repeats):
    first = {previous._key(r): r for r in end}
    second = {previous._key(r): r for r in repeats}
    assert (
        len(first) == len(end)
        and len(second) == len(repeats)
        and first.keys() == second.keys()
    )
    for key, r in first.items():
        z = second[key]
        assert int(z.get("step", STEPS)) == STEPS and re.fullmatch(
            "[0-9a-f]{64}", z["sha"]
        )
        for k in ("task", "split", "adapter", "turns"):
            if k in z and k in r:
                assert str(z[k]) == str(r[k])
        if z["sha"] == r["sha"]:
            for k in ("joint", "call", "tokens", "history_check", "prediction"):
                if k in z:
                    assert str(z[k]) == str(r[k])
    result = []
    for arm, seed, rows in _batches(end):
        n = len(rows)
        assert n == len(CASES) * (len(SEEDS) if seed == "all" else 1)
        equal = sum(r["sha"] == second[previous._key(r)]["sha"] for r in rows)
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


def by_count(end):
    """Use P2-9's endpoint buckets on normalized CSV fields, retaining seed detail."""
    result = []
    for _, seed, rows in _batches(end):
        normalized = [
            dict(r, turns=str(r["turns"]), prediction=str(r["prediction"]))
            for r in rows
        ]
        result.extend({"seed": seed, **r} for r in count_buckets(normalized))
    return result


def _stress_stats(rows):
    flags = Counter()
    for r in rows:
        before, after = (
            previous._prediction(r["prediction"]),
            previous._prediction(r["changed_prediction"]),
        )
        flags[before == int(r["turns"]), after == int(r["changed_turns"])] += 1
        if before is None or after is None:
            flags["invalid"] += 1
        else:
            flags["plus_one"] += int(after == before + 1)
            flags["unchanged"] += int(after == before)
    n = len(rows)
    gain, loss, both = flags[False, True], flags[True, False], flags[True, True]
    return {
        "n": n,
        "original_hits": both + loss,
        "changed_hits": both + gain,
        "gain": gain,
        "loss": loss,
        "both": both,
        "neither": flags[False, False],
        "plus_one": flags["plus_one"],
        "unchanged": flags["unchanged"],
        "invalid": flags["invalid"],
        "original": (both + loss) / n,
        "changed": (both + gain) / n,
        "both_rate": both / n,
        "plus_one_rate": flags["plus_one"] / n,
    }


def stress_tables(stress, end):
    """Compare the 748 original prompts with their USER-split versions, once each."""
    original = {previous._key(r): r for r in end}
    seen = set()
    ids = set()
    for r in stress:
        key = previous._key(r)
        assert key in original and key not in seen
        seen.add(key)
        ids.add(key[-1])
        base = original[key]
        assert all(str(r[k]) == str(base[k]) for k in ("task", "turns", "prediction"))
        assert int(r["changed_turns"]) == int(r["turns"]) + 1
    assert len(ids) == STRESS_CASES and len(seen) == STRESS_CASES * len(ARMS) * len(
        SEEDS
    )
    summary, buckets = [], []
    for arm, seed, rows in _batches(stress):
        info = {"arm": arm, "seed": seed}
        summary.append({**info, **_stress_stats(rows)})
        # The grouping variable is the original count, not the predicted or edited count.
        for label in BUCKETS:
            part = [
                r
                for r in rows
                if (str(r["turns"]) if int(r["turns"]) < 4 else "4+") == label
            ]
            if part:
                buckets.append({**info, "turns": label, **_stress_stats(part)})
    return {"stress_summary": summary, "stress_by_count": buckets}


def tables(evals, jobs, repeats, stress, *, draws=20000):
    """Return the P2-9 CSV schemas with only the registered two arms and their verdict."""
    end = _endpoints(evals)
    report = {
        "curve": previous.curves(evals),
        "cost": cost(jobs),
        "determinism": determinism(end, repeats),
        "by_count": by_count(end),
        **stress_tables(stress, end),
        **paired(end, draws),
    }
    return report, verdict(report["intervals"], report["cost"], report["determinism"])
