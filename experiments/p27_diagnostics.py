"""Post-hoc decomposition of zero advantage and checkpoint wall times."""

import json
from collections import Counter

from experiments.p26_stats import group
from experiments.p27_metrics import costs
from experiments.p27_task import STEPS, N
from experiments.r2_inputs import make


def evidence_error(text, gold):
    raw = text.lstrip().removeprefix("EVIDENCE:").lstrip().partition("\n")[0]
    if not raw.startswith("{"):
        return "invalid"
    try:
        observed = json.loads(raw.strip().strip("`").strip())
    except (ValueError, RecursionError):
        return "invalid"
    if not isinstance(observed, dict) or observed.keys() != gold.keys():
        return "invalid"
    turns = observed["user_turns"]
    wrong_turns = type(turns) is not int or turns != gold["user_turns"]
    wrong_calls = observed["prior_calls"] != gold["prior_calls"]
    if wrong_turns:
        return "both" if wrong_calls else "turns"
    return "calls" if wrong_calls else "ok"


def sampling(steps):
    report = []
    coverage = []
    for (a, s), block in group(steps, "arm", "seed").items():
        order = make(STEPS, int(s))
        hits = [Counter() for _ in range(N)]
        for i in range(0, STEPS, 20):
            counts = Counter()
            for step in block[i : i + 20]:
                for j in range(24):
                    case = order[(int(step["step"]) - 1) * 24 + j]
                    for trace in ["rewards", "calls", "strict"]:
                        vals = step[trace][4 * j : 4 * j + 4]
                        status = (
                            "mixed"
                            if len(set(vals)) > 1
                            else "all"
                            if vals[0] == ("8" if trace == "rewards" else "1")
                            else "none"
                            if vals[0] == "0"
                            else "partial"
                        )
                        counts[trace + "_" + status] += 1
                        hits[case][trace + "_" + status] += 1
            assert sum(counts.values()) == 3 * 20 * 24
            report.append(
                {
                    "arm": a,
                    "seed": s,
                    "end": i + 20,
                    **{
                        key + "_" + part: counts[key + "_" + part]
                        for key in ["rewards", "calls", "strict"]
                        for part in ["mixed", "all", "none", "partial"]
                        if part != "partial" or key == "rewards"
                    },
                }
            )
        for j, c in enumerate(hits):
            assert sum(c.values()) == 75
            coverage.append(
                {
                    "arm": a,
                    "seed": s,
                    "case": j,
                    **{
                        k: c[k]
                        for k in (
                            "rewards_mixed",
                            "calls_mixed",
                            "strict_mixed",
                            "strict_all",
                            "strict_none",
                        )
                    },
                }
            )
    return report, coverage


def measured_costs(gates, snaps):
    times = {
        (r["arm"], str(r["seed"]), str(r["step"])): float(r["job_h_at_save"])
        for r in snaps
    }
    events = []
    for r in gates:
        value = ""
        if r["step"]:
            value = times[r["arm"], str(r["seed"]), str(r["step"])]
            assert value >= float(r["gpu_h"]) - 0.01
        events.append({**r, "gpu_h": value})
    return costs(events)


def near_final(curve):
    """Descriptive only. Both arms must twice approach the paired native endpoint."""
    from experiments.p27_metrics import confirmed
    from experiments.p27_task import CHECKS, SEEDS

    points = {(r["arm"], int(r["seed"]), int(r["step"])): r for r in curve}
    rows = []
    for seed in SEEDS:
        target = points["verl", seed, STEPS]
        for arm in ("verl", "yu"):
            path = [points[arm, seed, k] for k in CHECKS]
            # confirmed() already enforces the -2 pp call floor and the length check.
            k = confirmed(target, path, -2)
            rows.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "joint_floor": float(target["joint"]) - 0.02,
                    "call_floor": float(target["call"]) - 0.02,
                    "step": k or "",
                    **{
                        v: points[arm, seed, k][v] if k else ""
                        for v in ("gpu_h", "joint", "call")
                    },
                }
            )
    return rows


def endpoint(rows, cases):
    """Count paired gains and losses within each task and tool class."""
    pairs = group([r for r in rows if int(r["step"]) == STEPS], "case", "seed")
    blocks = {}
    for (case, _), part in pairs.items():
        assert len(part) == 2
        v, y = [next(t for t in part if t["arm"] == a) for a in ("verl", "yu")]
        for field in ("task", "target"):
            key = cases[int(case)][field]
            for metric in ("joint", "call"):
                counts = blocks.setdefault((field, key, metric), Counter())
                counts[int(v[metric]), int(y[metric])] += 1
    return [
        {
            "dimension": field,
            "key": key,
            "metric": metric,
            "n": sum(c.values()),
            "both": c[1, 1],
            "gain": c[0, 1],
            "loss": c[1, 0],
            "neither": c[0, 0],
        }
        for (field, key, metric), c in sorted(blocks.items())
    ]


def history_by_task(rows):
    """Disjoint evidence errors at the endpoint, one line per seed, task, and arm."""
    out = []
    final = [r for r in rows if int(r["step"]) == STEPS]
    for (seed, task, arm), batch in sorted(
        group(final, "seed", "task", "arm").items(),
        key=lambda item: (int(item[0][0]), int(item[0][1]), item[0][2]),
    ):
        counts = Counter(r["history_check"] for r in batch)
        tags = ("ok", "turns", "calls", "both", "invalid")
        assert sum(counts[key] for key in tags) == len(batch)
        assert counts["ok"] == sum(int(r["facts"]) for r in batch)
        out.append(
            {
                "seed": seed,
                "task": task,
                "arm": arm,
                "n": len(batch),
                **{tag: counts[tag] for tag in tags},
                "exact_call": sum(int(r["call"]) for r in batch),
                "joint": sum(int(r["joint"]) for r in batch),
            }
        )
    return out


def absolute_targets(curve):
    """Post-hoc scan. Keep failures and report costs only for complete pairs."""
    from experiments.p27_metrics import confirmed
    from experiments.p27_task import CHECKS, SEEDS

    points = {(r["arm"], int(r["seed"]), int(r["step"])): r for r in curve}
    init = points["initial", 0, 0]
    rows = []
    for threshold in range(10, 86, 5):
        all_hours = []
        paired = []
        for seed in SEEDS:
            pair = {"joint_pct": threshold, "seed": seed}
            for arm in ("verl", "yu"):
                path = [points[arm, seed, k] for k in CHECKS]
                k = confirmed(init, path, threshold - 100 * float(init["joint"]))
                pair[arm + "_step"] = k or ""
                for m in ("gpu_h", "joint", "call"):
                    pair[arm + "_" + m] = points[arm, seed, k][m] if k else ""
            if pair["verl_step"] and pair["yu_step"]:
                all_hours.append((float(pair["verl_gpu_h"]), float(pair["yu_gpu_h"])))
                pair.update(
                    saved_h=all_hours[-1][0] - all_hours[-1][1],
                    saving=1 - all_hours[-1][1] / all_hours[-1][0],
                )
            else:
                pair.update(saved_h="", saving="")
            paired.append(pair)
        rows.extend(paired)
        if len(all_hours) == len(SEEDS):
            v, y = map(sum, zip(*all_hours))
            rows.append(
                {
                    **dict.fromkeys(paired[0], ""),
                    "joint_pct": threshold,
                    "seed": "all",
                    "verl_gpu_h": v,
                    "yu_gpu_h": y,
                    "saved_h": v - y,
                    "saving": 1 - y / v,
                }
            )
    return rows
