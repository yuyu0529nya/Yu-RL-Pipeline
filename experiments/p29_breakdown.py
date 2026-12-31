"""Descriptive checks on the locked endpoint. None of these change the verdict."""

from collections import Counter

from experiments.p26_stats import group, paired_eval
from experiments.p27_task import SEEDS, STEPS
from experiments.p29_eval import OUT
from experiments.p29_export import rows
from experiments.p29_metrics import ARMS, PRIMARY
from experiments.r2_stats import save


def by_count(data):
    groups = []
    for (arm,), b in group(data, "arm").items():
        counter = group(b, "turns")
        for turn in ("all", "1", "2", "3", "4+"):
            z = (
                b
                if turn == "all"
                else [r for r in b if int(r["turns"]) >= 4]
                if turn == "4+"
                else counter[turn,]
            )
            got = Counter(r["prediction"] for r in z)
            groups.append(
                {
                    "arm": arm,
                    "turns": turn,
                    "n": len(z),
                    "joint": sum(int(r["joint"]) for r in z),
                    "call": sum(int(r["call"]) for r in z),
                    "correct": sum(r["turns"] == r["prediction"] for r in z),
                    "one": got["1"],
                    "two": got["2"],
                    "three": got["3"],
                    "invalid": got["invalid"],
                    "other": sum(
                        v for k, v in got.items() if k not in ("1", "2", "3", "invalid")
                    ),
                }
            )
    return groups


def paired_checks(end, prior):
    # Compare only settings with identical data and LR to the current native actor.
    for comp, base, new in [
        (
            "stock_vs_verl",
            [t for t in end if t["arm"] == "verl"],
            [t for t in end if t["arm"] == "stock"],
        ),
        (
            "prior_yu_vs_verl",
            [t for t in prior if t["arm"] == "verl"],
            [t for t in prior if t["arm"] == "yu"],
        ),
        (
            "yu_vs_prior_yu",
            [t for t in prior if t["arm"] == "yu"],
            [t for t in end if t["arm"] == "yu"],
        ),
        (
            "verl_vs_prior_verl",
            [t for t in prior if t["arm"] == "verl"],
            [t for t in end if t["arm"] == "verl"],
        ),
    ]:
        assert len(base) == len(new) == 2310
        for metric in ("joint", "call", "count"):
            pairs = [
                dict(
                    r,
                    arm=role,
                    hit=(r["turns"] == r["prediction"])
                    if metric == "count"
                    else r[metric],
                )
                for items, role in ((base, "verl"), (new, "yu"))
                for r in items
            ]
            summary, _ = paired_eval(pairs)
            yield {"comparison": comp, "metric": metric, **summary}


def omit_one(end):
    b = [t for t in end if t["arm"] in PRIMARY]
    for key in ("seed", "task"):
        for name, part in sorted(group(b, key).items()):
            g = [r for r in b if r[key] != name[0]]
            assert len(g) + len(part) == 4620
            for metric in ("joint", "call", "count"):
                a, y = [
                    sum(
                        int(t["turns"] == t["prediction"])
                        if metric == "count"
                        else int(t[metric])
                        for t in g
                        if t["arm"] == arm
                    )
                    for arm in PRIMARY
                ]
                yield {
                    "omit": key,
                    "id": name[0],
                    "metric": metric,
                    "n": len(g) // 2,
                    "verl": a,
                    "yu": y,
                    "pp": 200 * (y - a) / len(g),
                }


def estimates(jobs):
    for a in ARMS:
        b = [t for t in jobs if t["arm"] == a]
        assert len(b) == len(SEEDS)
        seconds = sum(float(r["monitor_s"]) for r in b)
        yield {
            "arm": a,
            "gpu_h": seconds / 600,
            "peak_gib": max(float(r["peak_gib"]) for r in b),
            "mean_busy": sum(float(r["monitor_s"]) * float(r["job_busy"]) for r in b)
            / seconds,
            "job_tok_s": sum(int(t["tokens"]) for t in b) / seconds,
        }


def grouped():
    end = [t for t in rows("eval") if int(t["step"]) == STEPS]
    prior = rows("prior")
    return {
        "by_count": by_count(end),
        "prior_counts": by_count(prior),
        "secondary": list(paired_checks(end, prior)),
        "sensitivity": list(omit_one(end)),
        "full_jobs": list(estimates(rows("training"))),
    }


if __name__ == "__main__":
    for name, table in grouped().items():
        save(OUT / f"{name}.csv", table)
