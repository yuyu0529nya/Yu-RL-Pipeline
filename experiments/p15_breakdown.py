"""Descriptive subgroups for the locked evaluation. No new model selection."""

import json
from pathlib import Path
from statistics import mean

from experiments.p1_air import DATA
from experiments.p15_air import PLAN, TEST
from experiments.p15_prefix import endpoints
from experiments.p15_stats import OUT, SEEDS, digest
from experiments.p15_verify import groups, read
from experiments.r2_quality import paired_interval, read_scores
from experiments.r2_stats import save


def routes():
    plan = json.loads(PLAN.read_text())
    db = DATA / "db.json"
    for file in (db, TEST):
        assert digest(file) == plan["sha256"][file.name]
    reservations = json.loads(db.read_text())["reservations"]
    cases = json.loads(TEST.read_text())
    result = []
    for case in cases:
        if case["kind"] != "route":
            continue
        r = reservations[case["rid"]]
        result.append(
            {
                "id": case["id"],
                "via": int(r["flights"][0]["destination"] != r["destination"]),
            }
        )
    assert len(result) == plan["per_kind"]
    save(OUT / "routes.csv", result)


def prefix_flips():
    labels = [r[0] for r in json.loads(Path("results/p0/tasks.json").read_text())[192:]]
    raw = read_scores("greedy", 616, endpoints, OUT)
    scores = {a: [v[0] for v in vals[192:]] for (a, step), vals in raw.items()}

    def matrix(label):
        return [scores[f"{label}_{s}"] for s in SEEDS]

    candidate = matrix("post_det")
    pairs = []
    for label in ("det", "post_initial", "post_base", "post_tuned"):
        reference = matrix(label)
        diffs = [
            y - x
            for xs, ys in zip(reference, candidate, strict=True)
            for x, y in zip(xs, ys, strict=True)
        ]
        assert len(diffs) == 1272
        pairs.append(
            {
                "reference": label,
                "candidate": "post_det",
                "won": diffs.count(1),
                "lost": diffs.count(-1),
                **paired_interval(reference, candidate, labels),
            }
        )
    save(OUT / "prefix_flips.csv", pairs)


def breakdown():
    via = {r["id"] for r in read("routes") if int(r["via"])}
    traces = groups(read("episodes"), "name")
    hits = {r["arm"]: int(r["hits"]) for r in read("prefix")}
    nll = {r["arm"]: float(r["nll"]) for r in read("nll")}
    result = []
    for summary in read("eval_summary"):
        label = summary["arm"]
        names = ["initial"] if label == "initial" else [f"{label}_{s}" for s in SEEDS]
        episodes = [r for name in names for r in traces[name]]
        transit = [r for r in episodes if r["id"] in via]
        direct = [r for r in episodes if r["kind"] == "route" and r["id"] not in via]
        assert len(transit) == len(names) * len(via)
        assert len(direct) + len(transit) == 24 * len(names)
        attempts = [r for r in episodes if r["kind"] != "route" and int(r["lookup"])]
        result.append(
            {
                "arm": label,
                "hits": summary["hits"],
                "trials": summary["n"],
                "multiturn_pct": summary["pct"],
                "training_gpu_h": summary["train_h"],
                "eval_gpu_h": summary["eval_h"],
                "prefix_hits": sum(hits[name] for name in names),
                "prefix_n": 424 * len(names),
                "prefix_pct": 100 * mean(hits[name] for name in names) / 424,
                "prefix_nll": mean(nll[name] for name in names),
                "transit_hits": sum(int(r["success"]) for r in transit),
                "transit_n": len(transit),
                "wrong_hop": sum(int(r["wrong_hop"]) for r in transit),
                "direct_hits": sum(int(r["success"]) for r in direct),
                "direct_n": len(direct),
                "proposals": len(attempts),
                "early": sum(int(r["early"]) for r in attempts),
                "refusal_preserved": summary["decline"],
                "decline_n": 24 * len(names),
            }
        )
        assert int(summary["early"]) == result[-1]["early"]
    save(OUT / "comparison.csv", result)


if __name__ == "__main__":
    if not (OUT / "routes.csv").exists():
        routes()
    breakdown()
    prefix_flips()
