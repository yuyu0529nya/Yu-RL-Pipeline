"""Audit portable training tables and the separately captured main-run aggregates.

The recorded bootstrap bounds and exact-match counts are inputs to this audit.
The full per-case p29_verify path independently recomputes those statistics.
"""

import csv
import math

from experiments.p23_plan import sha
from experiments.p26_verify import match
from experiments.p27_task import SEEDS, read
from experiments.p29_breakdown import estimates
from experiments.p29_eval import OUT
from experiments.p29_export import rows
from experiments.p29_metrics import cost, verdict
from experiments.p29_verify import sources, training

SUMMARY = OUT.parent / "primary"


def snapshot(key):
    with (SUMMARY / f"{key}.csv").open() as f:
        return list(csv.DictReader(f))


def compare(expected, actual):
    assert len(expected) == len(actual)
    for x, y in zip(expected, actual):
        match(x, y)


def main():
    assert __debug__
    cases, mix, _ = sources()
    jobs = training(cases, mix)
    compare(list(estimates(jobs)), snapshot("full_jobs"))
    costs = [r for r in cost(jobs) if r["reference"] == "verl"]
    compare(costs, snapshot("cost"))
    intervals = snapshot("intervals")
    seeds = snapshot("by_seed")
    cold = snapshot("cold")
    curve = snapshot("curve")
    assert len(seeds) == 9 and len(intervals) == 3 and len(curve) == 14
    for r in intervals:
        key = r["metric"]
        sub = [t for t in seeds if t["metric"] == key]
        assert {int(t["seed"]) for t in sub} == set(SEEDS)
        h = sum(int(t["verl"]) for t in sub)
        y = sum(int(t["yu"]) for t in sub)
        assert sum(int(t["n"]) for t in sub) == int(r["n"]) == 2310
        assert h == int(r["ref_hits"]) == int(r["both"]) + int(r["loss"])
        assert y == int(r["yu_hits"]) == int(r["both"]) + int(r["gain"])
        assert h + int(r["gain"]) + int(r["neither"]) == 2310
        assert math.isclose(float(r["pp"]), 100 * (y - h) / 2310)
        for a, n in (("yu", y), ("verl", h)):
            z = next(t for t in curve if t["arm"] == a and t["step"] == "200")
            assert math.isclose(float(z[key]), n / 2310)
    decision = verdict(intervals, costs, cold)
    assert decision == read(SUMMARY / "verdict.json")
    print("Verified 15 training runs and main summary arithmetic.", decision)
    if (OUT / "intervals.csv").exists():
        for src, field in [
            ("intervals", "metric"),
            ("curve", "step"),
            ("stress_summary", "arm"),
            ("determinism", "arm"),
        ]:
            ref = rows(src)
            for r in snapshot(
                {"stress_summary": "paired_counts", "determinism": "cold"}.get(src, src)
            ):
                x = next(
                    t
                    for t in ref
                    if t[field] == r[field]
                    and t.get("reference", "verl") == "verl"
                    and t.get("split", "all") == "all"
                    and t.get("seed", "all") == "all"
                    and t.get("arm") == r.get("arm")
                )
                for k, v in r.items():
                    if str(x[k]) != v:
                        assert math.isclose(float(x[k]), float(v)), (src, k, v, x[k])
        assert decision == read(OUT / "verdict.json")
        print("Full per-case export matches captured summary.")
    if (SUMMARY / "checks.sha256").exists():
        for item in (SUMMARY / "checks.sha256").read_text().splitlines():
            h, f = item.split()
            assert sha(SUMMARY / f) == h


if __name__ == "__main__":
    main()
