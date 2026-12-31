"""Descriptive error analysis, independent of the locked P2-10 quality test.

Look at observed training samples only. For flat groups, compare exact and
distance-based count feedback on those same four answers. No resampling,
counterfactual parameter updates, or revised model scores are used.
"""

from collections import Counter, defaultdict

from experiments.p29_train_signal import band
from experiments.p210_diagnosis import DEST, PRIOR, endpoints
from experiments.p210_plan import OUT, rows
from experiments.p210_training import ARMS
from experiments.r2_stats import save


def feedback(r):
    """Different distances imply different 1/(1+error) bonuses. Invalid = 0 bonus."""
    preds = [r[f"p{i}"] for i in range(4)]
    distances = [
        None if p == "invalid" else abs(int(p) - int(r["actual"])) for p in preds
    ]
    flat = len(set(r["rewards"])) == 1
    assert int(r["flat"]) == flat
    wrong = flat and 0 not in distances
    assert wrong == int(r["flat_all_wrong"])
    return Counter(
        groups=1,
        flat=int(flat),
        flat_perfect=int(r["rewards"] == "8888"),
        flat_wrong=int(wrong),
        flat_wrong_unanimous=int(wrong and len(set(preds)) == 1),
        flat_wrong_two=int(wrong and preds == ["2"] * 4),
        flat_wrong_three=int(wrong and preds == ["3"] * 4),
        flat_wrong_distance_varies=int(wrong and len(set(distances)) > 1),
        flat_distance_varies=int(flat and len(set(distances)) > 1),
        flat_exact_varies=int(flat and 0 in distances and distances.count(0) < 4),
    )


def flat_tables(records, stage):
    totals = defaultdict(Counter)
    for r in records:
        c = feedback(r)
        for k in (1, 161):
            if int(r["step"]) < k:
                continue
            for b in ("all", band(r["actual"])):
                totals[r["arm"], k, b].update(c)
    for (a, k, b), c in sorted(totals.items()):
        if b == "all":
            assert c["groups"] == (201 - k) * 24 * 3
        assert (
            c["flat_wrong_unanimous"] + c["flat_wrong_distance_varies"]
            <= c["flat_wrong"]
        )
        yield dict(stage=stage, arm=a, start=k, turns=b, **c)


def outcome(r):
    """Disjoint categories. A count-only miss must pass every other check."""
    if int(r["joint"]):
        return "success"
    if int(r["call"]) and int(r["format"]) and r["history_check"] == "turns":
        return "count_only"
    if int(r["call"]) and int(r["format"]) and r["history_check"] == "calls":
        return "list_only"
    if int(r["facts"]) and int(r["format"]) and not int(r["call"]):
        return "next_only"
    if int(r["facts"]) and int(r["call"]) and not int(r["format"]):
        return "format_only"
    return "multiple_or_invalid"


def errors(end):
    groups = defaultdict(Counter)
    for (a, s, i), v in end.items():
        if a != "verl":
            continue
        u = end["yu", s, i]
        assert (v["task"], v["turns"]) == (u["task"], u["turns"])
        for b in ("all", band(v["turns"])):
            groups[b, outcome(v), outcome(u)][s] += 1
    assert sum(sum(c.values()) for (b, _, _), c in groups.items() if b == "all") == 2310
    for (b, v, u), c in sorted(groups.items()):
        yield {"turns": b, "verl": v, "yu": u, "n": sum(c.values())}


def main():
    assert __debug__
    flat = []
    for d, key in [(PRIOR, "p29"), (OUT, "p210")]:
        flat.extend(flat_tables(rows("train_groups", d), key))
    end = endpoints(OUT)
    assert len(end) == len(ARMS) * 2310
    table = list(errors(end))
    DEST.mkdir(exist_ok=True, parents=True)
    save(DEST / "feedback.csv", flat)
    save(DEST / "outcomes.csv", table)
    for a in ARMS:
        print(a, Counter(outcome(r) for r in end.values() if r["arm"] == a))
    for r in table:
        if r["turns"] == "all" and (r["verl"] == "success") != (r["yu"] == "success"):
            print(r)


if __name__ == "__main__":
    main()
