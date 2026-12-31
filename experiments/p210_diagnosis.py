"""Post-hoc, matched diagnostics. These never select checkpoints or alter the gate.

Compare the same training indices within each framework. The changed slots have
different questions and the unchanged slots are affected by the changed policy.
Holdout comparisons always use the same cases, tasks, seeds and final step.
"""

from collections import Counter, defaultdict
from pathlib import Path

from experiments.p210_history import OUTPUT as PRIOR
from experiments.p210_plan import OUT, PREV, rows
from experiments.p210_training import ARMS, SEEDS
from experiments.r2_stats import save

DEST = Path("results/p210/diagnosis")


def indexed(records, key):
    data = {(r["arm"], int(r["seed"]), int(r[key])): r for r in records}
    assert len(records) == len(data)
    return data


def compare_slots(before, after, mix):
    """Partition every pair once within a time window. Keep common 4+ separate."""
    assert before.keys() == after.keys()
    parts = defaultdict(Counter)
    for key, r in before.items():
        arm, seed, idx = key
        z, m = after[key], mix[idx]
        assert (r["step"], r["slot"]) == (z["step"], z["slot"])
        assert r["actual"] == m["old_turns"] and z["actual"] == m["turns"]
        source = m["mode"]
        if source not in ("project_long", "project_short"):
            assert m["history"] == m["old_history"] and r["actual"] == z["actual"]
            source = "same_4+" if int(z["actual"]) >= 4 else "same_1_3"
        fields = Counter(groups=1)
        for tag, row in (("old", r), ("new", z)):
            for k in (
                "effective",
                "flat_all_wrong",
                "flat_wrong_three",
                "count_hits",
                "mixed_count",
            ):
                fields[f"{tag}_{k}"] = int(row[k])
            fields[f"{tag}_perfect"] = int(row["rewards"] == "8888")
        fields["gained"] = int(r["effective"] == "0" and z["effective"] == "1")
        fields["lost"] = int(r["effective"] == "1" and z["effective"] == "0")
        for start in (1, 161):
            if int(r["step"]) < start:
                continue
            for s in (str(seed), "all"):
                parts[arm, s, start, source].update(fields)
    for (arm, seed, start, source), c in sorted(parts.items()):
        change = c["new_effective"] - c["old_effective"]
        assert change == c["gained"] - c["lost"]
        yield dict(
            arm=arm, seed=seed, start=start, source=source, **c, delta_effective=change
        )


def endpoints(folder):
    return indexed(
        [r for r in rows("eval", folder) if r["arm"] in ARMS and int(r["step"]) == 200],
        "case",
    )


def compare_cases(before, after):
    assert before.keys() == after.keys()
    parts = defaultdict(Counter)
    for key, r in before.items():
        arm, seed, _idx = key
        z = after[key]
        assert (r["task"], r["turns"], r["split"]) == (
            z["task"],
            z["turns"],
            z["split"],
        )
        a, b = r["prediction"] == r["turns"], z["prediction"] == r["turns"]
        c = Counter(
            n=1,
            both=int(a and b),
            gain=int(b and not a),
            loss=int(a and not b),
            old_correct=int(a),
            new_correct=int(b),
            old_three=int(r["prediction"] == "3"),
            new_three=int(z["prediction"] == "3"),
            old_joint=int(r["joint"]),
            new_joint=int(z["joint"]),
            old_call=int(r["call"]),
            new_call=int(z["call"]),
        )
        band = "4+" if int(r["turns"]) >= 4 else r["turns"]
        for group in ("all", band):
            for s in (str(seed), "all"):
                for t in (r["task"], "all"):
                    parts[arm, s, t, group].update(c)
    for (arm, s, t, band), c in sorted(parts.items()):
        assert c["new_correct"] - c["old_correct"] == c["gain"] - c["loss"]
        yield dict(arm=arm, seed=s, task=t, turns=band, **c)


def main():
    assert __debug__
    mix = rows("mix")
    a, b = (indexed(rows("train_groups", folder), "idx") for folder in (PRIOR, OUT))
    assert len(a) == len(b) == 2 * 3 * 4800
    parts = list(compare_slots(a, b, mix))
    old, new = endpoints(PREV), endpoints(OUT)
    assert len(old) == len(new) == 2 * 3 * 770
    counts = list(compare_cases(old, new))
    for arm in ARMS:
        for s in ("all", *map(str, SEEDS)):
            factor = 3 if s == "all" else 1
            full = [
                r for r in parts if (r["arm"], r["seed"], r["start"]) == (arm, s, 1)
            ]
            assert sum(r["groups"] for r in full) == factor * 4800
            for src, expected in (
                ("project_long", 211),
                ("project_short", 422),
                ("same_4+", 369),
            ):
                assert (
                    sum(r["groups"] for r in full if r["source"] == src)
                    == expected * factor
                )
            assert (
                sum(
                    r["n"]
                    for r in counts
                    if (r["arm"], r["seed"], r["task"], r["turns"])
                    == (arm, s, "all", "4+")
                )
                == 66 * factor
            )
    DEST.mkdir(exist_ok=True, parents=True)
    save(DEST / "slots.csv", parts)
    save(DEST / "holdout.csv", counts)
    print(
        "Compared", len(a), "groups and", len(old), "holdout predictions across rounds"
    )


if __name__ == "__main__":
    main()
