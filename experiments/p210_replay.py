"""Post-hoc P2-9 replay of the original slots selected for P2-10 replacement.

Only seed 271000 informs selection. The other seeds provide observations of
the original groups. This does not measure any effect of retraining.
"""

import csv
from collections import Counter

from experiments.p27_task import SEEDS, STEPS, N, digest
from experiments.p210_data import OUT, PREV
from experiments.r2_inputs import make
from experiments.r2_stats import save

ARMS = ("verl", "yu")
SELECTOR, *HELD = SEEDS
GROUPS = 24
EPOCHS = STEPS * GROUPS // N


def _index(rows):
    indexed = {(int(r["epoch"]) - 1, int(r["case"])): r for r in rows}
    assert len(indexed) == len(rows) == EPOCHS * N
    assert all(0 <= e < EPOCHS and 0 <= i < N for e, i in indexed)
    return indexed


def _scores(steps):
    """Restore (zero-based epoch, canonical case) from each seed's batch order."""
    orders = {s: make(STEPS, s) for s in SEEDS}
    scores = {(a, s): {} for a in ARMS for s in SEEDS}
    for row in steps:
        if row["arm"] not in ARMS:
            continue
        seed = int(row["seed"])
        step = int(row["step"]) - 1
        vals = row["rewards"]
        assert seed in SEEDS and 0 <= step < STEPS
        assert len(vals) == 4 * GROUPS and set(vals) <= set("01234568")
        block = scores[row["arm"], seed]
        for slot in range(GROUPS):
            pos = step * GROUPS + slot
            key = pos // N, orders[seed][pos]
            assert key not in block
            block[key] = vals[4 * slot : 4 * slot + 4]
    assert all(len(block) == EPOCHS * N for block in scores.values())
    return scores


def _plans(old, scores):
    """Match the number of replacements per epoch, including empty epochs."""
    seen = Counter()
    selected, repeat = [], []
    for epoch in range(EPOCHS):
        keys = [(epoch, i) for i in range(N)]
        histories = [old[k]["history"] for k in keys]
        assert len(set(histories)) == N
        ranked = [
            k
            for k in keys
            if int(old[k]["turns"]) == 2
            and old[k]["mode"] != "split"
            and seen[old[k]["history"]]
        ]
        ranked.sort(
            key=lambda k, e=epoch: (
                -seen[old[k]["history"]],
                digest(f"p210/{e}/" + old[k]["history"]),
            )
        )
        chosen = [
            k for k in ranked if all(scores[a, SELECTOR][k] == "8888" for a in ARMS)
        ][:10]
        selected.extend(chosen)
        repeat.extend(ranked[: len(chosen)])
        seen.update(histories)
    return {"selected": selected, "repeat": repeat}


def replay(old_mix, steps, new_mix):
    """Report equal-budget P2-9 outcomes. Pass None for a dry run before export."""
    if not __debug__:
        raise RuntimeError("Replay requires Python assertions enabled")
    old = _index(old_mix)
    scores = _scores(steps)
    plans = _plans(old, scores)
    if new_mix is not None:
        new = _index(new_mix)
        actual = {k for k, r in new.items() if r["mode"] == "project_long"}
        assert actual == set(plans["selected"]), "project_long slots differ from replay"
        for k, r in new.items():
            if "old_history" in r:
                assert r["old_history"] == old[k]["history"]
    result = []
    for plan, keys in plans.items():
        for arm in (*ARMS, "all"):
            for seed in (*HELD, "all"):
                values = [
                    scores[a, s][k]
                    for a in ARMS
                    if arm in (a, "all")
                    for s in HELD
                    if seed in (s, "all")
                    for k in keys
                ]
                n = len(values)
                perfect = values.count("8888")
                flat = sum(len(set(v)) == 1 for v in values)
                counts = {
                    "perfect": perfect,
                    "flat": flat,
                    "other_flat": flat - perfect,
                    "mixed": n - flat,
                }
                result.append(
                    {
                        "plan": plan,
                        "arm": arm,
                        "seed": str(seed),
                        "n": n,
                        **counts,
                        **{f"{k}_rate": v / n if n else "" for k, v in counts.items()},
                    }
                )
    return result


def _read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    table = replay(
        _read(PREV / "mix.csv"), _read(PREV / "steps.csv"), _read(OUT / "mix.csv")
    )
    save(OUT / "replay.csv", table)
