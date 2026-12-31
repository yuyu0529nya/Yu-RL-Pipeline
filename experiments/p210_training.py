"""Rescore the six P2-10 jobs on CPU and retain anonymous four-answer groups.

p0..p3 are the parsed USER counts in sampled order, or 'invalid' under the same
evidence parser as P2-9. Reward strings encode eight times the score. A flat
group has identical rewards (zero GRPO advantage). Count errors include invalid
answers. Disagreement requires at least two different *valid* counts.
"""

import os
from collections import Counter, defaultdict
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
from pathlib import Path

from experiments import p29_training
from experiments.p27_metrics import totals
from experiments.p27_task import SEEDS, STEPS, N, read
from experiments.p28_counts import predicted
from experiments.p29_train_signal import band, group_signal
from experiments.r2_inputs import make
from experiments.r2_stats import save

ROOT = Path("results/p210")
LOG = Path("long/p210")
OUT = ROOT / "report"
ARMS = ("verl", "yu")
BANDS = ("1", "2", "3", "4+", "all")
WINDOWS = tuple((k + 1, k + 40) for k in range(0, STEPS, 40)) + ((1, STEPS),)


def reader():
    """Bind the P2-9 raw readers to this run without changing their imported globals."""
    spec = spec_from_file_location("experiments._p210_reader", p29_training.__file__)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    module.LOG, module.ROOT, module.OUT = LOG, ROOT, OUT
    return module


def count_signal(actual, predictions, rewards):
    """All fields are additive across groups, including denominators."""
    actual = str(actual)
    predictions = tuple(map(str, predictions))
    assert int(actual) >= 1 and len(predictions) == 4
    assert all(p == "invalid" or str(int(p)) == p for p in predictions)
    scores = list(map(int, rewards))
    c = group_signal(scores)
    # A correct history necessarily has a correct count, but a wrong history
    # may come from the previous call list alone.
    for p, score in zip(predictions, scores):
        if score in (2, 3, 6, 8):
            assert p == actual
    valid = set(predictions) - {"invalid"}
    hits = predictions.count(actual)
    three = predictions.count("3")
    flat = not c["effective"]
    c.update(
        answers=4,
        count_hits=hits,
        invalid=predictions.count("invalid"),
        predicted_three=three,
        mixed_count=int(0 < hits < 4),
        disagree=int(len(valid) >= 2),
        all_wrong=int(not hits),
        all_three=int(three == 4),
        wrong_three=int(three == 4 and not hits),
        flat=int(flat),
        flat_all_wrong=int(flat and not hits),
        flat_all_three=int(flat and three == 4),
        flat_wrong_three=int(flat and three == 4 and not hits),
        flat_no_joint=int(flat and not c["joint_hits"]),
    )
    return c


def positions(steps, labels):
    """Step and slot order is identical to native_steps and yu_steps."""
    orders = {s: make(STEPS, s) for s in SEEDS}
    for r in steps:
        a, s, k = r["arm"], int(r["seed"]), int(r["step"])
        assert a in ARMS and 1 <= k <= STEPS and len(r["rewards"]) == 96
        for slot in range(24):
            pos = (k - 1) * 24 + slot
            idx = pos // N * N + orders[s][pos]
            yield {
                "arm": a,
                "seed": s,
                "step": k,
                "slot": slot,
                "idx": idx,
                "actual": int(labels[idx]),
                "rewards": r["rewards"][4 * slot : 4 * slot + 4],
            }


def audit_run(module, arm, seed, checkpoint, labels):
    """Observe the exact predictions during the existing full-text re-score."""
    answers = []

    def record(text, evidence):
        value = predicted(text, evidence)
        answers.append((evidence["user_turns"], value))
        return value

    manifest = module.sources(arm, seed, checkpoint)
    module.predicted = record
    try:
        tables = module.audit(arm, seed, manifest)
    finally:
        module.predicted = predicted
    assert manifest == module.sources(arm, seed, checkpoint), "Training files changed"
    assert len(answers) == STEPS * 96
    groups = []
    for j, key in enumerate(positions(tables["steps"], labels)):
        batch = answers[4 * j : 4 * j + 4]
        assert all(n == key["actual"] for n, _ in batch)
        values = [p for _, p in batch]
        groups.append(
            {
                **key,
                **{f"p{i}": v for i, v in enumerate(values)},
                **count_signal(key["actual"], values, key["rewards"]),
            }
        )
    tables["train_groups"] = groups
    return tables


def verify_groups(steps, train_counts, labels, groups):
    """Portable CPU check. Inputs may be CSV rows. Labels index the flat mix."""
    assert len(labels) == STEPS * 24
    assert len(steps) == len(ARMS) * len(SEEDS) * STEPS
    seen = {(r["arm"], int(r["seed"]), int(r["step"])) for r in steps}
    assert seen == set(product(ARMS, SEEDS, range(1, STEPS + 1)))
    assert len(groups) == len(steps) * 24
    counts = Counter()
    grouped = defaultdict(Counter)
    for key, row in zip(positions(steps, labels), groups):
        assert all(str(row[k]) == str(v) for k, v in key.items())
        preds = [str(row[f"p{i}"]) for i in range(4)]
        c = count_signal(key["actual"], preds, key["rewards"])
        assert all(int(row[k]) == v for k, v in c.items())
        a, s, j, n = key["arm"], key["seed"], key["step"] - 1, key["actual"]
        for p in preds:
            counts[a, s, 20 * (j // 20 + 1), n, p] += 1
        grouped[a, s, j // 40, band(str(n))].update(c)
    assert len(counts) == len(train_counts)
    for r in train_counts:
        key = (
            r["arm"],
            int(r["seed"]),
            int(r["end"]),
            int(r["actual"]),
            str(r["prediction"]),
        )
        assert counts.pop(key) == int(r["n"]) > 0
    assert not counts
    # Every combination has the same columns even for empty turn bins.
    empty = dict.fromkeys(c, 0)
    result = []
    for a, s, (start, end), b in product(ARMS, (*SEEDS, "all"), WINDOWS, BANDS):
        total = Counter(empty)
        for seed, w, turn in product(
            SEEDS if s == "all" else (s,),
            range((start - 1) // 40, end // 40),
            BANDS[:-1] if b == "all" else (b,),
        ):
            total.update(grouped[a, seed, w, turn])
        if b == "all":
            assert total["groups"] == (end - start + 1) * 24 * (
                len(SEEDS) if s == "all" else 1
            )
        result.append(
            {"arm": a, "seed": s, "start": start, "end": end, "turns": b, **total}
        )
    return result


def main():
    from experiments.p210_plan import JOBS, checkpoint

    assert __debug__
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    assert len(JOBS) == 6 and set(JOBS) == set(product(ARMS, SEEDS))
    source = reader()
    labels = [r["gold"]["evidence"]["user_turns"] for r in read(LOG / "mix.json")]
    tables = defaultdict(list)
    for arm, seed in JOBS:
        run = audit_run(source, arm, seed, checkpoint, labels)
        for key, records in run.items():
            tables[key].extend(records)
        print("Audited", arm, seed, len(run["train_groups"]), "groups", flush=True)
    tables["pooled"] = [
        {"arm": arm, **totals([r for r in tables["steps"] if r["arm"] == arm])}
        for arm in ARMS
    ]
    tables["train_signal"] = verify_groups(
        tables["steps"], tables["train_counts"], labels, tables["train_groups"]
    )
    OUT.mkdir(exist_ok=True, parents=True)
    for key, records in tables.items():
        save(OUT / f"{key}.csv", records)
    print(
        "Verified",
        len(tables["steps"]),
        "steps and",
        len(tables["train_groups"]) * 4,
        "answers",
        flush=True,
    )


if __name__ == "__main__":
    main()
