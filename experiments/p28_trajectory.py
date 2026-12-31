"""Trace the loss of common samples after separate updates, without exporting text."""

import json
from itertools import chain, combinations

from experiments.p26_stats import group
from experiments.p27_task import SEEDS, STEPS, tokenizer
from experiments.p28_bias import common
from experiments.p28_data import OUT, ROOT
from experiments.r2_inputs import make
from experiments.r2_stats import save


def matching(a, b):
    assert len(a) == len(b) == 96
    flags = []
    for i in range(0, 96, 4):
        x, y = a[i : i + 4], b[i : i + 4]
        flags.append((len(set(x)) > 1, len(set(y)) > 1))
    return {
        "same_reward": sum(x == y for x, y in zip(a, b)),
        "both_mixed": flags.count((True, True)),
        "verl_only": flags.count((True, False)),
        "yu_only": flags.count((False, True)),
        "both_constant": flags.count((False, False)),
    }


def paired_steps(steps):
    lookup = {(x["seed"], int(x["step"]), x["arm"]): x["rewards"] for x in steps}
    for s in SEEDS:
        for k in range(1, STEPS + 1):
            a, b = (lookup[str(s), k, arm] for arm in ("verl", "yu"))
            yield {"seed": s, "step": k, **matching(a, b)}


def overlap(steps):
    """Control for seed drift. Each run sees each training case once per epoch."""
    orders = {s: make(STEPS, s) for s in SEEDS}
    jobs = group(steps, "arm", "seed")
    assert len(jobs) == 2 * len(SEEDS)
    result = []
    for epoch in range(25):
        mixed = {}
        for job in sorted(jobs):
            indices = orders[int(job[1])][epoch * 192 : (epoch + 1) * 192]
            assert sorted(indices) == list(range(192))
            rewards = "".join(
                r["rewards"] for r in jobs[job][epoch * 8 : (epoch + 1) * 8]
            )
            assert len(rewards) == 192 * 4
            mixed[job] = {
                idx
                for i, idx in enumerate(indices)
                if len(set(rewards[i * 4 : i * 4 + 4])) > 1
            }
        for (a, s), (b, t) in combinations(mixed, 2):
            x, y = mixed[a, s], mixed[b, t]
            result.append(
                {
                    "epoch": epoch + 1,
                    "a": a,
                    "seed_a": s,
                    "b": b,
                    "seed_b": t,
                    "comparison": a if a == b else "paired" if s == t else "unpaired",
                    "intersection": len(x & y),
                    "union": len(x | y),
                }
            )
    return result


def training_texts(t):
    for s in SEEDS:
        seq = make(STEPS, s)
        n = ROOT / f"verl_{s}" / "scores.jsonl"
        y = ROOT / f"yu_{s}" / "steps.jsonl"
        with n.open() as base, y.open() as fast:
            for step, record in zip(range(STEPS), fast, strict=True):
                obj = json.loads(record)
                assert obj["step"] == step + 1
                samples = obj["samples"]
                assert [v[0] for v in samples] == seq[24 * step : 24 * (step + 1)]
                texts = t.batch_decode(
                    list(chain.from_iterable(v[2] for v in samples)),
                    skip_special_tokens=True,
                )
                assert len(texts) == 96
                matched = prefix = history = 0
                for j, text in enumerate(texts):
                    slot, _, ref = json.loads(next(base))
                    assert slot == step * 24 + j // 4
                    matched += int(text == ref)
                    prefix += common(text, ref)
                    history += int(
                        text.strip().partition("\n")[0]
                        == ref.strip().partition("\n")[0]
                    )
                yield {
                    "seed": s,
                    "step": step + 1,
                    "equal": matched,
                    "prefix_chars": prefix,
                    "same_first_line": history,
                }
            assert not base.read().strip()


def summarize(trajectory):
    windows = []
    for k in range(1, 201):
        if k not in (1, 2, 3, 20) and k % 20:
            continue
        start = k if k <= 3 else 4 if k == 20 else k - 19
        b = [r for r in trajectory if start <= int(r["step"]) <= k]
        assert len(b) == len(SEEDS) * (k - start + 1)
        stats = {
            key: sum(int(r[key]) for r in b)
            for key in b[0]
            if key not in ("seed", "step")
        }
        windows.append(
            {
                "start": start,
                "end": k,
                "answers": 96 * len(b),
                "groups": 24 * len(b),
                **stats,
            }
        )
    return windows


def audit_trajectory(steps, trajectory, first):
    from experiments.p26_verify import match

    initial = group(first, "seed")
    expected_rows = list(paired_steps(steps))
    assert len(trajectory) == len(expected_rows)
    for r, expected in zip(trajectory, expected_rows):
        match(expected, r)
        assert 0 <= int(r["equal"]) <= int(r["same_first_line"]) <= 96
        assert int(r["equal"]) <= int(r["same_reward"]) <= 96
        if int(r["step"]) == 1:
            b = initial[r["seed"],]
            assert int(r["equal"]) == sum(int(z["equal"]) for z in b)
            assert int(r["prefix_chars"]) == sum(int(z["prefix_chars"]) for z in b)


if __name__ == "__main__":
    from experiments.p28_verify import rows

    assert __debug__
    steps = rows("steps")
    table = []
    for scores, texts in zip(
        paired_steps(steps), training_texts(tokenizer()), strict=True
    ):
        assert (scores["seed"], scores["step"]) == (texts["seed"], texts["step"])
        table.append({**scores, **texts})
    save(OUT / "trajectory.csv", table)
    audit_trajectory(steps, rows("trajectory"), rows("initial_draws"))
    save(OUT / "trajectory_windows.csv", summarize(table))
    save(OUT / "overlap.csv", overlap(steps))
    print("Aligned", len(table) * 96, "pairs.")
