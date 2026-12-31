"""Aligned text and reward agreement, computed without exporting any completions."""

import json
import os
import sys

from experiments.p210_plan import LOG, ROOT, SEEDS, STEPS, read, rows
from experiments.r2_stats import save

DEST = ROOT / "diagnosis"


def measure():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from experiments.p27_task import reward, tokenizer

    t = tokenizer()
    for seed in SEEDS:
        order = read(LOG / f"{seed}.order")
        for arm in ("verl", "yu"):
            assert (LOG / f"{arm}_{seed}.exit").read_text().strip() == "0"
        with (
            (ROOT / f"yu_{seed}/steps.jsonl").open() as y,
            (ROOT / f"verl_{seed}/scores.jsonl").open() as v,
        ):
            for j in range(STEPS):
                r = json.loads(next(y))
                assert r["step"] == j + 1 and len(r["samples"]) == 24
                equal, scores = 0, 0
                for slot, (idx, hs, ys, _) in enumerate(r["samples"]):
                    assert len(hs) == len(ys) == 4 and idx == order[24 * j + slot]
                    for h, tokens in zip(hs, ys):
                        position, log, text = json.loads(next(v))
                        assert position == 24 * j + slot
                        same = text == t.decode(tokens, skip_special_tokens=True)
                        assert not same or h == reward(log)
                        equal += same
                        scores += h == reward(log)
                yield {
                    "seed": seed,
                    "step": j + 1,
                    "n": 96,
                    "same_text": equal,
                    "same_reward": scores,
                }
            assert next(y, None) is None and next(v, None) is None


def verify():
    samples = rows("overlap", DEST)
    steps = {
        (int(r["seed"]), int(r["step"]), r["arm"]): r["rewards"] for r in rows("steps")
    }
    assert len(samples) == 3 * STEPS and len(steps) == 2 * len(samples)
    for pos, r in enumerate(samples):
        seed, k = SEEDS[pos // STEPS], 1 + pos % STEPS
        assert (int(r["seed"]), int(r["step"])) == (seed, k)
        v, y = (steps[seed, k, a] for a in ("verl", "yu"))
        assert len(v) == len(y) == int(r["n"]) == 96
        assert (
            0
            <= int(r["same_text"])
            <= int(r["same_reward"])
            == sum(x == z for x, z in zip(v, y))
        )
    for lo, hi in [(1, 1), (2, 2), (2, STEPS)]:
        subset = [r for r in samples if lo <= int(r["step"]) <= hi]
        print(
            lo,
            hi,
            {
                k: sum(int(r[k]) for r in subset)
                for k in ("n", "same_text", "same_reward")
            },
        )


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] in ([], ["raw"])
    if sys.argv[1:]:
        result = list(measure())
        DEST.mkdir(parents=True, exist_ok=True)
        save(DEST / "overlap.csv", result)
        print("Aligned", len(result) * 96, "online answers")
    else:
        verify()
