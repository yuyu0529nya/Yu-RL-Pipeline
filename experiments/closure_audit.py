"""Counterfactual length and reward audit of saved trajectories. No new decoding."""

import csv
import json
import os
import sys
from pathlib import Path

from experiments.tool_calls import END, score


def reward(text, gold):
    head, sep, _ = text.partition(END)
    return score(head + sep, gold)[-1]


def audit(step, bank, tok, stop):
    stats = dict.fromkeys(
        (
            "answers",
            "closed",
            "tokens",
            "suffix",
            "mixed",
            "mixed_tokens",
            "mixed_suffix",
            "mixed_cap",
            "mixed_cap_cut",
            "cap",
            "cap_cut",
            "longest",
            "longest_cut",
            "reward_flips",
            "hits",
        ),
        0,
    )
    for idx, scores, ys, _ in step["samples"]:
        assert len(ys) == len(scores) == 4
        mixed = 0 < sum(scores) < 4
        stats["mixed"] += mixed
        sizes = []
        gold = bank[idx]["gold"]
        for y, hit in zip(ys, scores):
            size = y.index(stop) + 1 if stop in y else len(y)
            sizes.append(size)
            text = tok.decode(y, skip_special_tokens=True)
            cut = tok.decode(y[:size], skip_special_tokens=True)
            assert reward(text, gold) == hit
            stats["reward_flips"] += reward(cut, gold) != hit
            stats["answers"] += 1
            stats["hits"] += hit
            stats["closed"] += stop in y
            stats["tokens"] += len(y)
            stats["suffix"] += len(y) - size
            if mixed:
                stats["mixed_tokens"] += len(y)
                stats["mixed_suffix"] += len(y) - size
        for suffix, length in (("", max(map(len, ys))), ("_cut", max(sizes))):
            stats["longest" + suffix] = max(stats["longest" + suffix], length)
            stats["cap" + suffix] += length == 256
            stats["mixed_cap" + suffix] += mixed and length == 256
    assert stats["answers"] == 96
    return {"step": step["step"], **stats}


def main(source, output):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(Path(os.environ["MODEL"]) / "tokenizer.json"))
    (stop,) = tok.encode(END, add_special_tokens=False).ids
    bank = json.loads(Path("results/long/rows.json").read_text())["train"]
    with source.open() as f:
        rows = [audit(json.loads(line), bank, tok, stop) for line in f]
    assert [x["step"] for x in rows] == list(range(1, 105))
    with output.open("x") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print({k: sum(x[k] for x in rows) for k in rows[0] if k != "step"})


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
