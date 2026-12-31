"""Counterfactual replay on saved, uncensored token IDs. Never a timing claim."""

import json
import os
import sys
from pathlib import Path

from experiments.framework_export import score
from experiments.p2_gate import replay
from experiments.r2_stats import save


def run(name, decode, bank):
    source = Path("results") / ("p15" if name.startswith("det") else "p2") / name
    steps = []
    for line in (source / "steps.jsonl").open():
        r = json.loads(line)
        before = []
        after = []
        cut = 0
        correct = 0
        active = 0
        for idx, hits, seqs, _ in r["samples"]:
            gold = bank[idx]["gold"]
            short, result = replay(seqs, gold, decode)
            assert hits == result == [score(decode(ids), gold) for ids in seqs]
            if 0 < sum(hits) < 4:
                assert short == seqs
                active += 1
            if short != seqs:
                cut += 1
                correct += int(sum(hits) == 4)
            before.extend(map(len, seqs))
            after.extend(map(len, short))
        assert len(before) == len(after) == 96
        steps.append(
            {
                "arm": name,
                "step": r["step"],
                "mixed": active,
                "pruned": cut,
                "pruned_correct": correct,
                "tokens": sum(before),
                "kept": sum(after),
                "longest": max(before),
                "remaining_longest": max(after),
            }
        )
    return steps


def main():
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.environ["MODEL"] + "/tokenizer.json")
    bank = json.loads(Path("results/long/rows.json").read_text())["train"]
    rows = []
    for name in sys.argv[1:]:
        ss = run(name, tok.decode, bank)
        rows.extend(ss)
        print(
            name,
            len(ss),
            {k: sum(r[k] for r in ss) for k in ss[0] if k not in ("arm", "step")},
            flush=True,
        )
    save(
        Path("results/p2/report")
        / ("shadow_p15.csv" if rows[0]["arm"].startswith("det") else "shadow.csv"),
        rows,
    )


if __name__ == "__main__":
    main()
