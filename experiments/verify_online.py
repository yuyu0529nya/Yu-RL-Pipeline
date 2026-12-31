"""Independent reward check of live training and new 7B samples."""

import json
import math
import os
from pathlib import Path

from transformers import AutoTokenizer

from experiments.tool_calls import score


def check(folder):
    tok = AutoTokenizer.from_pretrained(os.environ["MODEL"])
    rows = json.loads((folder / "rows.json").read_text())["train"]
    assert len(rows) == 384 and len({tuple(x) for x, _ in rows}) == 384
    assert all(len(x) == 768 for x, _ in rows)
    groups = 0
    for p in sorted(
        p for name in ("paired", "focus") for p in (folder / name).glob("rank*.jsonl")
    ):
        for row in map(json.loads, p.read_text().splitlines()):
            if not row["gen"]:
                continue
            for group in row["batch"]:
                idx = group[0]
                gold = rows[idx][1]
                for i in range(4):
                    y = group[1 + 8 * i : 9 + 8 * i]
                    for j, t in enumerate(y):
                        if t in (151643, 151645):
                            y = y[:j]
                            break
                    text = tok.decode(y, skip_special_tokens=True)
                    assert group[33 + i] == int(
                        '"' in text and text.split('"')[0] == gold
                    )
                groups += 1
    assert groups == 384 * 9 * 3
    print("Rescored", groups * 4, "live tool-name answers.")
    tok = AutoTokenizer.from_pretrained(os.environ["SEVEN_MODEL"])
    rows = json.loads(Path("results/seven/calls/requests.json").read_text())["train"]
    n = 0
    for p in (folder / "budget").glob("*.json"):
        for g in json.loads(p.read_text())["samples"]:
            for y, old, hit in zip(g["y"], g["old"], g["scores"]):
                assert len(y) == len(old) and all(
                    math.isfinite(v) and v <= 1e-4 for v in old
                )
                assert (
                    score(
                        tok.decode(y, clean_up_tokenization_spaces=False),
                        rows[g["idx"]]["gold"],
                    )
                    == hit
                )
                n += 1
    assert n == 2 * 4 * 144 * 4
    print("Rescored", n, "new 7B tool-call answers.")


if __name__ == "__main__":
    check(Path("results/online"))
