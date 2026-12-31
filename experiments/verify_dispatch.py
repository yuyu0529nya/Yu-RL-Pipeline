"""Independent pass over generated token IDs and first-call exact-match labels."""

import hashlib
import json
import os
import sys
from pathlib import Path

from transformers import AutoTokenizer

from experiments.tool_calls import END


def verify(folder, bank, tok, shadow=False):
    total = 0
    ncorrect = 0
    digest = hashlib.sha256()
    if shadow:
        trials = map(json.loads, (folder / "trials.jsonl").read_text().splitlines())
        data = (
            trial["records"][mode] for trial in trials for mode in trial["order"][:-1]
        )
    else:
        data = map(json.loads, (folder / "steps.jsonl").read_text().splitlines())
    for record in data:
        for idx, hits, seqs, _ in record["samples"]:
            for expected, ids in zip(hits, seqs, strict=True):
                text = tok.decode(ids, skip_special_tokens=True)
                before, closed, _ = text.partition(END)
                actual = False
                if closed:
                    try:
                        actual = json.loads('{"name": "' + before) == bank[idx]["gold"]
                    except ValueError:
                        pass
                assert int(actual) == expected
                digest.update(json.dumps([idx, expected, ids]).encode())
                total += 1
                ncorrect += int(actual)
    assert total == (3072 if shadow else 2304)
    result = {"answers": total, "hits": ncorrect, "sequence_sha256": digest.hexdigest()}
    (folder / ("shadow_verified.json" if shadow else "verified.json")).write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(folder.name, total, ncorrect, digest.hexdigest()[:12])


if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained(os.environ["MODEL"])
    rows = json.loads(Path("results/long/rows.json").read_text())["train"]
    for name in sys.argv[1:]:
        root = Path("results/dispatch") / name
        verify(root, rows, tokenizer)
        if (root / "trials.jsonl").exists():
            verify(root, rows, tokenizer, True)
