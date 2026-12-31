"""Audit veRL rewards server-side. Keep content hashes instead of generated text."""

import hashlib
import json
import sys
from pathlib import Path

from experiments.long_data import exact

d = Path(sys.argv[1])
rows = json.loads((d.parent / "rows.json").read_text())["train"]
scores = list(map(json.loads, (d / "scores.jsonl").read_text().splitlines()))
assert len(scores) == 768
with (d / "rewards.jsonl").open("w") as out:
    for i, (idx, hit, text) in enumerate(scores):
        assert idx == i // 4 and hit == exact(text, rows[idx]["gold"])
        print(
            json.dumps([idx, hit, hashlib.sha256(text.encode()).hexdigest()]), file=out
        )
