"""Re-score every online answer on the server, retaining hashes instead of text."""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

from experiments.framework_plan import create
from experiments.long_report import records
from experiments.tool_calls import END

root = Path("results/framework24")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(text, expected):
    body, end, _ = text.partition(END)
    if not end:
        return 0
    try:
        return int(json.loads('{"name": "' + body) == expected)
    except ValueError:
        return 0


def audit(name):
    assert name in {"verl", "slime", "yu"}
    folder = root / name
    order = json.loads((root / "order.json").read_text())
    bank = json.loads((root / "rows.json").read_text())["train"]
    output = []
    tail = 0.0
    if name == "verl":
        marker = folder / "scores.jsonl"
        lines = (folder / "steps.txt").read_text().splitlines()
        assert len(lines) == 24
        tail = float(re.search(r"timing_s/step:([0-9.]+)", lines[-1])[1]) - float(
            re.search(r"timing_s/gen:([0-9.]+)", lines[-1])[1]
        )
        for slot, hit, text in records(marker):
            output.append((slot, hit, None, text))
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(os.environ["MODEL"])
        marker = folder / "steps.jsonl"
        steps = records(marker)
        assert len(steps) == 24
        if name == "slime":
            for slot, hit, n, ids in records(folder / "scores.jsonl"):
                assert n == len(ids)
                output.append(
                    (slot, hit, n, tokenizer.decode(ids, skip_special_tokens=True))
                )
        else:
            for k, r in enumerate(steps):
                for j, (idx, hits, seqs, _) in enumerate(r["samples"]):
                    slot = k * 24 + j
                    assert idx == order[slot] and len(hits) == len(seqs) == 4
                    for hit, ids in zip(hits, seqs):
                        output.append(
                            (
                                slot,
                                hit,
                                len(ids),
                                tokenizer.decode(ids, skip_special_tokens=True),
                            )
                        )
    assert len(output) == 2304
    checked = []
    for i, (slot, hit, n, text) in enumerate(output):
        assert i // 4 == slot and score(text, bank[slot]["gold"]) == hit
        assert n is None or 0 < n <= 256
        checked.append(
            [slot, hit, n, hashlib.sha256(text.encode()).hexdigest(), order[slot]]
        )
    audit_file = folder / "audit.jsonl"
    audit_file.write_text("".join(json.dumps(r) + "\n" for r in checked))
    trace = {
        "marker": marker.name,
        "mtime": marker.stat().st_mtime,
        "tail": tail,
        "adapter": digest(Path("long/adapter/adapter_model.safetensors")),
        "order": digest(root / "order.json"),
        "rows": digest(root / "rows.json"),
        "audit": digest(audit_file),
        "answers": len(checked),
        "hits": sum(r[1] for r in checked),
    }
    if name == "slime":
        trace["old"] = [
            float(x)
            for x in re.findall(
                r"'perf/log_probs_time': ([\d.eE+-]+)",
                (folder / "console.log").read_text(),
            )
        ]
        assert len(trace["old"]) == 24
    (folder / "trace.json").write_text(json.dumps(trace, indent=2) + "\n")
    print(name, len(checked), trace["hits"], trace["audit"][:12])


if __name__ == "__main__":
    create()
    for arm in sys.argv[1:]:
        audit(arm)
