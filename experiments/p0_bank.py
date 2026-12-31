"""Freeze prompt-disjoint and task-disjoint evaluation data before scoring any checkpoint."""

import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

from experiments.tool_calls import END, START
from tau2_rl_pipeline.trajectories import encode

tok = AutoTokenizer.from_pretrained(os.environ["MODEL"])
head = tok.encode(START, add_special_tokens=False)
(mark,) = tok.encode("<tool_call>", add_special_tokens=False)
(stop,) = tok.encode(END, add_special_tokens=False)
split = json.loads(Path("results/long/rows.json").read_text())
seen = {r["task"] for r in split["train"]}
original = {tuple(r["x"]): r for r in split["train"] + split["valid"]}
assert len(original) == 240
bank = {}
ambiguous = set()
total = 0
skipped = []
for name, digest in [
    ("ds_114", "47ac93ec21f326e5d0124e9496ea15a7d5816c0157e76618bd5f742cb8e992d0"),
    ("mega_212", "5b61aea55840926a9bb1bd84df0ebf89f17207c5d4fda753d139bb8adf0802a8"),
]:
    file = Path(os.environ["P0_DATA"]) / f"distill_{name}.jsonl"
    assert hashlib.sha256(file.read_bytes()).hexdigest() == digest
    for j, line in enumerate(file.read_text().splitlines()):
        raw = json.loads(line)
        task = str(raw["task_id"])
        if name != "ds_114" and task in seen:
            continue
        try:
            ids = encode(raw, tok)["ids"]
        except ValueError as exc:
            if name == "ds_114":
                raise
            skipped.append([j, str(exc)])
            continue
        for pos, t in enumerate(ids):
            if t != mark or pos + len(head) < 768 or stop not in ids[pos:]:
                continue
            end = ids.index(stop, pos)
            text = tok.decode(ids[pos:end])
            if not text.startswith(START):
                continue
            x = tuple((ids[:pos] + head)[-768:])
            gold = json.loads(text[len("<tool_call>") :])
            if task in seen and x not in original:
                continue
            total += 1
            y = tok.encode(text[len(START) :] + END, add_special_tokens=False)
            assert tok.decode(y) == text[len(START) :] + END
            if x in bank and (bank[x]["gold"] != gold or bank[x]["task"] != task):
                ambiguous.add(x)
            if x not in bank or (
                x in original
                and name == "ds_114"
                and original[x]["row"] == j
                and original[x]["pos"] == pos
            ):
                bank[x] = {"x": x, "y": y, "task": task, "gold": gold, "source": name}
out = []
for group in ["train", "valid"]:
    for r in split[group]:
        k = tuple(r["x"])
        a = bank[k]
        assert a["gold"] == r["gold"] and a["task"] == r["task"]
        out.append(dict(**a, split=group))
for k, a in bank.items():
    if k not in original and k not in ambiguous and a["task"] not in seen:
        out.append(dict(**a, split="extra"))
assert all(len(r["x"]) == 768 for r in out)
p = Path("long/p0/eval_bank.json")
p.write_text(json.dumps(out, separators=(",", ":")))
meta = {
    "skipped_mega": skipped,
    "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
    "counts": Counter(x["split"] for x in out),
    "tasks": Counter(x["task"] for x in out[192:]),
    "max_target": max(len(x["y"]) for x in out),
    "ambiguous_excluded": len(ambiguous - set(original)),
    "ambiguous_original": len(ambiguous & set(original)),
}
print(meta)
Path("results/p0/bank.json").write_text(json.dumps(meta, indent=2))
