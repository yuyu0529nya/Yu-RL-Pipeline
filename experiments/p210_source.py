"""Independent check of the source trajectory behind every projected prompt."""

import json
import os
from collections import Counter
from pathlib import Path

from experiments.p23_plan import sha
from experiments.p27_task import SOURCE, compact, digest, encode, read, tokenizer
from experiments.p210_data import LOG, project, visible
from experiments.p210_plan import rows, verify_raw


def reference(record, n):
    """Reconstruct the exact history and label at the nth call boundary."""
    history = []
    projected = []
    calls = []
    users = 0
    for msg in record["messages"]:
        role = msg["role"]
        if role == "user":
            assert msg.get("content")
            users += 1
        if msg.get("content"):
            text = msg["content"]
            prefix = role.upper() + ": "
            history.append(prefix + text)
            projected.append(prefix + (project(text) if role == "tool" else text))
        for event in msg.get("tool_calls") or []:
            call = {"name": event["name"], "arguments": event["arguments"]}
            if len(calls) == n:
                gold = {
                    "call": call,
                    "evidence": {"user_turns": users, "prior_calls": calls},
                }
                return "\n".join(history), "\n".join(projected), gold
            calls.append(call["name"])
            line = "CALL: " + compact(call)
            history.append(line)
            projected.append(line)
    raise ValueError("No call at the requested source position")


def audit():
    verify_raw()
    t = tokenizer()
    data = Path(os.environ.get("P0_DATA", "/data/yu-agentic-rl/airline-hf/data"))
    sources = {}
    for name, h in SOURCE.items():
        p = data / f"distill_{name}.jsonl"
        assert sha(p) == h
        sources[name] = [json.loads(line) for line in p.read_text().splitlines()]
    checks = Counter()
    for r, z in zip(read(LOG / "mix.json"), rows("mix")):
        if z["mode"] not in ("project_long", "project_short"):
            continue
        record = sources[r["source"]][r["row"]]
        assert str(record["task_id"]) == z["task"]
        n = len(r["gold"]["evidence"]["prior_calls"])
        raw, projected, gold = reference(record, n)
        assert (
            gold == r["gold"]
            and visible(gold["call"], raw)
            and visible(gold["call"], projected)
        )
        assert digest(raw) == z["source_history"] and digest(projected) == z["history"]
        assert len(encode(t, raw)) == int(z["source_length"])
        assert encode(t, projected) == r["x"]
        checks[z["mode"]] += 1
    assert (
        checks["project_long"] > 0
        and checks["project_short"] == 2 * checks["project_long"]
    )
    print("Verified projected slots against source", checks)


if __name__ == "__main__":
    audit()
