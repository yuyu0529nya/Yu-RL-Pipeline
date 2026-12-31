"""Encode complete Qwen2.5 chats, excluding tool/user tokens and role headers."""

import json
from pathlib import Path


def encode(row, tokenizer):
    messages = []
    for msg in row["messages"]:
        item = {"role": msg["role"], "content": msg.get("content") or ""}
        if msg.get("tool_calls"):
            item["tool_calls"] = [
                {
                    "type": "function",
                    "function": {"name": x["name"], "arguments": x["arguments"]},
                }
                for x in msg["tool_calls"]
            ]
        messages.append(item)
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    ids = tokenizer.encode(text, add_special_tokens=False)
    header = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    starts = [
        i
        for i, t in enumerate(ids)
        if t == header[0] and ids[i : i + len(header)] == header
    ]
    turns = [m for m in messages if m["role"] == "assistant"]
    if not starts or len(starts) != len(turns):
        raise ValueError("assistant boundary mismatch")
    positions = []
    for start, msg in zip(starts, turns):
        first = start + len(header)
        last = ids.index(end, first)
        target = tokenizer.decode(ids[first:last])
        if not target.startswith(msg["content"]) or any(
            call["function"]["name"] not in target for call in msg.get("tool_calls", [])
        ):
            raise ValueError("unexpected template output")
        # Logit at t predicts token at t+1. Include im_end, omit delimiter newline.
        positions.extend(range(first - 1, last))
    return {
        "task": str(row["task_id"]),
        "trial": row["trial"],
        "ids": ids,
        "pos": positions,
    }


def read_data(path, tokenizer):
    return [
        encode(json.loads(line), tokenizer)
        for line in Path(path).read_text().splitlines()
    ]


def partition(lengths, world, balanced):
    """Assign whole trajectories to ranks without changing global optimizer batches."""
    if not 1 <= world <= len(lengths):
        raise ValueError("need at least one trajectory per worker")
    if not balanced:
        return [list(range(r, len(lengths), world)) for r in range(world)]
    ranks = [[] for _ in range(world)]
    costs = [0] * world
    for i in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        r = min(range(world), key=costs.__getitem__)
        ranks[r].append(i)
        costs[r] += lengths[i]
    return ranks
