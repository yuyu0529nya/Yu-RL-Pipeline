"""Keep all original test prefixes and add tool-use traces of other task IDs."""

import gzip
import json
import os
import re
from collections import Counter
from pathlib import Path

from experiments.p23_plan import sha
from experiments.p27_task import LOG as OLD
from experiments.p27_task import (
    SEEDS,
    TOOLS,
    WIDTH,
    compact,
    digest,
    encode,
    read,
    tokenizer,
)
from experiments.r2_inputs import make, write
from experiments.r2_stats import save

LOG = Path("long/p28")
OUT = Path("results/p28/report")
ROOT = OUT.parent
ARCHIVE = Path(os.getenv("P28_ARCHIVE", "/data/yu-agentic-rl/airline-hf/old.jsonl.gz"))
SOURCE_SHA = "3fd237a1a7b924071643a37340048719954e199e1d40c90f95be7e637496a654"


def archived(t, seen):
    assert sha(ARCHIVE) == SOURCE_SHA
    bank = {}
    bad = set()
    tasks = Counter()
    success = Counter()
    with gzip.open(ARCHIVE) as f:
        for j, line in enumerate(f):
            r = json.loads(line)
            task = str(r["task_id"])
            assert task not in seen
            tasks[task] += 1
            if r["reward"] != 1:
                continue
            success[task] += 1
            history = []
            turns = 0
            calls = []
            for m in r["messages"]:
                role = m["role"]
                turns += int(role == "user")
                if m.get("content"):
                    text = re.sub(r"<\|im_(?:start|end)\|>", "", m["content"]).strip()
                    if text:
                        history.append(role.upper() + ": " + text)
                for a in m.get("tool_calls") or []:
                    call = {"name": a["name"], "arguments": a["arguments"]}
                    args = call["arguments"]
                    text = "\n".join(history)
                    if (
                        turns
                        and call["name"] in TOOLS
                        and isinstance(args, dict)
                        and set(args) == set(TOOLS[call["name"]])
                        and len(text) < 9000
                        and all(
                            isinstance(v, str) and v and v.casefold() in text.casefold()
                            for v in args.values()
                        )
                    ):
                        x = encode(t, text)
                        if len(x) <= WIDTH and 151643 not in x:
                            key = digest(text)
                            gold = {
                                "call": call,
                                "evidence": {
                                    "user_turns": turns,
                                    "prior_calls": calls[:],
                                },
                            }
                            if key in bank and (
                                bank[key]["gold"] != gold or bank[key]["task"] != task
                            ):
                                bad.add(key)
                            bank.setdefault(
                                key,
                                {
                                    "source": "archive",
                                    "row": j,
                                    "task": task,
                                    "split": "test",
                                    "history": key,
                                    "x": x,
                                    "gold": gold,
                                },
                            )
                    history.append("CALL: " + compact(call))
                    calls.append(call["name"])
    data = [v for k, v in sorted(bank.items()) if k not in bad]
    counts = Counter(r["task"] for r in data)
    print("archive", tasks, success, len(bad), counts)
    save(
        OUT / "source.csv",
        [
            {
                "task": k,
                "attempts": tasks[k],
                "success": success[k],
                "eligible": counts[k],
            }
            for k in sorted(tasks, key=int)
        ],
    )
    return data


def rebalance(prior, pool, count=32):
    """Cap two-user-turn histories at 2/3, matching task and next tool in place."""
    from collections import defaultdict

    def key(r):
        return r["task"], r["gold"]["call"]["name"]

    def turns(r):
        return r["gold"]["evidence"]["user_turns"]

    def order(r):
        return digest("p28-balance/" + r["history"])

    used = {r["history"] for r in prior}
    options = defaultdict(list)
    for r in sorted(pool, key=order):
        if r["split"] == "train" and r["history"] not in used and turns(r) != 2:
            options[key(r)].append(r)
    result = prior.copy()
    changes = []
    for i in sorted(range(len(prior)), key=lambda j: order(prior[j])):
        r = prior[i]
        if turns(r) != 2 or not options[key(r)]:
            continue
        w = options[key(r)].pop()
        result[i] = w
        changes.append(
            {
                "case": i,
                "task": r["task"],
                "tool": key(r)[1],
                "old_key": r["history"],
                "new_key": w["history"],
                "old_turns": turns(r),
                "new_turns": turns(w),
            }
        )
        if len(changes) == count:
            break
    assert len(changes) == count and list(map(key, result)) == list(map(key, prior))
    return result, changes


def main():
    t = tokenizer()
    prior = read(OLD / "bank.json")
    assert len(prior) == 437
    extra = archived(t, {r["task"] for r in prior})
    print(len(extra), Counter(r["gold"]["call"]["name"] for r in extra))
    from experiments.p27_task import candidates

    train, changes = rebalance(prior[:192], candidates(t))
    save(OUT / "changes.csv", changes)
    print("train", Counter(r["gold"]["evidence"]["user_turns"] for r in train))
    bank = train + prior[192:] + extra
    assert len({tuple(r["x"]) for r in bank}) == len(bank)
    assert len({r["history"] for r in bank}) == len(bank)
    assert not {r["task"] for r in bank[:192]} & {r["task"] for r in bank[192:]}
    write(LOG / "bank.json", bank)
    save(
        OUT / "cases.csv",
        [
            {
                "case": i,
                "task": r["task"],
                "split": "train" if i < 192 else "old" if i < 437 else "new",
                "source": r["source"],
                "history": r["history"],
                "prompt_tokens": len(r["x"]),
                "target": r["gold"]["call"]["name"],
                "turns": r["gold"]["evidence"]["user_turns"],
                "prior": len(r["gold"]["evidence"]["prior_calls"]),
            }
            for i, r in enumerate(bank)
        ],
    )
    for seed in SEEDS:
        order = make(200, seed)
        write(LOG / f"{seed}.order", order)
        write(LOG / f"{seed}.json", {"train": [bank[i] for i in order]})
        assert sha(LOG / f"{seed}.order") == sha(OLD / f"{seed}.order")


if __name__ == "__main__":
    main()
