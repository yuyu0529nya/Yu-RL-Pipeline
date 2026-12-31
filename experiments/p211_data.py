"""P2-11. Rebalance true one-USER prefixes at constant tool and rollout budget."""

import csv
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from experiments.p23_plan import freeze, sha
from experiments.p27_task import (
    SEEDS,
    SOURCE,
    STEPS,
    WIDTH,
    N,
    compact,
    digest,
    encode,
    read,
    tokenizer,
)
from experiments.p210_data import BASE, turns, visible
from experiments.p210_source import reference
from experiments.r2_inputs import make, write
from experiments.r2_stats import save

LOG = Path("long/p211")
ROOT = Path("results/p211")
OUT = ROOT / "report"
OLD = Path("long/p210")
PREV = Path("results/p210/report")
TARGET = 32


def rows(key, folder=OUT):
    with (folder / f"{key}.csv").open() as f:
        return list(csv.DictReader(f))


def singles(t, train):
    """Keep only real call boundaries. Never collapse or split a USER message."""
    data = Path(os.environ.get("P0_DATA", "/data/yu-agentic-rl/airline-hf/data"))
    pool = {}
    bad = set()
    for name, h in SOURCE.items():
        p = data / f"distill_{name}.jsonl"
        assert sha(p) == h
        for i, line in enumerate(p.read_text().splitlines()):
            item = json.loads(line)
            task = str(item["task_id"])
            if task not in train:
                continue
            history = []
            n = users = 0
            for msg in item["messages"]:
                if msg["role"] == "user":
                    if users or not msg.get("content"):
                        break
                    users += 1
                if msg.get("content"):
                    history.append(msg["role"].upper() + ": " + msg["content"])
                for event in msg.get("tool_calls") or []:
                    call = {k: event[k] for k in ("name", "arguments")}
                    text = "\n".join(history)
                    if users == 1 and visible(call, text):
                        x = encode(t, text)
                        if len(x) <= WIDTH and 151643 not in x:
                            raw, _, gold = reference(item, n)
                            assert raw == text and gold["call"] == call
                            assert (
                                gold["evidence"]["user_turns"]
                                == sum(
                                    z.startswith("USER: ") for z in text.splitlines()
                                )
                                == 1
                            )
                            k = digest(raw)
                            if k in pool and (
                                pool[k]["gold"] != gold or pool[k]["task"] != task
                            ):
                                bad.add(k)
                            pool.setdefault(
                                k,
                                {
                                    "source": name,
                                    "row": i,
                                    "task": task,
                                    "split": "train",
                                    "history": k,
                                    "x": x,
                                    "gold": gold,
                                },
                            )
                    history.append("CALL: " + compact(call))
                    n += 1
    return {k: r for k, r in sorted(pool.items()) if k not in bad}


def metadata(pool):
    return {
        k: {"task": r["task"], "tool": r["gold"]["call"]["name"], "length": len(r["x"])}
        for k, r in pool.items()
    }


def orders():
    return {s: [i + j // N * N for j, i in enumerate(make(STEPS, s))] for s in SEEDS}


def schedule(old, pool):
    """Maximize distinct singleton prefixes before any within-epoch repetition.

    Tool names match at every index. A repeated prompt cannot share a step
    with its first occurrence under any of the three fixed permutations.
    """
    assert len(old) == STEPS * 24 and all(
        z["history"] in pool for z in old if z["turns"] == "1"
    )
    batches = defaultdict(set)
    for seed, order in orders().items():
        for j, i in enumerate(order):
            batches[i].add((seed, j // 24))
    freq = Counter(z["history"] for z in old)
    visits = Counter()
    selected = {}
    for start in range(0, len(old), N):
        occupied = defaultdict(set)
        positions = defaultdict(set)
        load = Counter()
        for i in range(start, start + N):
            z = old[i]
            if z["turns"] == "1":
                key = z["history"]
                occupied[key].update(batches[i])
                visits[key] += 1
                load.update(batches[i])
            elif z["turns"] == "2":
                positions[z["tool"]].add(i)
        seen = Counter(
            z["history"] for z in old[start : start + N] if z["turns"] == "1"
        )
        for _ in range(TARGET - sum(seen.values())):

            def options(k, positions=positions):
                return positions[pool[k]["tool"]]

            available = [
                k
                for k in pool
                if seen[k] < 2
                and any(occupied[k].isdisjoint(batches[i]) for i in options(k))
            ]
            k = min(
                available,
                key=lambda h: (seen[h], visits[h], digest(f"p211/{start}/{h}")),
            )
            row = pool[k]
            valid = [i for i in options(k) if occupied[k].isdisjoint(batches[i])]

            def cost(i, row=row, load=load):
                z = old[i]
                return (
                    z["task"] != row["task"],
                    z["mode"] == "project_short",
                    -freq[z["history"]],
                    sum(load[b] for b in batches[i]),
                    abs(int(z["length"]) - row["length"]),
                    i,
                )

            i = min(valid, key=cost)
            positions[row["tool"]].remove(i)
            selected[i] = k
            seen[k] += 1
            visits[k] += 1
            occupied[k].update(batches[i])
            load.update(batches[i])
        assert sum(seen.values()) == TARGET
    return selected


def index(old, pool):
    selected = schedule(old, pool)
    for i, z in enumerate(old):
        row = dict(
            z, old_history=z["history"], old_turns=z["turns"], previous_visits=""
        )
        if i in selected:
            k = selected[i]
            a = pool[k]
            assert z["tool"] == a["tool"] and z["turns"] == "2"
            row.update(
                mode="single",
                task=a["task"],
                turns="1",
                length=str(a["length"]),
                history=k,
                source_history=k,
                source_length=str(a["length"]),
            )
        yield row


def verify_inputs():
    assert __debug__
    info = read(OUT / "inputs.json")
    assert info["p210"] == sha(PREV / "protocol.json") and info["source"] == SOURCE
    assert info["scripts"]["p211_data.py"] == sha(Path(__file__))
    prior = read(PREV / "inputs.json")
    assert sha(PREV / "inputs.json") == read(PREV / "protocol.json")["inputs_sha"]
    for name, h in info["indexes"].items():
        assert sha(OUT / name) == h
    assert sha(PREV / "mix.csv") == prior["indexes"]["mix.csv"]
    for name in ("cases.csv", "stress_cases.csv"):
        assert sha(OUT / name) == prior["indexes"][name]
    for name in ["stress.json", *[f"{s}.order" for s in SEEDS]]:
        assert info["inputs"][str(LOG / name)] == prior["inputs"][str(OLD / name)]
    assert info["inputs"][str(BASE)] == prior["inputs"][str(BASE)]
    mix = rows("mix")
    cases = rows("cases")
    modified = {int(z["case"]): z for z in rows("stress_cases")}
    assert len(cases) == 962 and len(modified) == 748
    train = {r["task"] for r in cases[:N]}
    held = cases[N:] + list(modified.values())
    assert len(train) == 23 and not train & {z["task"] for z in held}
    forbidden = {z["history"] for z in held}
    assert len(info["pool"]) == 25 and mix == list(
        index(rows("mix", PREV), info["pool"])
    )
    for z in mix:
        assert (
            z["task"] in train
            and z["history"] not in forbidden
            and z["source_history"] not in forbidden
        )
        assert 0 < int(z["length"]) <= WIDTH
    for start in range(0, len(mix), N):
        assert sum(z["turns"] == "1" for z in mix[start : start + N]) == TARGET
    for order in orders().values():
        for start in range(0, len(order), 24):
            assert len({mix[j]["history"] for j in order[start : start + 24]}) == 24
    return cases, mix, modified


def verify_raw():
    _, meta, _ = verify_inputs()
    for p, h in read(OUT / "inputs.json")["inputs"].items():
        assert sha(Path(p)) == h
    mix = read(LOG / "mix.json")
    assert len(mix) == len(meta)
    forbidden = {tuple(z["x"]) for z in read(BASE)[N:] + read(LOG / "stress.json")}
    labels = {}
    for r, z in zip(mix, meta):
        assert (
            tuple(r["x"]) not in forbidden
            and 151643 not in r["x"]
            and r["split"] == "train"
        )
        assert (
            r["history"],
            r["task"],
            len(r["x"]),
            turns(r),
            r["gold"]["call"]["name"],
        ) == (z["history"], z["task"], int(z["length"]), int(z["turns"]), z["tool"])
        assert labels.setdefault(tuple(r["x"]), (r["task"], r["gold"])) == (
            r["task"],
            r["gold"],
        )
    for seed, order in orders().items():
        assert read(LOG / f"{seed}.order") == order
        assert read(LOG / f"{seed}.json")["train"] == [mix[j] for j in order]


def prepare():
    assert __debug__
    prior = read(PREV / "inputs.json")
    assert sha(PREV / "inputs.json") == read(PREV / "protocol.json")["inputs_sha"]
    for p, h in prior["inputs"].items():
        assert sha(Path(p)) == h
    for name, h in prior["indexes"].items():
        assert sha(PREV / name) == h
    LOG.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    old = rows("mix", PREV)
    pool = singles(tokenizer(), {z["task"] for z in rows("cases", PREV)[:N]})
    assert len(pool) == 25
    meta = list(index(old, metadata(pool)))
    prior_mix = read(OLD / "mix.json")
    mix = [
        pool[z["history"]] if z["mode"] == "single" else prior_mix[i]
        for i, z in enumerate(meta)
    ]
    for name in ("cases.csv", "stress_cases.csv"):
        shutil.copyfile(PREV / name, OUT / name)
    save(OUT / "mix.csv", meta)
    write(LOG / "mix.json", mix)
    write(LOG / "stress.json", read(OLD / "stress.json"))
    for s, order in orders().items():
        assert order == read(OLD / f"{s}.order")
        write(LOG / f"{s}.order", order)
        write(LOG / f"{s}.json", {"train": [mix[j] for j in order]})
    freeze(
        OUT / "inputs.json",
        {
            "p210": sha(PREV / "protocol.json"),
            "source": SOURCE,
            "pool": metadata(pool),
            "scripts": {"p211_data.py": sha(Path(__file__))},
            "inputs": {
                str(f): sha(f)
                for f in (
                    BASE,
                    LOG / "stress.json",
                    LOG / "mix.json",
                    *[LOG / f"{s}.{ext}" for s in SEEDS for ext in ("json", "order")],
                )
            },
            "indexes": {
                k: sha(OUT / k) for k in ("cases.csv", "stress_cases.csv", "mix.csv")
            },
        },
    )
    verify_raw()
    print(
        "P211 verified",
        Counter(z["turns"] for z in meta),
        Counter(z["mode"] for z in meta),
        flush=True,
    )


if __name__ == "__main__":
    prepare()
