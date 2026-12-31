"""Budget-matched, train-only replacement of overrepresented two-message groups."""

import json
import os
from collections import Counter
from pathlib import Path

from experiments.p23_plan import sha
from experiments.p27_task import (
    SEEDS,
    SOURCE,
    STEPS,
    TOOLS,
    WIDTH,
    N,
    compact,
    digest,
    encode,
    read,
    tokenizer,
)
from experiments.r2_inputs import make, write
from experiments.r2_stats import save

LOG = Path("long/p210")
ROOT = Path("results/p210")
OUT = ROOT / "report"
OLD = Path("long/p29")
PREV = Path("results/p29/report")
BASE = Path("long/p28/bank.json")
KEEP = (
    "user_id",
    "reservations",
    "reservation_id",
    "origin",
    "destination",
    "status",
    "flight_number",
    "date",
    "flights",
)


def project(text):
    """Project only tool payloads. No access to the upcoming call or its arguments."""
    try:
        data = json.loads(text)
    except ValueError:
        return text

    def fields(x):
        if isinstance(x, dict):
            y = {k: fields(x[k]) for k in KEEP if k in x}
            return y or x
        if isinstance(x, list):
            return [fields(z) for z in x]
        return x

    val = fields(data)
    reduced = compact(val)
    if val != data:
        reduced = "[selected fields] " + reduced
    return reduced if len(reduced) < len(text) else text


def visible(call, history):
    args = call["arguments"]
    return (
        call["name"] in TOOLS
        and isinstance(args, dict)
        and set(args) == set(TOOLS[call["name"]])
        and all(
            isinstance(x, str) and x and x.casefold() in history.casefold()
            for x in args.values()
        )
    )


def candidates(t, train):
    """Only genuine USER boundaries from training trajectories, no splicing."""
    data = Path(os.environ.get("P0_DATA", "/data/yu-agentic-rl/airline-hf/data"))
    pool = {}
    bad = set()
    for name, d in SOURCE.items():
        file = data / f"distill_{name}.jsonl"
        assert sha(file) == d
        for j, line in enumerate(file.read_text().splitlines()):
            record = json.loads(line)
            task = str(record["task_id"])
            if task not in train:
                continue
            history = []
            user = []
            original = []
            calls = []
            for msg in record["messages"]:
                role = msg["role"]
                text = msg.get("content")
                if role == "user":
                    if not text:
                        break
                    user.append(text)
                if text:
                    history.append(
                        role.upper()
                        + ": "
                        + (project(text) if role == "tool" else text)
                    )
                    original.append(role.upper() + ": " + text)
                for a in msg.get("tool_calls") or []:
                    call = {"name": a["name"], "arguments": a["arguments"]}
                    h = "\n".join(history)
                    if len(user) >= 4 and len(h) < 9000 and visible(call, h):
                        assert len(user) == sum(
                            z.startswith("USER: ") for z in h.splitlines()
                        )
                        assert len(calls) == sum(
                            z.startswith("CALL: ") for z in h.splitlines()
                        )
                        ids = encode(t, h)
                        if len(ids) <= WIDTH and 151643 not in ids:
                            raw = "\n".join(original)
                            x = encode(t, raw)
                            full = len(x) <= WIDTH and 151643 not in x
                            key = digest(raw if full else h)
                            gold = {
                                "call": call,
                                "evidence": {
                                    "user_turns": len(user),
                                    "prior_calls": calls[:],
                                },
                            }
                            row = {
                                "source": name,
                                "row": j,
                                "task": task,
                                "split": "train",
                                "history": key,
                                "x": x if full else ids,
                                "gold": gold,
                                "original": digest(raw),
                                "original_length": len(x),
                                "projected": not full,
                            }
                            if key in pool and (
                                pool[key]["gold"] != gold or pool[key]["task"] != task
                            ):
                                bad.add(key)
                            pool.setdefault(key, row)
                    calls.append(call["name"])
                    history.append("CALL: " + compact(call))
                    original.append(history[-1])
                if sum(map(len, history)) > 9000:
                    break
    return [r for k, r in sorted(pool.items()) if k not in bad]


def turns(r):
    return r["gold"]["evidence"]["user_turns"]


def short_version(t, row, record):
    """Use the same tool projection on short training examples to limit format cues."""
    from experiments.p27_task import HEAD, TAIL

    h = t.decode(row["x"]).split(HEAD, 1)[1].split(TAIL, 1)[0]
    assert digest(h) == row["history"] and encode(t, h) == row["x"]
    # The payload itself can contain newlines. Only project complete tool events.
    lines = []
    boundary = len(row["gold"]["evidence"]["prior_calls"])
    found = False
    for message in record["messages"]:
        role = message["role"]
        text = message.get("content")
        if text:
            lines.append(
                role.upper() + ": " + (project(text) if role == "tool" else text)
            )
        for event in message.get("tool_calls") or []:
            call = {"name": event["name"], "arguments": event["arguments"]}
            if not boundary:
                assert call == row["gold"]["call"]
                found = True
                break
            boundary -= 1
            lines.append("CALL: " + compact(call))
        if found:
            break
    assert found
    alt = "\n".join(lines)
    if (
        alt == h
        or "[selected fields]" not in alt
        or not visible(row["gold"]["call"], alt)
    ):
        return None
    x = encode(t, alt)
    if len(x) > WIDTH or 151643 in x:
        return None
    return dict(
        row,
        x=x,
        history=digest(alt),
        original=row["history"],
        original_length=len(row["x"]),
        projected=True,
    )


def mastered(steps):
    """Use only one pair of P2-9 training jobs. No held-out feedback."""
    order = make(STEPS, SEEDS[0])
    solved = {"yu": set(), "verl": set()}
    found = set()
    for r in steps:
        arm = r["arm"]
        if int(r["seed"]) != SEEDS[0] or arm not in solved:
            continue
        k = int(r["step"]) - 1
        assert (arm, k) not in found and 0 <= k < STEPS and len(r["rewards"]) == 96
        found.add((arm, k))
        for j in range(24):
            pos = 24 * k + j
            if r["rewards"][4 * j : 4 * j + 4] == "8888":
                solved[arm].add(pos // N * N + order[pos])
    assert len(found) == STEPS * 2
    return solved["yu"] & solved["verl"]


def curriculum(t, prior, index, pool, eligible):
    """Fixed list shared by both arms. Do not skip any current-policy rollouts."""
    seen = Counter()
    visits = Counter()
    short = {}
    data = Path(os.environ.get("P0_DATA", "/data/yu-agentic-rl/airline-hf/data"))
    records_by_source = {
        k: [
            json.loads(z)
            for z in (data / f"distill_{k}.jsonl").read_text().splitlines()
        ]
        for k in SOURCE
    }
    for epoch in range(25):
        start = epoch * N
        records = prior[start : start + N]
        entries = index[start : start + N]
        keys = {r["history"] for r in records}
        assert len(keys) == N and all(
            r["history"] == z["history"] for r, z in zip(records, entries)
        )

        def tie(r, epoch=epoch):
            return digest(f"p210/{epoch}/" + r["history"])

        repeated = [
            i
            for i, r in enumerate(records)
            if start + i in eligible
            and turns(r) == 2
            and seen[r["history"]]
            and entries[i]["mode"] != "split"
        ]
        repeated.sort(key=lambda i: (-seen[records[i]["history"]], tie(records[i])))
        count = min(10, len(repeated))
        selected = {}
        frequency = Counter()
        for i in repeated[:count]:
            target = records[i]
            choices = [r for r in pool if r["history"] not in keys]
            row = min(
                choices,
                key=lambda r: (
                    visits[r["history"]],
                    frequency[r["task"]],
                    r["gold"]["call"]["name"] != target["gold"]["call"]["name"],
                    tie(r),
                ),
            )
            selected[i] = (row, "project_long")
            keys.add(row["history"])
            frequency[row["task"]] += 1
            visits[row["history"]] += 1
        for n in (2, 3):
            options = sorted(
                [
                    i
                    for i, r in enumerate(records)
                    if turns(r) == n
                    and i not in selected
                    and entries[i]["mode"] != "split"
                ],
                key=lambda i: tie(records[i]),
            )
            chosen = 0
            for i in options:
                if chosen >= count:
                    break
                r = records[i]
                if r["history"] not in short:
                    short[r["history"]] = short_version(
                        t, r, records_by_source[r["source"]][r["row"]]
                    )
                v = short[r["history"]]
                if v is not None and v["history"] not in keys:
                    selected[i] = (v, "project_short")
                    keys.add(v["history"])
                    chosen += 1
            assert chosen == count, (epoch, n, count, chosen)
        emitted = set()
        for i, (r, z) in enumerate(zip(records, entries)):
            row, mode = selected.get(i, (r, z["mode"]))
            assert row["history"] not in emitted
            emitted.add(row["history"])
            yield (
                row,
                {
                    "epoch": epoch + 1,
                    "case": i,
                    "mode": mode,
                    "task": row["task"],
                    "tool": row["gold"]["call"]["name"],
                    "turns": turns(row),
                    "length": len(row["x"]),
                    "history": row["history"],
                    "source_history": row.get("original", row["history"]),
                    "source_length": row.get("original_length", len(row["x"])),
                    "old_history": r["history"],
                    "old_turns": turns(r),
                    "previous_visits": seen[r["history"]],
                },
            )
        seen.update(r["history"] for r in records)


def prepare():
    import csv
    import shutil

    from experiments.p23_plan import freeze

    assert __debug__
    p = read(PREV / "protocol.json")
    for path, h in p["inputs"].items():
        assert sha(Path(path)) == h, path
    for name, h in p["indexes"].items():
        assert sha(PREV / name) == h, name
    LOG.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    base = read(BASE)
    stress = read(OLD / "stress.json")
    hold = base[N:] + stress
    train = {r["task"] for r in base[:N]}
    assert len(train) == 23 and not train & {r["task"] for r in hold}
    prior = read(OLD / "mix.json")
    with (PREV / "mix.csv").open() as f:
        index = list(csv.DictReader(f))
    t = tokenizer()
    pool = candidates(t, train)
    extra = [r for r in pool if r["projected"]]
    assert len(extra) > 10
    with (PREV / "steps.csv").open() as f:
        eligible = mastered(csv.DictReader(f))
    rows, meta = map(list, zip(*curriculum(t, prior, index, extra, eligible)))
    assert len(rows) == 4800
    forbidden = {r["history"] for r in hold}
    assert not {r["history"] for r in rows} & forbidden
    assert not {r["source_history"] for r in meta} & forbidden
    assert not {tuple(r["x"]) for r in rows} & {tuple(r["x"]) for r in hold}
    labels = {}
    for r in prior + rows:
        assert (
            r["task"] in train
            and r["split"] == "train"
            and 0 < len(r["x"]) <= WIDTH
            and 151643 not in r["x"]
        )
        assert labels.setdefault(tuple(r["x"]), (r["task"], r["gold"])) == (
            r["task"],
            r["gold"],
        )
    assert {r["history"] for r in extra} <= {r["history"] for r in rows}
    for name in ("cases.csv", "stress_cases.csv"):
        shutil.copyfile(PREV / name, OUT / name)
    save(OUT / "mix.csv", meta)
    write(LOG / "mix.json", rows)
    write(LOG / "stress.json", stress)
    for s in SEEDS:
        order = read(OLD / f"{s}.order")
        assert order == [i + j // N * N for j, i in enumerate(make(STEPS, s))]
        write(LOG / f"{s}.order", order)
        write(LOG / f"{s}.json", {"train": [rows[i] for i in order]})
    manifest = {
        "p29": sha(PREV / "protocol.json"),
        "calibration_steps": sha(PREV / "steps.csv"),
        "scripts": {"p210_data.py": sha(Path(__file__))},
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
            k: sha(OUT / k) for k in ("mix.csv", "cases.csv", "stress_cases.csv")
        },
    }
    freeze(OUT / "inputs.json", manifest)
    print(
        Counter(r["mode"] for r in meta),
        Counter(r["turns"] for r in meta),
        len(labels),
        flush=True,
    )


if __name__ == "__main__":
    prepare()
