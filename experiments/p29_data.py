"""Paired training-only variation. Leave the original 770 evaluation prompts intact."""

import re
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

from experiments.p27_task import (
    HEAD,
    SEEDS,
    STEPS,
    TAIL,
    WIDTH,
    N,
    candidates,
    digest,
    encode,
    read,
    tokenizer,
)
from experiments.p29_eval import LOG, OUT
from experiments.r2_inputs import make, write
from experiments.r2_stats import save

BASE = Path("long/p28/bank.json")


def split_message(history, salt):
    """Split one USER utterance at a natural clause boundary. Never insert content."""
    lines = history.split("\n")
    options = []
    for i, line in enumerate(lines):
        if not line.startswith("USER: "):
            continue
        content = line[6:]
        for m in re.finditer(r"(?<=[.!?,;]) (?=[A-Za-z])", content):
            pre, post = content[: m.start()], content[m.end() :]
            if min(len(pre.split()), len(post.split())) < 3:
                continue
            options.append(
                (
                    0 if pre.endswith((".", "?", "!")) else 1,
                    digest(f"{salt}/{i}/{m.start()}"),
                    i,
                    pre,
                    post,
                )
            )
    if not options:
        return None
    _, _, i, a, b = min(options)
    assert lines[i] == "USER: " + a + " " + b
    return "\n".join(lines[:i] + ["USER: " + a, "USER: " + b] + lines[i + 1 :])


def variant(t, row, salt):
    text = t.decode(row["x"])
    hist = text.split(HEAD, 1)[1].split(TAIL, 1)[0]
    assert digest(hist) == row["history"] and encode(t, hist) == row["x"]
    modified = split_message(hist, salt)
    if not modified:
        return None
    x = encode(t, modified)
    if len(x) > WIDTH:
        return None
    new = deepcopy(row)
    new.update(x=x, history=digest(modified))
    ev = new["gold"]["evidence"]
    ev["user_turns"] += 1
    assert (
        sum(line.startswith("USER: ") for line in modified.splitlines())
        == ev["user_turns"]
    )
    return new


def key(r):
    return r["task"], r["gold"]["call"]["name"]


def prepare():
    LOG.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    t = tokenizer()
    base = read(BASE)
    assert len(base) == 962
    orig = base[:N]
    hold = {r["history"] for r in base[N:]}
    train = {r["task"] for r in orig}
    assert len(train) == 23 and not train.intersection(r["task"] for r in base[N:])
    pools = defaultdict(list)
    for r in candidates(t):
        if r["split"] == "train":
            assert r["task"] in train and r["history"] not in hold
            pools[key(r)].append(r)
    for rows in pools.values():
        rows.sort(key=lambda r: digest("p29/" + r["history"]))
    variants = []
    index = []
    for epoch in range(25):
        seen = set()
        selected = {}
        # Reserve unchanged rows first. Hash rotation prevents a global curriculum.
        for i, r in enumerate(orig):
            phase = (epoch + int(digest("phase/" + r["history"])[:8], 16)) % 25
            if phase < 12:
                selected[i] = (r, "original")
                seen.add(r["history"])
        used = {r["history"] for r in orig}
        for i, r in enumerate(orig):
            if i in selected:
                continue
            salt = f"p29/{i}/{epoch}"
            phase = (epoch + int(digest("phase/" + r["history"])[:8], 16)) % 25
            pool = pools[key(r)]
            off = int(digest(salt)[:8], 16) % len(pool)
            alt = next(
                (v for v in pool[off:] + pool[:off] if v["history"] not in used), r
            )
            mode = "original" if alt is r else "natural"
            chosen = alt
            if phase >= 19:
                for source in (r, alt):
                    edit = variant(t, source, salt)
                    if edit and edit["history"] not in seen | used | hold:
                        chosen = edit
                        mode = "split"
                        assert source["gold"]["call"] == chosen["gold"]["call"]
                        break
            selected[i] = (chosen, mode)
            used.add(chosen["history"])
            seen.add(chosen["history"])
        assert len(selected) == len(seen) == N
        for i, r in enumerate(orig):
            z, mode = selected[i]
            assert (
                key(z) == key(r) and z["history"] not in hold and z["split"] == "train"
            )
            variants.append(z)
            index.append(
                {
                    "epoch": epoch + 1,
                    "case": i,
                    "mode": mode,
                    "task": z["task"],
                    "tool": key(z)[1],
                    "turns": z["gold"]["evidence"]["user_turns"],
                    "length": len(z["x"]),
                    "history": z["history"],
                }
            )
    save(OUT / "mix.csv", index)
    write(LOG / "mix.json", variants)
    print(
        "train",
        Counter(r["mode"] for r in index),
        Counter(r["turns"] for r in index),
        len({r["history"] for r in variants}),
    )
    for s in SEEDS:
        seq = make(STEPS, s)
        order = [i + j // N * N for j, i in enumerate(seq)]
        assert sorted(order) == list(range(N * 25))
        write(LOG / f"{s}.order", order)
        write(LOG / f"{s}.json", {"train": [variants[j] for j in order]})
    # A separate paired stress test. Original combined set remains the primary.
    stress = []
    for i, r in enumerate(base[N:], N):
        z = variant(t, r, "audit/" + r["history"])
        if z and z["history"] not in hold:
            stress.append(dict(z, original=i))
    assert len({r["history"] for r in stress}) == len(stress)
    assert not {r["history"] for r in stress} & {r["history"] for r in variants}
    assert not {tuple(r["x"]) for r in base[N:] + stress} & {
        tuple(r["x"]) for r in variants
    }
    for r in stress:
        old = base[r["original"]]["gold"]
        assert old["call"] == r["gold"]["call"]
        change = {**old["evidence"], "user_turns": old["evidence"]["user_turns"] + 1}
        assert r["gold"]["evidence"] == change
    write(LOG / "stress.json", stress)
    save(
        OUT / "stress_cases.csv",
        [
            {
                "case": r["original"],
                "task": r["task"],
                "turns": r["gold"]["evidence"]["user_turns"],
                "history": r["history"],
            }
            for r in stress
        ],
    )
    print("stress", len(stress))


if __name__ == "__main__":
    prepare()
