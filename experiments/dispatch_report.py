"""Reconstruct every decision from past hits and verify paired 7B runs (stdlib)."""

import csv
import hashlib
import json
import math
import statistics as st
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from experiments.long_report import overlap
from tau2_rl_pipeline.online_plan import choose, observe

ROOT = Path("results/dispatch")


def read(arm):
    d = ROOT / arm
    cfg = json.loads((d / "config.json").read_text())
    ids = Path("results/long/inputs.sha256").read_text().split()
    assert [cfg["inputs"], cfg["initial"]] == [ids[0], ids[2]]
    assert (
        hashlib.sha256(Path("results/long/rows.json").read_bytes()).hexdigest()
        == ids[0]
    )
    world = cfg.setdefault(
        "world", 6
    )  # Early runs only supported six ranks. Confirm via intervals and GPU log below.
    width = 24 // world
    history = {}
    steps = []
    raw = list(map(json.loads, (d / "steps.jsonl").read_text().splitlines()))
    assert len(raw) == cfg["steps"] == 24
    assert len({s["weights"] for s in raw}) == len(raw)
    for step, r in enumerate(raw):
        assert r["step"] == step + 1
        gen, bw = r["generations"], r["backwards"]
        assert len(gen) == world and all(0 <= a < b <= r["gen"] for a, b in gen)
        assert math.isclose(
            sum(r[k] for k in ("gen", "tail", "reduce", "publish")),
            r["seconds"],
            abs_tol=1e-6,
        )
        samples = r["samples"]
        picks = [i for i, h, y, t in samples]
        assert picks == choose(step, cfg["seed"], history, cfg["adaptive"])
        assert len(set(picks)) == 24
        observe(history, [(i, h) for i, h, y, t in samples])
        mixed = [j for j, (_, h, y, t) in enumerate(samples) if 0 < sum(h) < 4]
        lengths = [len(seq) for i, h, y, t in samples for seq in y]
        assert len(lengths) == 96 and all(0 < x <= 256 for x in lengths)
        assert {rank for a, b, n, rank in bw} == set(range(world))
        assert all(0 <= a <= b <= r["gen"] + r["tail"] + 1e-6 for a, b, n, k in bw)
        routes = (
            r["routes"] if cfg["mode"] == "pool" else [(j, j // width) for j in mixed]
        )
        assert sorted(j for j, k in routes) == mixed
        assert all(0 <= rank < world for j, rank in routes)
        assert all(
            sum(n for a, b, n, k in bw if k == rank)
            == sum(k == rank for j, k in routes)
            for rank in range(world)
        )
        assert math.isfinite(r["grad"]) and (r["grad"] > 0 or not mixed)
        hidden = overlap(gen, [(a, b, n) for a, b, n, rank in bw])
        if cfg["mode"] == "sync":
            assert hidden == 0
        steps.append(
            {
                "arm": arm,
                "world": world,
                "step": step + 1,
                "seconds": r["seconds"],
                "gen": r["gen"],
                "tail": r["tail"],
                "reduce": r["reduce"],
                "publish": r["publish"],
                "overlap": hidden,
                "tokens": sum(lengths),
                "capped": lengths.count(256),
                "hits": sum(sum(h) for i, h, y, t in samples),
                "mixed": len(mixed),
                "rerouted": sum(j // width != k for j, k in routes),
                "max_jobs": max(Counter(k for j, k in routes).values(), default=0),
                "mixed_capped": sum(
                    any(len(seq) == 256 for seq in samples[j][2]) for j in mixed
                ),
                "mixed_tokens": sum(sum(map(len, samples[j][2])) for j in mixed),
                "grad": r["grad"],
                "unique": len(history),
            }
        )
    assert len(history) == 192 and sum(n for hits, n in history.values()) == 576
    valid = json.loads((d / "valid.json").read_text())
    for g in ("initial", "after"):
        assert [i for i, *_ in valid[g]] == list(range(48))
    with (d / "gpu.csv").open() as f:
        gpu = [r for r in csv.reader(f) if len(r) == 5]
    assert {int(r[1]) for r in gpu} == (
        {0, 1, 3, 4, 5, 7} if world == 6 else {0, 1, 3, 7}
    )
    ts = [
        datetime.strptime(r[0], "%Y/%m/%d %H:%M:%S.%f")
        .replace(tzinfo=timezone.utc)
        .timestamp()
        for r in gpu
    ]
    summaries = []
    for lo, hi in ((0, 24), (0, 8), (8, 24)):
        rows = steps[lo:hi]
        n = len(rows)

        def total(key, batch=rows):
            return sum(s[key] for s in batch)

        t = total("seconds")
        left = raw[lo]["epoch_end"] - raw[lo]["seconds"]
        right = raw[hi - 1]["epoch_end"]
        active = [r for time, r in zip(ts, gpu) if left <= time <= right]
        assert len(active) > world * t * 3
        visits = Counter(i for r in raw[lo:hi] for i, h, y, stamp in r["samples"])
        useful = Counter(
            i for r in raw[lo:hi] for i, h, y, stamp in r["samples"] if 0 < sum(h) < 4
        )
        ready = [
            (r["gen"] - stamp, stamp / r["gen"])
            for r in raw[lo:hi]
            for i, h, y, stamp in r["samples"]
            if 0 < sum(h) < 4
        ]
        assert len(ready) == total("mixed")
        assert all(0 < fraction <= 1 for _, fraction in ready)
        summaries.append(
            {
                "arm": arm,
                "world": world,
                "first": lo + 1,
                "last": hi,
                "seconds": t,
                "step_s": t / n,
                "gen_s": total("gen") / n,
                "tail_s": total("tail") / n,
                "reduce_s": total("reduce") / n,
                "publish_s": total("publish") / n,
                "overlap_ms": 1000 * total("overlap") / n,
                "unique": len(visits),
                "max_visits": max(visits.values()),
                "unique_mixed": len(useful),
                "top10_mixed": sum(n for _, n in useful.most_common(10)),
                "mixed_last_decile": sum(fraction >= 0.9 for _, fraction in ready),
                "median_lead_ms": 1000 * st.median(lead for lead, _ in ready)
                if ready
                else "",
                "rerouted": total("rerouted"),
                "avg_max_jobs": total("max_jobs") / n,
                "mixed": total("mixed"),
                "groups": 24 * n,
                "mixed_pct": 100 * total("mixed") / (24 * n),
                "mixed_s": total("mixed") / t,
                "mixed_tokens_s": total("mixed_tokens") / t,
                "mixed_capped": total("mixed_capped"),
                "tokens": total("tokens"),
                "tokens_s": total("tokens") / t,
                "mean_len": total("tokens") / (96 * n),
                "cap_pct": 100 * total("capped") / (96 * n),
                "hits": total("hits"),
                "hit_pct": 100 * total("hits") / (96 * n),
                "peak_MiB": max(int(r[3]) for r in active),
                "busy_pct": st.mean(int(r[2]) for r in active),
                "greedy_after_24": sum(r[1] for r in valid["after"])
                if hi == 24 and not lo
                else "",
            }
        )
    return cfg, raw, steps, summaries, valid


def save(name, rows):
    with (ROOT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {k: round(x, 6) if isinstance(x, float) else x for k, x in r.items()}
            )


def compare(left, right):
    counts = Counter()
    for a, b in zip(left, right):
        counts["identical_weights"] += int(a["weights"] == b["weights"])
        counts["faster_steps"] += int(b["seconds"] < a["seconds"])
        for (i, h, y, _), (j, z, w, _) in zip(a["samples"], b["samples"]):
            if i == j:
                counts["same_prompts"] += 1
                counts["same_answers"] += sum(p == q for p, q in zip(y, w))
                counts["same_rewards"] += sum(p == q for p, q in zip(h, z))
    return dict(counts)


def verify_samples(path, records, expected):
    """Tie the labels and token IDs to an independent tokenizer pass."""
    digest = hashlib.sha256()
    answers = hits = 0
    for rec in records:
        for i, h, y, _ in rec["samples"]:
            assert len(h) == len(y) == 4
            for reward, tokens in zip(h, y):
                assert reward in (0, 1) and 1 <= len(tokens) <= 256
                digest.update(json.dumps([i, reward, tokens]).encode())
                answers += 1
                hits += reward
    assert answers == expected
    assert json.loads(path.read_text()) == {
        "answers": answers,
        "hits": hits,
        "sequence_sha256": digest.hexdigest(),
    }


def main(names):
    steps = []
    summary = []
    pairs = {}
    raw = {}
    checks = {}
    baseline_by_engine = {}
    first = None
    reference = None
    settings = {
        "eager": (False, False, "sync"),
        "graph": (True, False, "sync"),
        "priority": (True, True, "sync"),
        "async": (True, True, "async"),
        "pool": (True, True, "pool"),
    }
    for arm in names:
        cfg, data, rows, stats, valid = read(arm)
        assert not cfg.get("paired")
        if arm in settings:
            assert (cfg["graphs"], cfg["adaptive"], cfg["mode"]) == settings[arm]
        common = tuple(
            cfg[k]
            for k in (
                "world",
                "seed",
                "steps",
                "hf_checkpoint",
                "initial",
                "inputs",
                "gpu_fraction",
                "logs",
            )
        )
        if reference is None:
            reference = common
        assert common == reference
        verify_samples(ROOT / arm / "verified.json", data, 2304)
        # Eager and graph replay can round differently. Require identical
        # initial greedy outputs within an engine, and track differences across.
        baseline = baseline_by_engine.setdefault(
            (cfg.get("world", 6), cfg["graphs"]), valid["initial"]
        )
        assert baseline == valid["initial"]
        if first is None:
            first = baseline
        assert [r[:2] for r in first] == [r[:2] for r in baseline]
        checks[arm] = {
            "seed": cfg["seed"],
            "initial_text_changes_vs_first": [
                a[0] for a, b in zip(first, baseline) if a[-1] != b[-1]
            ],
            "initial": sum(r[1] for r in baseline),
            "after": sum(r[1] for r in valid["after"]),
            "won": [a[0] for a, b in zip(baseline, valid["after"]) if a[1] < b[1]],
            "lost": [a[0] for a, b in zip(baseline, valid["after"]) if a[1] > b[1]],
        }
        steps.extend(rows)
        summary.extend(stats)
        for name, previous in raw.items():
            pairs[f"{name} vs {arm}"] = compare(previous, data)
        raw[arm] = data
    save("steps.csv", steps)
    save("summary.csv", summary)
    (ROOT / "checks.json").write_text(
        json.dumps({"validation": checks, "pairs": pairs}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main(sys.argv[1:])
