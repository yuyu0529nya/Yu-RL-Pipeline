"""Audit offline interactions and compute paired task and cost comparisons."""

import json
import statistics as st
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiments import p1_air as world
from experiments.p15_air import ARMS, EXTRA, KINDS, TEST, FlightSession, N
from experiments.p15_eval import RAW, policies
from experiments.p15_stats import OUT, SEEDS, digest, read_csv
from experiments.r2_stats import save


def verify(rank):
    api = world.load_world()
    baseline = api.db.get_hash()
    cases = json.loads(TEST.read_text())[rank::6]
    rows = []
    runs = []
    for name, p in policies():
        file = RAW / f"{name}-{rank}.json"
        record = json.loads(file.read_text())
        assert record["name"] == name and rank == record["rank"]
        assert record["sha256"] == digest(p / "adapter_model.safetensors")
        runs.append(
            {
                "name": name,
                "rank": rank,
                "gpu": record["gpu"],
                "start": record["start"],
                "end": record["end"],
                "trajectory": digest(file),
                "adapter": record["sha256"],
            }
        )
        for case, ep, messages in zip(
            cases, record["rows"], record["messages"], strict=True
        ):
            s = FlightSession(api, case)
            for i, m in enumerate(messages):
                if m["role"] != "assistant":
                    continue
                if ep["reason"] == "response_limit" and i + 1 == len(messages):
                    s.messages.append(m)
                    s.turns += 1
                    s.reason = "response_limit"
                else:
                    s.receive(m["content"])
            if not s.reason:
                if ep["reason"] == "context_limit":
                    assert ep["max_prompt"] + world.MAX_REPLY > world.LIMIT
                else:
                    assert s.turns == world.TURNS and ep["reason"] == "turn_limit"
                s.reason = ep["reason"]
            s.tokens = ep["tokens"]
            s.max_prompt = ep["max_prompt"]
            assert messages == s.messages and ep == s.compact()
            premature = s.reason == "unapproved_write" and s.phase == "proposal"
            first = s.r.flights[0].destination
            wrong_hop = (
                s.reason == "wrong_route"
                and first != s.r.destination
                and first in messages[-1]["content"].upper()
                and s.r.destination not in messages[-1]["content"].upper()
            )
            rows.append(
                {
                    "name": name,
                    **ep,
                    "early": int(premature),
                    "wrong_hop": int(wrong_hop),
                    "approved": int(s.approved),
                }
            )
    assert api.db.get_hash() == baseline
    return rows, runs


def interval(x, y):
    import numpy as np

    rng = np.random.default_rng(271000)
    diff = np.array(y, dtype="int16") - np.array(x, dtype="int16")
    d = diff.reshape(3, len(KINDS), N)
    draws = []
    for _ in range(40):
        seeds = rng.integers(3, size=(500, 3))
        users = rng.integers(N, size=(500, len(KINDS), N))
        ix = np.arange(len(KINDS))[None, None, :, None]
        draws.extend(
            (
                100
                * d[seeds[:, :, None, None], ix, users[:, None, :, :]].mean(
                    axis=(1, 2, 3)
                )
            ).tolist()
        )
    draws.sort()
    return {
        "won": int((diff == 1).sum()),
        "lost": int((diff == -1).sum()),
        "delta_pp": 100 * diff.mean(),
        "lo": draws[499],
        "hi": draws[19499],
    }


def main():
    with ProcessPoolExecutor(max_workers=6) as pool:
        groups = list(pool.map(verify, range(6)))
    rows = [r for g, _ in groups for r in g]
    traces = [r for _, g in groups for r in g]
    assert len(rows) == len({(r["name"], r["id"]) for r in rows}) == 5520
    save(OUT / "episodes.csv", rows)
    save(OUT / "trace_hashes.csv", traces)
    times = {
        r["arm"]: float(r["seconds"]) / 600
        for r in read_csv(Path("results/r2/p4/training.csv"))
    }
    for path, key in (
        (OUT / "training.csv", "mix"),
        (OUT / "det_training.csv", "det"),
        (OUT / "bat_training.csv", "bat"),
        (Path("results/p1/report/training.csv"), "ipc"),
    ):
        for r in read_csv(path):
            if r["arm"].startswith(key):
                times[f"{key}_{271000 + int(r['arm'][3:])}"] = float(r["seconds"]) / 600
    added = {
        r["arm"] + "_" + r["seed"]: float(r["gpu_h"])
        for r in read_csv(OUT / "sft_runs.csv")
    }
    order = [f"test-{k}-{i:02}" for k in KINDS for i in range(N)]
    matrices = {}
    costs = {}
    perrun = []
    grouped = []
    episodes = {}
    last = 0
    for name, _ in policies():
        parts = [r for r in traces if r["name"] == name]
        assert len({r["gpu"] for r in parts}) == 6
        start = min(r["start"] for r in parts)
        end = max(r["end"] for r in parts)
        assert last <= start < end
        last = end
        samples = {r["id"]: r for r in rows if r["name"] == name}
        assert set(samples) == set(order)
        episodes[name] = [samples[i]["success"] for i in order]
        arm = name.removeprefix("post_")
        pre = 0 if arm.startswith("initial") else times[arm]
        post = added[arm] if name.startswith("post_") else 0
        r = {
            "name": name,
            "hits": sum(episodes[name]),
            "grpo_h": pre,
            "sft_h": post,
            "train_h": pre + post,
            "eval_h": (end - start) / 600,
        }
        perrun.append(r)
        costs[name] = r
    save(OUT / "eval_runs.csv", perrun)
    failures = []
    for label in [*ARMS, *EXTRA, *["post_" + a for a in ARMS]]:
        keys = [f"{label}_{s}" if label != "initial" else "initial" for s in SEEDS]
        matrices[label] = [episodes[k] for k in keys]
        trials = [r for r in rows if r["name"] in keys]
        counts = Counter(r["reason"] for r in trials)
        for reason, n in counts.items():
            failures.append({"arm": label, "reason": reason, "count": n})
        summary = {
            "arm": label,
            "n": len(trials),
            "hits": counts["success"],
            "pct": 100 * counts["success"] / len(trials),
            "train_h": st.mean(costs[k]["train_h"] for k in keys),
            "eval_h": st.mean(costs[k]["eval_h"] for k in keys),
            "early": sum(r["early"] for r in trials),
            "unapproved": counts["unapproved_write"],
            "wrong_hop": sum(r["wrong_hop"] for r in trials),
        }
        summary.update(
            {
                intent: sum(r["success"] for r in trials if r["kind"] == intent)
                for intent in KINDS
            }
        )
        grouped.append(summary)
    save(OUT / "eval_summary.csv", grouped)
    save(OUT / "failures.csv", failures)
    pairs = (
        [(a, "mix") for a in ("base", "tuned", "new", "ipc", "yu", "initial")]
        + [(a, "post_" + a) for a in ARMS]
        + [
            (a, "post_mix")
            for a in (
                "post_initial",
                "post_base",
                "post_tuned",
                "post_new",
                "base",
                "tuned",
            )
        ]
    )
    pairs += [(a, "det") for a in ("mix", "new", "base", "tuned", "ipc")]
    pairs += [
        (a, "post_det")
        for a in (
            "post_mix",
            "post_initial",
            "post_base",
            "post_tuned",
            "post_new",
            "base",
            "tuned",
        )
    ]
    pairs += [
        (a, "bat") for a in ("det", "mix", "new", "base", "tuned", "ipc", "initial")
    ]
    pairs += [
        (a, "post_bat")
        for a in (
            "post_det",
            "post_mix",
            "post_initial",
            "post_base",
            "post_tuned",
            "post_new",
            "base",
            "tuned",
        )
    ]
    diffs = [
        {"reference": a, "candidate": b, **interval(matrices[a], matrices[b])}
        for a, b in pairs
    ]
    save(OUT / "effects.csv", diffs)
    wall = json.loads((RAW / "wall.json").read_text())
    totals = {
        "verified": len(rows),
        "turns": sum(r["turns"] for r in rows),
        "max_prompt": max(r["max_prompt"] for r in rows),
        "eval_h": (wall["ended"] - wall["started"]) / 600,
        "timed_h": sum(r["eval_h"] for r in perrun),
    }
    (OUT / "eval_cost.json").write_text(json.dumps(totals, indent=2))
    print(totals)
    print((OUT / "eval_summary.csv").read_text())
    print((OUT / "effects.csv").read_text())


if __name__ == "__main__":
    main()
