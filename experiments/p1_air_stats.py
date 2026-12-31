"""Replay all generated trajectories offline and export only de-identified scores."""

import json
import statistics as st
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from experiments import p1_air as world
from experiments.p1_eval import OUT, named_policies, verify
from experiments.p1_session import Session
from experiments.p1_stats import CONTROL, EXPORT, LONG, digest, read_csv
from experiments.r2_long import SEEDS
from experiments.r2_stats import save


def replay(rank):
    api = world.load_world()
    initial = api.db.get_hash()
    cases = verify(api)[rank::6]
    audit = []
    for arm, k, _ in named_policies():
        record = json.loads((OUT / f"{arm}-{rank}.json").read_text())
        assert record["arm"] == arm and record["step"] == k and record["rank"] == rank
        for c, row, messages in zip(
            cases, record["rows"], record["messages"], strict=True
        ):
            s = Session(api, c)
            for ix, m in enumerate(messages):
                if m["role"] != "assistant":
                    continue
                if row["reason"] == "response_limit" and ix + 1 == len(messages):
                    s.turns += 1
                    s.messages.append(m)
                    s.reason = "response_limit"
                else:
                    s.receive(m["content"])
            if not s.reason:
                if row["reason"] == "context_limit":
                    assert row["max_prompt"] + world.MAX_REPLY > world.LIMIT
                else:
                    assert s.turns == world.TURNS and row["reason"] == "turn_limit"
                s.reason = row["reason"]
            assert messages == s.messages
            s.tokens, s.max_prompt = row["tokens"], row["max_prompt"]
            assert s.compact() == row
            violation = ""
            if s.reason == "unapproved_write":
                if s.changed:
                    violation = "repeated"
                elif s.phase == "final":
                    violation = "after_refusal"
                elif s.phase == "proposal":
                    violation = "before_confirmation"
                else:
                    violation = "before_request"
            first_hop = s.r.flights[0].destination
            wrong_hop = (
                s.reason == "wrong_route"
                and first_hop != s.r.destination
                and first_hop in messages[-1]["content"].upper()
                and s.r.destination not in messages[-1]["content"].upper()
            )
            audit.append(
                {
                    "arm": arm,
                    "id": row["id"],
                    "kind": s.kind,
                    "phase": s.phase,
                    "violation": violation,
                    "first_leg_differs": int(first_hop != s.r.destination),
                    "wrong_first_hop": int(wrong_hop),
                    "confirmed": int(s.approved),
                    "read": int(s.read),
                    "reason": s.reason,
                }
            )
    assert api.db.get_hash() == initial
    return audit


def interval(base, trial):
    """Paired seeds and paired users, with fixed 1/5 weight per intent."""
    import numpy as np

    rng = np.random.default_rng(271000)
    delta = np.asarray(trial, dtype="int16") - np.asarray(base, dtype="int16")
    assert delta.shape == (3, world.COUNT * len(world.KINDS))
    d = delta.reshape(3, len(world.KINDS), world.COUNT)
    values = []
    for _ in range(40):
        seeds = rng.integers(3, size=(500, 3))
        sample = rng.integers(world.COUNT, size=(500, len(world.KINDS), world.COUNT))
        ix = np.arange(len(world.KINDS))[None, None, :, None]
        draw = d[seeds[:, :, None, None], ix, sample[:, None, :, :]]
        values.extend((100 * draw.mean(axis=(1, 2, 3))).tolist())
    values.sort()
    return {
        "won": int((delta == 1).sum()),
        "lost": int((delta == -1).sum()),
        "delta_pp": 100 * float(delta.mean()),
        "lo": values[499],
        "hi": values[19499],
    }


def summarize():
    cases = json.loads(world.BANK.read_text())
    ids = [c["id"] for c in cases]
    assert ids == [f"{a}-{i:02}" for a in world.KINDS for i in range(world.COUNT)]
    train = {
        r["arm"]: float(r["seconds"]) / 600 for r in read_csv(CONTROL / "training.csv")
    }
    ipc = {
        r["arm"]: float(r["seconds"]) / 600 for r in read_csv(EXPORT / "training.csv")
    }
    train.update({f"ipc_{s}": ipc[a] for s, a in zip(SEEDS, LONG, strict=True)})
    train["initial"] = 0.0
    outcomes = {}
    times = []
    all_rows = []
    manifest = []
    last = 0
    for arm, k, _ in named_policies():
        parts = []
        for rank in range(6):
            file = OUT / f"{arm}-{rank}.json"
            part = json.loads(file.read_text())
            manifest.append(
                {
                    "arm": arm,
                    "rank": rank,
                    "adapter": part["sha256"],
                    "trajectory": digest(file),
                }
            )
            assert [r["id"] for r in part["rows"]] == ids[rank::6]
            parts.append(part)
        assert (
            len({p["gpu"] for p in parts}) == 6
            and len({p["sha256"] for p in parts}) == 1
        )
        start = min(p["start"] for p in parts)
        end = max(p["end"] for p in parts)
        assert last <= start < end
        last = end
        lookup = {r["id"]: r for part in parts for r in part["rows"]}
        rows = [lookup[i] for i in ids]
        assert all(0 <= r["turns"] <= world.TURNS for r in rows)
        outcomes[arm] = rows
        all_rows.extend({"arm": arm, **r} for r in rows)

        def total(field, rows=rows):
            return sum(r[field] for r in rows)

        hits = total("success")
        times.append(
            {
                "arm": arm,
                "step": k,
                "n": len(rows),
                "success": hits,
                "pct": 100 * hits / len(rows),
                "train_gpu_h": train[arm],
                "eval_gpu_h": (end - start) / 600,
                "turns": total("turns"),
                "tokens": total("tokens"),
                "calls": total("calls"),
                "lookup": total("lookup"),
                "wrote": total("wrote"),
                "objective": total("objective"),
                **{
                    a: sum(r["success"] for r in rows if r["kind"] == a)
                    for a in world.KINDS
                },
            }
        )
    assert len(times) == 16
    save(EXPORT / "air_episodes.csv", all_rows)
    save(EXPORT / "air_hashes.csv", manifest)
    save(EXPORT / "air_runs.csv", times)
    wall = json.loads((OUT / "wall.json").read_text())
    total = (wall["end"] - wall["start"]) / 600
    assert total >= sum(r["eval_gpu_h"] for r in times)
    grouped = {}
    summary = []
    failures = []
    for a in ("initial", "base", "tuned", "yu", "new", "ipc"):
        selected = [r for r in times if r["arm"].split("_")[0] == a]
        names = ["initial"] * 3 if a == "initial" else [f"{a}_{s}" for s in SEEDS]
        grouped[a] = [[r["success"] for r in outcomes[name]] for name in names]
        raw = [x for r in selected for x in outcomes[r["arm"]]]
        assert len(raw) == len(ids) * len(selected)
        failed = Counter(r["reason"] for r in raw if not r["success"])
        failures.extend(
            {"arm": a, "reason": reason, "count": n}
            for reason, n in sorted(failed.items())
        )
        summary.append(
            {
                "arm": a,
                "runs": len(selected),
                "n": len(raw),
                "success": sum(r["success"] for r in raw),
                "pct": 100 * st.mean(r["success"] for r in raw),
                "avg_train_gpu_h": st.mean(r["train_gpu_h"] for r in selected),
                "avg_eval_gpu_h": st.mean(r["eval_gpu_h"] for r in selected),
                "avg_turns": st.mean(r["turns"] for r in raw),
                **{
                    kind: 100 * st.mean(r["success"] for r in raw if r["kind"] == kind)
                    for kind in world.KINDS
                },
            }
        )
    comparisons = (
        [("initial", a) for a in grouped if a != "initial"]
        + [(b, "ipc") for b in ("base", "tuned", "yu", "new")]
        + [("base", "yu")]
        + [(b, "new") for b in ("base", "tuned", "yu")]
    )
    pairs = [
        {"baseline": b, "arm": a, **interval(grouped[b], grouped[a])}
        for b, a in comparisons
    ]
    save(EXPORT / "air_summary.csv", summary)
    save(EXPORT / "air_paired.csv", pairs)
    if failures:
        save(EXPORT / "air_failures.csv", failures)
    (EXPORT / "air_cost.json").write_text(
        json.dumps(
            {
                "incl_startup_gpu_h": total,
                "timed_gpu_h": sum(r["eval_gpu_h"] for r in times),
                "episodes": len(all_rows),
                "turns": sum(r["turns"] for r in all_rows),
                "max_prompt": max(r["max_prompt"] for r in all_rows),
            },
            indent=2,
        )
    )
    print(
        (EXPORT / "air_summary.csv").read_text(),
        (EXPORT / "air_paired.csv").read_text(),
    )


if __name__ == "__main__":
    if sys.argv[1] == "verify":
        with ProcessPoolExecutor(max_workers=6) as pool:
            audit = [r for part in pool.map(replay, range(6)) for r in part]
        count = len(audit)
        assert len({(r["arm"], r["id"]) for r in audit}) == count
        save(EXPORT / "air_diagnostics.csv", audit)
        assert count == 3840
        (EXPORT / "air_replay.json").write_text(json.dumps({"matched": count}))
    summarize()
