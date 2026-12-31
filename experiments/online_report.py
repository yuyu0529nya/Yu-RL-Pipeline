"""Audit measured full steps of veRL, synchronous and streamed rollouts."""

import hashlib
import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

from experiments.budget import ARMS, ingest, initial, plan
from experiments.six_report import gpu_busy, read_traces, write

CARDS = [0, 1, 3, 4, 5, 7]


def union(intervals):
    end = 0.0
    total = 0.0
    for a, b in sorted(intervals):
        total += max(0, b - max(a, end))
        end = max(b, end)
    return total


def verl(d):
    scores = [
        json.loads(line) for line in (d / "scores.jsonl").read_text().splitlines()
    ]
    assert [s[0] for s in scores] == [i // 4 for i in range(1536)]
    steps = []
    for k, line in enumerate((d / "steps.txt").read_text().splitlines()):

        def metric(key, line=line):
            return float(
                re.search(re.escape(key) + r":(?:np.float64\()?([\d.eE+-]+)", line)[1]
            )

        assert (
            metric("training/global_step") == k + 1
            and metric("prompt_length/mean") == 768
        )
        hit = [s[1] for s in scores[192 * k : 192 * (k + 1)]]
        assert abs(sum(hit) / 192 - metric("critic/score/mean")) < 1e-6
        mixed = sum(0 < sum(hit[j : j + 4]) < 4 for j in range(0, len(hit), 4))
        steps.append(
            {
                "arm": d.name,
                "rep": 0,
                "step": k + 1,
                "seconds": metric("timing_s/step"),
                "mixed": mixed,
                "hits": sum(hit),
                "gen": metric("timing_s/gen"),
                "decode": metric("timing_s/generate_sequences"),
                "reward": metric("timing_s/reward"),
                "old": metric("timing_s/old_log_prob")
                if "timing_s/old_log_prob:" in line
                else 0.0,
                "update": metric("timing_s/update_actor"),
                "grad": metric("actor/grad_norm"),
                "valid_length": metric("response_length/mean"),
            }
        )
    assert len(steps) == 8 and all(s["grad"] > 0 for s in steps)
    return steps


def live(folder, pilots):
    from tau2_rl_pipeline.sampling import live_plan, observe

    adaptive = folder.name == "focus"
    arms = ("serial", "overlap", "colocate")
    if not adaptive:
        arms += ("serial-all", "overlap-all", "bulk")
    hist = defaultdict(dict)
    seen = defaultdict(set)
    useful = defaultdict(set)
    grouped = defaultdict(list)
    inputs = hashlib.sha256((folder.parent / "rows.json").read_bytes()).hexdigest()
    traces = read_traces(folder)
    for rank in range(6):
        for line in (folder / f"rank{rank}.jsonl").read_text().splitlines():
            row = json.loads(line)
            assert (
                row["gpu"] == CARDS[rank]
                and row["rank"] == rank
                and row["rows"] == inputs
            )
            grouped[row["arm"], row["rep"], row["step"]].append(row)
    assert set(grouped) == {
        (name, rep, k) for name in arms for rep in range(3) for k in range(8)
    }
    steps = []
    prev = {}
    paired = {}
    common_samples = {}
    init = set()
    for (arm, rep, k), rows in grouped.items():
        assert len(rows) == 6
        a, b = rows[0]["before"], rows[0]["after"]
        assert all((r["before"], r["after"]) == (a, b) for r in rows)
        assert all(r["adapter"] == rows[0]["adapter"] for r in rows)
        if k == 0:
            init.add((a, rows[0]["adapter"]))
        else:
            assert prev[arm, rep] == a
        prev[arm, rep] = b
        generated = [g for r in rows if r["gen"] for g in r["batch"]]
        trained = [g for r in rows if r["train"] for g in r["batch"]]
        history = hist[arm, rep]
        expected = (
            live_plan(k, rep, history) if adaptive else list(range(k * 48, k * 48 + 48))
        )
        assert generated == trained and [g[0] for g in generated] == expected
        observe(history, [(g[0], sum(g[-4:])) for g in generated])
        seen[arm, rep].update(expected)
        useful[arm, rep].update(g[0] for g in generated if 0 < sum(g[-4:]) < 4)
        if arm in ("serial", "overlap", "colocate") and k < 4:
            assert pilots.setdefault((arm, rep, k), (generated, a, b)) == (
                generated,
                a,
                b,
            )
        mixed = sum(0 < sum(g[-4:]) < 4 for g in generated)
        assert mixed == sum(r["active"] for r in rows)
        if mixed:
            assert a != b
        if arm != "bulk":
            assert common_samples.setdefault((rep, k), generated) == generated
        if arm.startswith(("serial", "overlap")):
            assert rows[0]["pair_diff"]["max_abs"] == 0
            key = (rep, k)
            assert paired.setdefault(key, (generated, b)) == (generated, b)
        t0 = min(r["start"] for r in rows)
        t1 = max(r["end"] for r in rows)
        events = defaultdict(list)
        for r in rows:
            for label, s, t in r["events"]:
                assert t0 <= s <= t <= t1
                events[label].append((s, t))
        gen, learn = events["rollout"], events["backward"]
        overlap = union(gen) + union(learn) - union(gen + learn)
        if not arm.startswith("overlap"):
            assert abs(overlap) < 1e-5
        steps.append(
            {
                "arm": ("focus-" if adaptive else "") + arm,
                "rep": rep,
                "unique_seen": len(seen[arm, rep]),
                "unique_useful": len(useful[arm, rep]),
                "step": k + 1,
                "seconds": t1 - t0,
                "mixed": mixed,
                "hits": sum(sum(g[-4:]) for g in generated),
                "gen": union(gen),
                "update": union(learn),
                "overlap": overlap,
                "reduce": union(events["reduce_step"]),
                "publish_barrier": t1 - max(r["ready"] for r in rows),
                "busy": gpu_busy(traces, CARDS, t0, t1) if t1 - t0 > 0.26 else None,
                "mib": max(r["peak"] for r in rows),
                "changed": int(a != b),
            }
        )
    assert len(init) == 1 and len(paired) == 24
    return steps


def summarize(steps):
    rows = []
    for arm in dict.fromkeys(s["arm"] for s in steps):
        group = [s for s in steps if s["arm"] == arm]
        for first in (1, 3, 5):
            subset = [s for s in group if s["step"] >= first]
            n = len(subset)
            sec = sum(s["seconds"] for s in subset)
            mixed = sum(s["mixed"] for s in subset)
            stats = {
                "arm": arm,
                "first": first,
                "steps": n,
                "s_step": sec / n,
                "gpu_s_step": 6 * sec / n,
                "gen_tps": 1536 * n / sec,
                "mixed": mixed,
                "mixed_pct": 100 * mixed / (48 * n),
                "mixed_s": mixed / sec,
                "hits_pct": 100 * sum(s["hits"] for s in subset) / (192 * n),
            }
            for key in (
                "gen",
                "decode",
                "old",
                "update",
                "overlap",
                "reduce",
                "publish_barrier",
            ):
                if key in subset[0]:
                    stats[key] = st.mean(s[key] for s in subset)
            if "busy" in subset[0]:
                stats["busy_pct"] = st.mean(
                    s["busy"] for s in subset if s["busy"] is not None
                )
                stats["peak_alloc_mib"] = max(s["mib"] for s in subset)
            rows.append(stats)
    return rows


def budget(folder):
    histories = {a: initial() for a in ARMS}
    seen = defaultdict(set)
    seen_active = defaultdict(set)
    seen_tasks = defaultdict(set)
    tasks = json.loads(Path("results/seven/calls/requests.json").read_text())["train"]
    stats = []
    for k in range(4):
        for arm in ARMS:
            ids = plan(arm, k, histories[arm])
            assert len(set(ids)) == 144
            logs = [
                json.loads((folder / f"{arm}-{k}-{rank}.json").read_text())
                for rank in range(6)
            ]
            sec = max(r["end"] for r in logs) - min(r["start"] for r in logs)
            assert [int(r["gpu"]) for r in logs] == CARDS
            samples = [g for r in logs for g in r["samples"]]
            assert [g["idx"] for g in samples] == [
                i for rank in range(6) for i in ids[rank::6]
            ]
            seen[arm].update(ids)
            ingest(histories[arm], samples)
            mixed = tokens = valid = hits = 0
            for g in samples:
                h = sum(a[-1] for a in g["scores"])
                n = sum(len(s) for s in g["y"])
                assert len(g["y"]) == len(g["old"]) == len(g["scores"]) == 4
                assert all(
                    0 < len(t) == len(p) <= 128 for t, p in zip(g["y"], g["old"])
                )
                tokens += n
                hits += h
                if 0 < h < 4:
                    mixed += 1
                    valid += n
                    seen_active[arm].add(g["idx"])
                    seen_tasks[arm].add(tasks[g["idx"]]["task"])
            stats.append(
                {
                    "arm": arm,
                    "round": k + 1,
                    "seconds": sec,
                    "prompts": 144,
                    "hits": hits,
                    "mixed": mixed,
                    "tokens": tokens,
                    "effective": valid,
                    "groups_s": mixed / sec,
                    "effective_s": valid / sec,
                    "unique_prompts_so_far": len(seen[arm]),
                    "unique_mixed_so_far": len(seen_active[arm]),
                    "mixed_tasks_so_far": len(seen_tasks[arm]),
                }
            )
    return stats


def sampling_summary(stats):
    pilot = json.loads(Path("results/seven/audit.json").read_text())
    rows = []
    for arm in ARMS:
        blocks = [r for r in stats if r["arm"] == arm]
        for count_pilot in (0, 1):
            seconds = (
                sum(r["seconds"] for r in blocks) + count_pilot * pilot["generation_s"]
            )
            mixed = (
                sum(r["mixed"] for r in blocks) + count_pilot * pilot["available_mixed"]
            )
            tokens = (
                sum(r["tokens"] for r in blocks)
                + count_pilot * pilot["generation_tokens"]
            )
            valid = (
                sum(r["effective"] for r in blocks)
                + count_pilot * pilot["tokens_per_pass"]
            )
            total = 576 * (1 + count_pilot)
            rows.append(
                {
                    "arm": arm,
                    "includes_pilot": count_pilot,
                    "groups": total,
                    "seconds": seconds,
                    "mixed": mixed,
                    "mixed_pct": 100 * mixed / total,
                    "mixed_s": mixed / seconds,
                    "total_tokens": tokens,
                    "effective_tokens": valid,
                    "effective_pct": 100 * valid / tokens,
                    "effective_s": valid / seconds,
                }
            )
    return rows


def runs(steps):
    arms = defaultdict(list)
    for row in steps:
        arms[row["arm"], row["rep"]].append(row)
    rows = []
    for (arm, rep), group in arms.items():
        assert [x["step"] for x in group] == list(range(1, 9))
        sec = sum(x["seconds"] for x in group)
        mixed = sum(x["mixed"] for x in group)
        rows.append(
            {
                "arm": arm,
                "rep": rep,
                "seconds": sec,
                "mixed": mixed,
                "mixed_s": mixed / sec,
                "unique": group[-1].get("unique_seen", 384),
                "unique_mixed": group[-1].get("unique_useful", mixed),
            }
        )
    return rows


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    steps = []
    for d in sorted(folder.glob("v[0-9]*")):
        if (d / "steps.txt").is_file():
            steps.extend(verl(d))
    if (folder / "paired").exists():
        pilots = {}
        steps.extend(live(folder / "paired", pilots))
        if (folder / "focus").exists():
            steps.extend(live(folder / "focus", pilots))
    write(folder / "steps.csv", steps)
    write(folder / "runs.csv", runs(steps))
    write(folder / "summary.csv", summarize(steps))
    if (folder / "budget").exists():
        measurements = budget(folder / "budget")
        write(folder / "sampling.csv", measurements)
        write(folder / "yield.csv", sampling_summary(measurements))
    print(len(steps), "online updates checked")
