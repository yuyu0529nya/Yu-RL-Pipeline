"""Recompute P3-2 metrics and numeric checks from de-identified CPU-only CSVs."""

import argparse
import itertools
import math
import re
import statistics as st
from collections import Counter, defaultdict

from experiments.p23_plan import sha
from experiments.p26_stats import p95
from experiments.p27_task import read
from experiments.p32_compact import TESTED
from experiments.p32_plan import (
    DIAGNOSTICS,
    GPUS,
    OUT,
    PRIMARY,
    SOURCE,
    STABLE,
    STEPS,
    protocol,
)
from experiments.p211_data import orders, rows
from experiments.p211_report import aggregate, check_block, frozen, render


def by(records, key):
    out = defaultdict(list)
    for r in records:
        out[r[key]].append(r)
    return out


def hashed(value):
    return bool(re.fullmatch("[a-f0-9]{64}", value))


def gradients(data):
    original = {
        (int(r["step"]), int(r["slot"]))
        for r in rows("train_groups", SOURCE)
        if r["arm"] == "yu" and r["world"] == "6" and r["effective"] == "1"
    }
    totals = []
    assert set(by(data, "scope")) == {"probe", "all_grad"}
    for scope, items in by(data, "scope").items():
        batches = by(items, "mode")
        index = lambda r: (int(r["step"]), int(r["slot"]))
        dense = {index(r): r for r in batches["dense"]}
        if scope == "all_grad":
            assert set(dense) == original and set(batches) == {"dense", "mlp"}
        else:
            assert len(dense) == 12 and set(dense) <= original and len(batches) == 6
        for mode, part in batches.items():
            assert len(part) == len(dense) and {index(r) for r in part} == set(dense)
            n = 0
            for r in part:
                ref = dense[index(r)]
                assert hashed(r["adapter"]) and hashed(r["grad_sha"])
                assert all(
                    r[k] == ref[k] for k in ["rank", "adapter", "length", "longest"]
                )
                n += int(r["mismatch"])
                assert (ref["grad_sha"] == r["grad_sha"]) == (int(r["mismatch"]) == 0)
            if scope == "all_grad":
                assert n == 0 and all(int(r["length"]) in TESTED for r in part)
            totals.append(
                {
                    "scope": scope,
                    "mode": mode,
                    "groups": len(part),
                    "elements": len(part) * 2523136,
                    "different": n,
                    "unequal_groups": sum(int(r["mismatch"]) > 0 for r in part),
                    "mean_s": st.mean(float(r["seconds"]) for r in part),
                    "worst_rel": max(float(r["relative"]) for r in part),
                }
            )
    return totals


def utilization(parts):
    n = sum(int(t["samples"]) for t in parts)
    assert n > 0
    return sum(int(t["busy_sum"]) for t in parts) / n


def gpu_summary(name, points, monitor):
    devices = GPUS.split(",")
    assert len(points) == 6 * (STEPS * 3 + 1) and set(by(points, "gpu")) == set(devices)
    job = [r for r in points if r["phase"] == "job"]
    assert math.isclose(utilization(job), float(monitor["job_busy"]))
    assert max(int(r["peak_mb"]) for r in job) / 1024 == float(monitor["peak_gib"])
    for gpu, part in by(points, "gpu").items():
        assert {(r["phase"], int(r["step"])) for r in part} == {
            ("job", 0),
            *(
                (p, k)
                for k in range(1, STEPS + 1)
                for p in ("gen", "tail", "reduce_publish")
            ),
        }
        loop = [r for r in part if r["phase"] != "job"]
        assert all(0 <= int(r["busy_sum"]) <= 100 * int(r["samples"]) for r in part)
        assert all(
            int(r["samples"]) > 0 for r in loop if r["phase"] != "reduce_publish"
        )
        assert sum(int(r["samples"]) for r in loop) < int(part[0]["samples"])
        yield {
            "job": name,
            "gpu": gpu,
            "loop_busy": utilization(loop),
            "job_busy": utilization(part[:1]),
            "gen_busy": utilization([r for r in loop if r["phase"] == "gen"]),
            "tail_busy": utilization([r for r in loop if r["phase"] == "tail"]),
            "peak_gib": int(part[0]["peak_mb"]) / 1024,
        }


def tail_lanes(step, tasks):
    """Only count the part of a backward interval after the last rollout.

    The remaining wall time includes dispatch, gradient packing and returns.
    A gap in these intervals is not a measurement of device idleness.
    """
    gen, duration = float(step["gen"]), float(step["tail"])
    end = gen + duration
    lanes = [[] for _ in range(6)]
    for t in tasks:
        i = int(t["rank"])
        a, b = float(t["begin"]), float(t["end"])
        assert 0 <= i < 6 and 0 <= a <= b <= end + 1e-6
        if b > gen:
            lanes[i].append((max(a, gen), min(b, end)))
    for i, intervals in enumerate(lanes):
        last, work = gen, 0.0
        for a, b in sorted(intervals):
            assert last <= a <= b
            work += b - a
            last = b
        gap = max(0.0, duration - work)
        trailing = end - last
        assert -1e-6 <= trailing <= gap + 1e-6
        yield {
            "job": step["job"],
            "step": step["step"],
            "rank": i,
            "tail_s": duration,
            "tasks_in_tail": len(intervals),
            "tail_work_s": work,
            "tail_gap_s": gap,
            "after_last_task_s": trailing,
        }


def timeline(step, clock, tasks, mode):
    gen, tail, seconds = map(float, (step["gen"], step["tail"], step["seconds"]))
    reduce, publish = float(clock["reduce"]), float(clock["publish"])
    assert hashed(clock["weights"]) and hashed(clock["adapter"])
    assert math.isclose(seconds, gen + tail + reduce + publish)
    ends = [float(clock[f"finish{i}"]) for i in range(6)]
    assert all(0 <= float(clock[f"start{i}"]) <= ends[i] <= gen for i in range(6))
    expected = [
        j for j in range(24) if len(set(step["rewards"][4 * j : 4 * j + 4])) > 1
    ]
    owners = [int(t["slot"]) for t in tasks if t["owner"] == "1"]
    assert sorted(owners) == expected and len(owners) == int(step["mixed"])
    current = Counter()
    busy = overlap = shared = width = same = wait = 0
    ranks = [[] for _ in range(6)]
    for t in tasks:
        d, j = int(t["rank"]), int(t["slot"])
        i = int(t["source"])
        assert 0 <= d < 6 and j // 4 == i and j in expected
        a, b, c = float(t["begin"]), float(t["end"]), float(t["ready"])
        assert c <= ends[i] and 0 <= c <= a <= b <= gen + tail + 1e-6
        if mode != "legacy":
            assert int(t["shards"]) == 1 and c <= float(t["launch"]) <= a
            assert int(t["depth"]) >= 1 and int(t["remaining"]) <= int(mode == "early")
        if mode == "local":
            assert d == i
        if mode == "barrier":
            assert a >= max(ends) - 1e-6
        if mode != "early":
            assert a >= ends[d] - 1e-6
        ranks[d].append((a, b))
        current[j] += 1
        busy += b - a
        overlap += max(0, min(gen, b) - a)
        shared += max(0, min(ends[d], b) - a)
        if int(t["owner"]):
            wait += a - c
            width += int(t["mlp_width"])
            same += d == i
    for rank in ranks:
        rank.sort()
        assert all(e <= s for (_, e), (s, _) in itertools.pairwise(rank))
    assert all(current[int(t["slot"])] == int(t["shards"]) for t in tasks)
    assert 0 <= shared <= overlap <= busy + 1e-7
    return {
        "job": step["job"],
        "step": step["step"],
        "tail": tail,
        "gen": gen,
        "seconds": seconds,
        "reduce": reduce,
        "publish": publish,
        "busy_s": busy,
        "overlap_s": overlap,
        "same_gpu_s": shared,
        "finish_spread": max(ends) - min(ends),
        "migrated": len(expected) - same,
        "groups": len(expected),
        "mlp_positions": width,
        "queue_s": wait,
    }


def summary(name, jobs, data):
    batch = lambda k: [r for j in jobs for r in data[k][j]]
    steps = batch("steps")
    monitors = batch("monitors")
    times = batch("timeline")
    points = by(batch("telemetry"), "phase")
    loop = points["gen"] + points["tail"] + points["reduce_publish"]
    stats = aggregate(steps, monitors, steps[0]["seed"] if len(jobs) == 1 else "all")

    def total(k):
        return sum(r[k] for r in times)

    n = len(times)
    assert n == len(steps) == len(jobs) * STEPS
    lanes = batch("lanes")
    assert len(lanes) == 6 * n
    work = st.mean(r["tail_work_s"] for r in lanes)
    gap = st.mean(r["tail_gap_s"] for r in lanes)
    assert math.isclose(work + gap, total("tail") / n, abs_tol=1e-6)
    assert math.isclose(
        6 * work, (total("busy_s") - total("overlap_s")) / n, abs_tol=1e-6
    )
    return {
        "job": name,
        **stats,
        "tail": total("tail") / n,
        "tail_work_per_rank_s": work,
        "tail_gap_per_rank_s": gap,
        "after_last_task_s": st.mean(r["after_last_task_s"] for r in lanes),
        "p95_tail": p95([r["tail"] for r in times]),
        "reduce": total("reduce") / n,
        "publish": total("publish") / n,
        "loop_busy": utilization(loop),
        "gen_busy": utilization(points["gen"]),
        "tail_busy": utilization(points["tail"]),
        "backward_gpu_s": total("busy_s") / n,
        "overlap_gpu_s": total("overlap_s") / n,
        "overlap_fraction": total("overlap_s") / total("busy_s"),
        "same_gpu_s": total("same_gpu_s") / n,
        "finish_spread": total("finish_spread") / n,
        "migrated": total("migrated"),
        "mean_mlp_width": total("mlp_positions") / stats["mixed"],
        "queue_s": total("queue_s") / stats["mixed"],
        "loop_samples": sum(int(r["samples"]) for r in loop),
    }


def comparison(a, b, scope):
    x = {"before": a["job"], "after": b["job"], "scope": scope}
    for key in ("tok_s", "job_tok_s", "effective_s", "answers_s"):
        x[key + "_gain"] = b[key] / a[key] - 1
    for key in (
        "p95",
        "mean",
        "gen",
        "tail",
        "p95_tail",
        "gpu_h",
        "job_gpu_h",
        "backward_gpu_s",
    ):
        x[key + "_reduction"] = 1 - b[key] / a[key]
    for key in ("job_busy", "loop_busy", "tail_busy", "gen_busy"):
        x[key + "_pp"] = b[key] - a[key]
    for key in ("length", "peak_gib", "overlap_gpu_s", "mixed", "seconds"):
        x[key + "_delta"] = b[key] - a[key]
    return x


def pair(data, a, b):
    def pairs(key):
        return zip(data[key][a], data[key][b], strict=True)

    x = Counter()
    for r, s in pairs("answers"):
        assert all(r[k] == s[k] for k in ("step", "slot", "idx", "answer"))
        x.update(answers=1, same_answer=int(r["sha"] == s["sha"]))
    for r, s in pairs("steps"):
        assert all(r[k] == s[k] for k in ("step", "lr", "seed"))
        x.update(
            steps=1,
            same_rewards=sum(
                a == b for a, b in zip(r["rewards"], s["rewards"], strict=True)
            ),
            same_grad_norm=int(r["grad"] == s["grad"]),
            faster=int(float(s["seconds"]) < float(r["seconds"])),
            lower_tail=int(float(s["tail"]) < float(r["tail"])),
        )
    for r, s in pairs("clocks"):
        x.update(
            same_weights=int(r["weights"] == s["weights"]),
            same_file=int(r["adapter"] == s["adapter"]),
        )
    return {"before": a, "after": b, **x}


def tables():
    frozen(True)
    p = read(OUT / "protocol.json")
    assert p == protocol("mlp")
    jobs = p["jobs"]

    def load(key):
        d = by(rows(key, OUT), "job")
        assert set(d) == set(jobs)
        return d

    data = {
        k: load(k)
        for k in [
            "steps",
            "train_groups",
            "monitors",
            "clocks",
            "answers",
            "tasks",
            "hashes",
            "strata",
            "snapshots",
            "telemetry",
        ]
    }
    mix = rows("mix")
    sequence = orders()
    per_gpu = []
    data["timeline"] = defaultdict(list)
    data["lanes"] = defaultdict(list)
    for name, spec in jobs.items():
        (mon,) = data["monitors"][name]
        assert (
            mon["devices"] == GPUS
            and -1 < int(mon["end"]) - int(mon["start"]) - float(mon["monitor_s"]) < 20
        )
        assert all(hashed(r["sha"]) for r in data["hashes"][name])
        block = data["steps"][name]
        gg = data["train_groups"][name]
        order = sequence[spec["seed"]]
        check_block(block, mon, gg, order, mix, STEPS)
        checks = by(data["snapshots"][name], "step")
        assert set(checks) == {"20", "24"}
        per_gpu.extend(gpu_summary(name, data["telemetry"][name], mon))
        tasks = by(data["tasks"][name], "step")
        answers = by(data["answers"][name], "step")
        assert set(tasks) <= set(answers) == {str(k) for k in range(1, 25)}
        for r, t, q in zip(
            block, data["clocks"][name], data["strata"][name], strict=True
        ):
            k = r["step"]
            assert (
                int(r["world"]) == 6
                and int(r["seed"]) == spec["seed"]
                and k == t["step"] == q["step"]
            )
            assert (
                int(q["requests"]) == 96
                and 0 <= int(q["changed"]) <= int(q["applied"]) <= 96
            )
            if k in checks:
                assert checks[k][0]["adapter"] == t["adapter"]
            costs = tasks[k]
            assert all(
                int(v["mlp_width"])
                == (
                    int(v["width"])
                    if spec["kernel"] == "mlp" and v["shards"] == "1"
                    else 2816
                )
                for v in costs
            )
            data["timeline"][name].append(timeline(r, t, costs, spec["scheduler"]))
            data["lanes"][name].extend(tail_lanes(r, costs))
            assert len(answers[k]) == 96 and sum(
                int(a["tokens"]) for a in answers[k]
            ) == int(r["tokens"])
            for n, action in enumerate(answers[k]):
                slot = n // 4
                assert (int(action["slot"]), int(action["answer"])) == (
                    slot,
                    n % 4,
                ) and hashed(action["sha"])
                assert (
                    int(action["idx"]) == order[24 * (int(k) - 1) + slot]
                    and 0 < int(action["tokens"]) <= 1280
                )
    stats = {name: summary(name, [name], data) for name in jobs}
    pooled = {
        k: summary(k, names, data) for k, names in zip(["base", "pool"], zip(*PRIMARY))
    }
    pooled.update(
        {
            k + "_both": summary(k + "_both", [k, k + "_r"], data)
            for k in ("ref", "dynamic")
        }
    )
    contrasts = [(a, b, "primary") for a, b in PRIMARY] + DIAGNOSTICS
    all_stats = {**stats, **pooled}
    differences = [
        comparison(all_stats[a], all_stats[b], scope)
        for a, b, scope in [
            *contrasts,
            ("base", "pool", "primary, all seeds"),
            ("ref_both", "dynamic_both", "stable, both orders"),
        ]
    ]
    all_pairs = list(
        dict.fromkeys(
            [(a, b) for a, b, _ in contrasts]
            + [("ref", b) for b in STABLE if b != "ref"]
        )
    )
    return {
        "training": list(stats.values()),
        "pooled": list(pooled.values()),
        "comparison": differences,
        "agreement": [pair(data, a, b) for a, b in all_pairs],
        "timeline": [r for name in jobs for r in data["timeline"][name]],
        "lanes": [r for name in jobs for r in data["lanes"][name]],
        "gpu": per_gpu,
        "gradient_summary": gradients(rows("gradients", OUT)),
    }


def report(verify):
    assert __debug__

    def emit(name, text):
        path = OUT / name
        if verify:
            assert path.read_bytes() == text.encode(), name
        else:
            path.write_text(text)

    for k, v in tables().items():
        emit(k + ".csv", render(v))
    emit(
        "checks.sha256",
        "".join(
            f"{sha(p)}  {p.name}\n"
            for p in sorted(OUT.iterdir())
            if p.suffix in (".csv", ".json")
        ),
    )
    print("P3-2 replayed", OUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    report(parser.parse_args().verify)
