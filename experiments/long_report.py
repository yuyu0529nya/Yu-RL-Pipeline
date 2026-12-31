"""Validate samples, timings and optimizer progress. Standard library only."""

import csv
import hashlib
import json
import math
import re
import statistics as stats
import sys
from datetime import datetime, timezone
from pathlib import Path

root = Path("results/long")


def records(path):
    return list(map(json.loads, path.read_text().splitlines()))


def overlap(gens, updates):
    # Measure the union across workers on a single monotonic host clock.
    spans = sorted(
        (max(a, x), min(b, y))
        for a, b in gens
        for x, y, n in updates
        if n and max(a, x) < min(b, y)
    )
    end = duration = 0.0
    for a, b in spans:
        duration += max(0.0, b - max(a, end))
        end = max(end, b)
    return duration


def read(d, count=8, audited=None):
    is_verl = (d / "steps.txt").exists()
    is_slime = (d / "weights.txt").exists()
    if is_verl:
        scores = records(d / "rewards.jsonl") if audited is None else audited
        lines = (d / "steps.txt").read_text().splitlines()
    else:
        scores = records(d / "scores.jsonl") if audited is None else audited
        lines = records(d / "steps.jsonl")
        if is_slime:
            versions = (d / "weights.txt").read_text().splitlines()
            assert [int(x.split()[0]) for x in versions] == list(range(count + 1))
            assert len({x.split()[1] for x in versions}) == count + 1
            norms = [
                float(s.split()[-1]) for s in (d / "grads.txt").read_text().splitlines()
            ]
            assert len(norms) == count
        else:
            assert len({r["weights"] for r in lines}) == count
    assert len(lines) == count and [s[0] for s in scores] == [
        i // 4 for i in range(96 * count)
    ]
    result = []
    for k, r in enumerate(lines):
        samples = scores[96 * k : 96 * (k + 1)]
        hits = [s[1] for s in samples]
        assert set(hits) <= {0, 1}
        mixed = sum(0 < sum(hits[j : j + 4]) < 4 for j in range(0, 96, 4))
        rec = {
            "arm": d.name,
            "step": k + 1,
            "hits": sum(hits),
            "mixed": mixed,
            "old": 0.0,
            "publish": 0.0,
        }
        rec["overlap"] = 0.0
        if is_verl:

            def val(key, line=r):
                return float(
                    re.search(
                        re.escape(key) + r":(?:np.float64\()?([0-9.eE+-]+)", line
                    )[1]
                )

            assert (
                val("training/global_step") == k + 1
                and val("prompt_length/mean") == 768
            )
            assert round(val("critic/score/mean") * 96) == sum(hits)
            if "yu/mixed:" in r:
                assert val("yu/mixed") == mixed
            rec.update(
                seconds=val("timing_s/step"),
                tokens=round(val("response_length/mean") * 96),
                capped=round(val("response_length/clip_ratio") * 96),
                gen=val("timing_s/gen"),
                old=val("timing_s/old_log_prob")
                if "timing_s/old_log_prob:" in r
                else 0.0,
                train=val("timing_s/update_actor"),
                grad=val("actor/grad_norm"),
            )
        else:
            assert r["step"] == k + 1
            lengths = [s[2] for s in samples]
            assert all(0 < n <= 256 for n in lengths)
            rec.update(
                seconds=r["seconds"],
                tokens=sum(lengths),
                capped=lengths.count(256),
                gen=r["gen"],
                publish=r["publish"],
            )
            if is_slime:
                old = json.loads((d / "trace.json").read_text())["old"][k]
                assert 0 < old < r["train"]
                rec.update(old=old, train=r["train"] - old, grad=norms[k])
            else:
                assert sum(n for a, b, n in r["backwards"]) == mixed
                assert len(r["generations"]) == len(r["backwards"]) == 6
                rec["overlap"] = overlap(r["generations"], r["backwards"])
                assert r["mode"] != "serial" or rec["overlap"] == 0
                rec.update(train=r["tail"] + r["reduce"], grad=r["grad"])
        assert math.isfinite(rec["grad"]) and (rec["grad"] > 0 or mixed == 0)
        result.append(rec)
    return result


def gpu(d, rows):
    with (d / "gpu.csv").open() as f:
        samples = [r for r in csv.reader(f) if len(r) == 5]
    assert {int(r[1]) for r in samples} == {0, 1, 3, 4, 5, 7}
    trace = json.loads((d / "trace.json").read_text())
    end = trace["mtime"] + trace["tail"]
    start = end - sum(r["seconds"] for r in rows)

    def ts(r):
        return (
            datetime.strptime(r[0], "%Y/%m/%d %H:%M:%S.%f")
            .replace(tzinfo=timezone.utc)
            .timestamp()
        )

    active = [r for r in samples if start <= ts(r) <= end]
    assert (
        len(active) > 6 * (end - start) * 3.5
        and ts(samples[0]) < start
        and ts(samples[-1]) >= end - 0.5
    )
    return (
        max(int(r[3]) for r in samples),
        stats.mean(int(r[2]) for r in samples),
        stats.mean(int(r[2]) for r in active),
    )


def summary(rows, peak, busy, active):
    def total(key):
        return sum(r[key] for r in rows)

    n = len(rows)
    t = total("seconds")
    tokens = total("tokens")
    mixed = total("mixed")
    return {
        "arm": rows[0]["arm"],
        "steps": n,
        "seconds": t,
        "seconds_per_step": t / n,
        "responses_s": 96 * n / t,
        "tokens": tokens,
        "tokens_s": tokens / t,
        "mean_length": tokens / (96 * n),
        "at_limit_pct": 100 * total("capped") / (96 * n),
        "hits": total("hits"),
        "hit_pct": 100 * total("hits") / (96 * n),
        "mixed": mixed,
        "mixed_pct": 100 * mixed / (24 * n),
        "mixed_s": mixed / t,
        "useful_responses_s": 4 * mixed / t,
        "gen_s": total("gen") / n,
        "old_s": total("old") / n,
        "train_s": total("train") / n,
        "overlap_s": total("overlap") / n,
        "publish_s": total("publish") / n,
        "job_peak_MiB": peak,
        "job_busy_pct": busy,
        "window_busy_pct": active,
    }


def save(name, rows):
    with (root / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}
            )


if __name__ == "__main__":
    assert (
        hashlib.sha256((root / "rows.json").read_bytes()).hexdigest()
        == (root / "inputs.sha256").read_text().split()[0]
    )
    steps = []
    totals = []
    for arm in sys.argv[1:]:
        d = root / arm
        result = read(d)
        steps.extend(result)
        totals.extend(summary(rows, *gpu(d, rows)) for rows in [result, result[2:]])
    save("steps.csv", steps)
    save("summary.csv", totals)
