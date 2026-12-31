"""Audit real training traces, enforce stage gates and export compact metrics."""

import csv
import json
import math
import os
import re
import statistics as st
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from experiments.framework_export import score
from experiments.long_report import overlap, read, records
from experiments.r2_inputs import make
from tau2_rl_pipeline.online_plan import observe, stratified

ROOT = Path("results/r2")
LOG = Path("long/r2")


def save(path, data):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def gpu(d, intervals):
    with (d / "gpu.csv").open() as f:
        rows = [r for r in csv.reader(f) if len(r) == 5]
    assert {int(r[1]) for r in rows} == {0, 1, 3, 4, 5, 7}
    stamps = {}
    for r in rows:
        if r[0] not in stamps:
            stamps[r[0]] = (
                datetime.strptime(r[0], "%Y/%m/%d %H:%M:%S.%f")
                .replace(tzinfo=timezone.utc)
                .timestamp()
            )
    spans = iter(sorted(intervals))
    a, b = next(spans)
    usage = []
    for r in rows:
        t = stamps[r[0]]
        while t > b:
            a, b = next(spans, (math.inf, math.inf))
        if a <= t <= b:
            usage.append(float(r[2]))
    assert len(usage) > sum(b - a for a, b in intervals) * 6 * 2
    return max(int(r[3]) for r in rows) / 1024, st.mean(usage)


def mask_check(y, close):
    stop = {151643, 151645}
    if close:
        stop.add(151658)
    assert 1 <= len(y) <= 256 and not stop.intersection(y[:-1])
    assert len(y) == 256 or y[-1] in stop


def tv(counts):
    total = sum(counts.values())
    return sum(abs(counts[i] / total - 1 / 192) for i in range(192)) / 2


def metrics(name, n, seed, close, variant=None):
    d = ROOT / name
    train = json.loads(Path("results/long/rows.json").read_text())["train"]
    meta = json.loads((LOG / (name + ".json")).read_text())
    native = (d / "steps.txt").exists()
    order = make(n, seed)
    rows = []
    spans = []
    counts = Counter()
    weighted = Counter()
    weights = []
    history = {}
    selections = []
    if native:
        raw = records(d / "scores.jsonl")
        assert len(raw) == n * 96
        for i, (slot, hit, text) in enumerate(raw):
            assert slot == i // 4 and score(text, train[order[slot]]["gold"]) == hit
            if close and "</tool_call>" in text:
                assert text.partition("</tool_call>")[2] == ""
        labels = [[i, h] for i, h, _ in raw]
        native_steps = read(d, n, labels)
        lines = (d / "steps.txt").read_text().splitlines()
        end = (
            (d / "scores.jsonl").stat().st_mtime
            + native_steps[-1]["seconds"]
            - native_steps[-1]["gen"]
        )
        for r, line in reversed(list(zip(native_steps, lines))):
            spans.append((end - r["seconds"], end))
            end -= r["seconds"]
            if r["step"] > 1:
                m = re.search(
                    r"timing_s/save_checkpoint:([.0-9]+)", lines[r["step"] - 2]
                )
                end -= float(m[1]) if m else 0
        for k, r in enumerate(native_steps):
            assert r["step"] == k + 1
            rows.append(
                {
                    "arm": name,
                    "step": k + 1,
                    "seconds": r["seconds"],
                    "gen": r["gen"],
                    "tail": r["seconds"] - r["gen"],
                    "overlap": 0.0,
                    "tokens": r["tokens"],
                    "capped": r["capped"],
                    "hits": r["hits"],
                    "mixed": r["mixed"],
                    "grad": r["grad"],
                }
            )
        counts.update(order)
        weighted.update(order)
        weights = [1.0] * len(order)
    else:
        from tokenizers import Tokenizer

        cfg = json.loads((d / "config.json").read_text())
        assert cfg["seed"] == seed and cfg["steps"] == n and cfg["world"] == 6
        assert (
            cfg["engine_seed"] == seed - 271000 and cfg["logs"] and cfg["native_dense"]
        )
        assert cfg["hf_checkpoint"].endswith("/tool_stop") == bool(close)
        tok = Tokenizer.from_file(os.environ["MODEL"] + "/tokenizer.json")
        if variant:
            trials = records(d / "trials.jsonl")
            assert len({tuple(r["order"]) for r in trials}) == n == 24
            assert all(len(r["rng"]) == 6 and r["start"] for r in trials)
            runs = [r["records"][variant] for r in trials]
        else:
            runs = records(d / "steps.jsonl")
        assert len(runs) == n
        for k, r in enumerate(runs):
            assert r["step"] == k + 1 and len(r["samples"]) == 24
            ids = [s[0] for s in r["samples"]]
            assert len(set(ids)) == 24 and all(0 <= i < 192 for i in ids)
            w = [1.0] * 24
            if cfg["corrected"] and k >= 8:
                design = stratified(seed, k, history)
                assert r["design"] == [list(x) for x in design]
                assert ids == [x[0] for x in design]
                w = [x[2] for x in design]
            elif cfg["replay"]:
                assert ids == cfg["replay"][k]
            else:
                assert ids == order[k * 24 : (k + 1) * 24]
            observe(history, [(s[0], s[1]) for s in r["samples"]])
            counts.update(ids)
            weighted.update(dict(zip(ids, w)))
            weights.extend(w)
            lens = []
            hits = mixed = 0
            for slot, (idx, scores, ys, _) in enumerate(r["samples"]):
                assert len(ys) == len(scores) == 4
                mixed += 0 < sum(scores) < 4
                hits += sum(scores)
                for h, y in zip(scores, ys):
                    mask_check(y, close)
                    assert (
                        score(
                            tok.decode(y, skip_special_tokens=True), train[idx]["gold"]
                        )
                        == h
                    )
                    lens.append(len(y))
                selections.append(
                    {
                        "arm": variant or name,
                        "step": k + 1,
                        "idx": idx,
                        "weight": w[slot],
                        "hits": sum(scores),
                    }
                )
            assert sum(t[2] for t in r["backwards"]) == mixed
            assert math.isfinite(r["grad"]) and (r["grad"] > 0 or mixed == 0)
            if variant in ("frontier", "pool") or (
                not variant and cfg["mode"] in ("frontier", "pool")
            ):
                assert sorted(p for p, _ in r["routes"]) == [
                    i for i, s in enumerate(r["samples"]) if 0 < sum(s[1]) < 4
                ]
            spans.append((r["epoch_end"] - r["seconds"], r["epoch_end"]))
            rows.append(
                {
                    "arm": variant or name,
                    "step": k + 1,
                    "seconds": r["seconds"],
                    "gen": r["gen"],
                    "tail": r["tail"],
                    "overlap": overlap(
                        r["generations"], [b[:3] for b in r["backwards"]]
                    ),
                    "tokens": sum(lens),
                    "capped": lens.count(256),
                    "hits": hits,
                    "mixed": mixed,
                    "grad": r["grad"],
                }
            )
    peak, util = gpu(d, spans)
    secs = sum(r["seconds"] for r in rows)
    tokens = sum(r["tokens"] for r in rows)
    mixed = sum(r["mixed"] for r in rows)
    avg = {key: st.mean(r[key] for r in rows) for key in ("gen", "tail", "overlap")}
    stats = {
        "arm": variant or name,
        "steps": n,
        "seconds": secs,
        "s_step": secs / n,
        "p95": sorted(r["seconds"] for r in rows)[math.ceil(0.95 * n) - 1],
        **avg,
        "tokens": tokens,
        "tokens_s": tokens / secs,
        "groups_s": 24 * n / secs,
        "mixed": mixed,
        "mixed_pct": 100 * mixed / (24 * n),
        "mixed_s": mixed / secs,
        "train_hit_pct": 100 * sum(r["hits"] for r in rows) / (96 * n),
        "gpu_pct": util,
        "peak_GiB": peak,
        "unique": len(counts),
        "min_visits": min(counts.values()),
        "max_visits": max(counts.values()),
        "tv": tv(counts),
        "weighted_tv": tv(weighted),
        "ess": sum(weights) ** 2 / (len(weights) * sum(w * w for w in weights)),
        "job_s": meta["ended"] - meta["started"] if not variant else "",
    }
    return stats, rows, selections


def gradients(stage, names, steps):
    summary = []
    data = []
    for name in names:
        items = records(ROOT / name / "gradient.jsonl")
        assert len(items) == 24
        if name in ("A", "B"):
            # Recheck the full FP32 vector norm in FP64 for the initial runs.
            exact = ROOT / name / "norm64.json"
            if exact.exists():
                for record, norm in zip(
                    items, json.loads(exact.read_text()), strict=True
                ):
                    record["target"] = norm
            assert [x["tokens"] for x in items] == [
                x["tokens"] for x in steps if x["arm"] == name
            ]
            if name == "B":
                assert sum(x["closed_at_end"] for x in items) > 0
        for item in items:
            i = item["step"]
            traced = next(x for x in steps if x["arm"] == name and x["step"] == i)
            assert math.isclose(
                item["target"], traced["grad"], rel_tol=1e-4, abs_tol=1e-7
            )
        data.extend(items)
        nonzero = [x for x in items if x["target"]]
        cs = [min(1, x["cos"]) for x in nonzero]
        errs = [x["rel"] for x in nonzero]
        summary.append(
            {
                "arm": name,
                "nonzero": len(cs),
                "zero": len(items) - len(cs),
                "cos": st.mean(cs),
                "min_cos": min(cs),
                "worst_step": nonzero[cs.index(min(cs))]["step"],
                "rel_L2": st.mean(errs),
                "max_rel_L2": max(errs),
            }
        )
    save(stage / "gradients.csv", data)
    save(stage / "gradient_summary.csv", summary)
    for r in summary:
        assert r["nonzero"] >= 20 and r["cos"] >= 0.9999 and r["rel_L2"] <= 0.01, r


def stage_run(s):
    stage = ROOT / s
    stage.mkdir(exist_ok=True)
    summaries = {}
    steps = []
    selections = []

    def collect(*args):
        row, ss, sel = metrics(*args)
        summaries[row["arm"]] = row
        steps.extend(ss)
        selections.extend(sel)

    if s == "p1":
        for name in "ABCD":
            collect(name, 24, 271000, name in "BD")
    else:
        close = json.loads((ROOT / "p1/decision.json").read_text())["close"]
        if s == "p2":
            for mode in ("sync", "async", "pool", "frontier"):
                collect("sched", 24, 271000, close, mode)
        else:
            for name in ("uniform", "replay", "weighted"):
                collect(name, 104, 271000, close)
    save(stage / "summary.csv", list(summaries.values()))
    save(stage / "steps.csv", steps)
    if selections:
        save(stage / "selections.csv", selections)
    if s == "p1":
        gradients(stage, "AB", steps)
        gain = summaries["D"]["groups_s"] / summaries["C"]["groups_s"] - 1
        decision = {"close": gain >= 0.10, "gain": gain}
    elif s == "p2":
        trials = records(ROOT / "sched/trials.jsonl")
        paired = []
        for trial in trials:
            base = trial["records"]["pool"]
            for j, key in enumerate(trial["order"]):
                alt = trial["records"][key]
                same = sum(
                    u == v
                    for x, y in zip(base["samples"], alt["samples"])
                    for u, v in zip(x[2], y[2])
                )
                same_r = sum(
                    u == v
                    for x, y in zip(base["samples"], alt["samples"])
                    for u, v in zip(x[1], y[1])
                )
                paired.append(
                    {
                        "step": trial["step"],
                        "mode": key,
                        "position": j + 1,
                        "start": trial["start"],
                        "same_ids_vs_pool": same,
                        "same_rewards_vs_pool": same_r,
                        "same_weights_vs_pool": int(base["weights"] == alt["weights"]),
                    }
                )
        save(stage / "paired.csv", paired)
        best = min(("sync", "async", "pool"), key=lambda a: summaries[a]["seconds"])
        gain = 1 - summaries["frontier"]["seconds"] / summaries[best]["seconds"]
        decision = {
            "mode": "frontier" if gain >= 0.05 else best,
            "best_existing": best,
            "gain": gain,
        }
    else:
        gradients(stage, ("uniform", "replay", "weighted"), steps)
        assert [z["idx"] for z in selections if z["arm"] == "weighted"] == [
            z["idx"] for z in selections if z["arm"] == "replay"
        ]
        x = summaries["weighted"]
        gain = x["mixed_s"] / summaries["uniform"]["mixed_s"] - 1
        decision = {
            "corrected": gain >= 0.25 and x["weighted_tv"] <= 0.15 and x["ess"] >= 0.8,
            "gain": gain,
        }
    (stage / "decision.json").write_text(json.dumps(decision, indent=2))
    print(s, decision, flush=True)


if __name__ == "__main__":
    stage_run(sys.argv[1])
