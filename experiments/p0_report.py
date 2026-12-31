"""Reconstruct all 104 decisions and paired task-cluster evaluation, standard library."""

import csv
import json
import math
import random
import statistics as st
import sys
from collections import Counter

from experiments.long_report import overlap, read, records
from experiments.p0_plan import EVAL, ROOT, SEED, STEPS, plan
from tau2_rl_pipeline.online_plan import choose, observe, stratified

ARMS = ("verl", "uniform", "priority", "corrected", "dense", "projected")


def save(name, data):
    with (ROOT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        for row in data:
            w.writerow(
                {k: round(v, 9) if isinstance(v, float) else v for k, v in row.items()}
            )


def gradients():
    shards = json.loads((ROOT / "shards.json").read_text())
    assert (
        len(shards) == 20 and sum(r["native_checkpoint"] is True for r in shards) == 5
    )
    out = []
    for src in ["gradients", "matched"]:
        items = records(ROOT / (src + ".jsonl"))
        assert len(items) == 20
        for r, s in zip(items, shards):
            assert r["step"] == s["step"] and r["mixed"] == s["mixed"]
            assert math.isclose(r["native_norm"], s["norm"], rel_tol=1e-6)
        for mode in ["tree", "aligned", "dense"]:
            nonzero = [r for r in items if r["mixed"]]
            cos = [min(1, r[mode]["cos"]) for r in nonzero]
            err = [r[mode]["rel"] for r in nonzero]
            out.append(
                {
                    "setup": src,
                    "path": mode,
                    "count": len(cos),
                    "mean_cos": st.mean(cos),
                    "min_cos": min(cos),
                    "worst_step": nonzero[cos.index(min(cos))]["step"],
                    "mean_rel_L2": st.mean(err),
                    "max_rel_L2": max(err),
                }
            )
    save("gradient_summary.csv", out)


def tv(freq):
    return 0.5 * sum(abs(freq[i] / sum(freq.values()) - 1 / 192) for i in range(192))


def training(arm):
    d = ROOT / arm
    audit = records(d / "audit.jsonl")
    assert len(audit) == STEPS * 96 and all(
        i // 4 == x[0] and x[2] in (0, 1) for i, x in enumerate(audit)
    )
    order = plan()
    if arm == "verl":
        raw = read(d, STEPS, [[slot, h] for slot, idx, h, n, sha in audit])
    else:
        cfg = json.loads((d / "config.json").read_text())
        assert (
            cfg["engine_rng"]
            and cfg["graphs"]
            and cfg["world"] == 6
            and cfg["steps"] == STEPS
            and cfg["mode"] == "pool"
        )
        assert (
            cfg["adaptive"] == (arm == "priority")
            and cfg["corrected"] == (arm == "corrected")
            and cfg["native_dense"] == (arm in ("dense", "projected"))
            and cfg.get("answer_head", False) == (arm == "projected")
        )
        raw = records(d / "timing.jsonl")
        assert len(raw) == len({s["weights"] for s in raw}) == STEPS
    history = {}
    counts, weighted = Counter(), Counter()
    allweights = []
    result = []
    for k, r in enumerate(raw):
        assert r["step"] == k + 1 and math.isfinite(r["grad"])
        entries = audit[k * 96 : k * 96 + 96]
        ids = [v[1] for v in entries[::4]]
        assert (
            all(e[1] == ids[j // 4] for j, e in enumerate(entries))
            and len(set(ids)) == 24
        )
        weights = [1.0] * 24
        if arm == "corrected" and k >= 8:
            expected = stratified(SEED, k, history)
            assert r["design"] == [list(x) for x in expected]
            assert ids == [x[0] for x in expected]
            weights = [x[-1] for x in expected]
        elif arm == "priority":
            assert ids == choose(k, SEED, history, True, 52)
        else:
            assert ids == order[k * 24 : (k + 1) * 24]
        hits = [e[2] for e in entries]
        observe(history, [(idx, hits[j * 4 : j * 4 + 4]) for j, idx in enumerate(ids)])
        for idx, w in zip(ids, weights):
            counts[idx] += 1
            weighted[idx] += w
        allweights.extend(weights)
        live = [i for i in range(24) if 0 < sum(hits[i * 4 : i * 4 + 4]) < 4]
        if arm != "verl":
            assert all(0 < e[3] <= 256 for e in entries)
            assert sorted(j for j, _ in r["routes"]) == live and sum(
                x[2] for x in r["backwards"]
            ) == len(live)
            r["tokens"] = sum(e[3] for e in entries)
            r["overlap"] = overlap(r["generations"], [x[:3] for x in r["backwards"]])
            assert math.isclose(
                sum(r[t] for t in ["tail", "gen", "reduce", "publish"]),
                r["seconds"],
                abs_tol=1e-6,
            )
        result.append(
            {
                "arm": arm,
                "step": k + 1,
                "seconds": r["seconds"],
                "gen": r["gen"],
                "overlap": r["overlap"],
                "tokens": r["tokens"],
                "hits": sum(hits),
                "mixed": len(live),
                "grad": r["grad"],
            }
        )
    sec = sum(s["seconds"] for s in result)
    tok = sum(s["tokens"] for s in result)
    mixed = sum(s["mixed"] for s in result)
    summary = {
        "arm": arm,
        "steps": STEPS,
        "seconds": sec,
        "step_s": sec / STEPS,
        "tokens": tok,
        "tokens_s": tok / sec,
        "mixed": mixed,
        "mixed_pct": 100 * mixed / (STEPS * 24),
        "mixed_s": mixed / sec,
        "hits": sum(s["hits"] for s in result),
        "unique": len(counts),
        "max_visits": max(counts.values()),
        "min_visits": min(counts.values()),
        "tv": tv(counts),
        "weighted_tv": tv(weighted),
        "ess_frac": sum(allweights) ** 2
        / (len(allweights) * sum(w * w for w in allweights)),
    }
    freq = [
        {"arm": arm, "idx": i, "visits": counts[i], "weighted_visits": weighted[i]}
        for i in range(192)
    ]
    summary["peak_MiB"] = max(json.loads((d / "gpu_peak.json").read_text()).values())
    return result, summary, freq


def cluster(a, b, tasks):
    names = sorted(set(tasks))
    deltas = [y - x for x, y in zip(a, b)]
    agg = [
        (sum(x for x, t in zip(deltas, tasks) if t == k), tasks.count(k)) for k in names
    ]
    rng = random.Random(SEED)
    boot = []
    for _ in range(20000):
        draw = rng.choices(agg, k=len(names))
        boot.append(100 * sum(x for x, n in draw) / sum(n for x, n in draw))
    boot.sort()
    return {
        "won": deltas.count(1),
        "lost": deltas.count(-1),
        "delta_pp": 100 * st.mean(deltas),
        "macro_pp": 100 * st.mean(x / n for x, n in agg),
        "lo": boot[499],
        "hi": boot[19499],
    }


def evaluation():
    tasks = json.loads((ROOT / "tasks.json").read_text())
    assert len(tasks) == 616 and not {x[0] for x in tasks[:192]} & {
        x[0] for x in tasks[192:]
    }
    keys = [("initial", 0)] + [(arm, k) for k in EVAL[1:] for arm in ARMS]
    all_data = {}
    for mode in ("nll", "greedy"):
        data = {key: [None] * len(tasks) for key in keys}
        for rank in range(6):
            rows = records(ROOT / mode / f"rank{rank}.jsonl") + records(
                ROOT / (mode + "_more") / f"rank{rank}.jsonl"
            )
            assert len(rows) == len(keys)
            assert {(a, k) for a, k, _ in rows} == set(keys)
            for a, k, v in rows:
                data[(a, k)][rank::6] = v
        assert all(None not in v for v in data.values())
        all_data[mode] = data
    curve, per_task, paired = [], [], []
    for (arm, k), out in all_data["greedy"].items():
        nll = all_data["nll"][arm, k]
        assert all(math.isfinite(x) and x > 0 for x in nll)
        for name, sl in [
            ("train", slice(0, 192)),
            ("valid48", slice(192, 240)),
            ("held", slice(192, None)),
            ("extra", slice(240, None)),
        ]:
            hits = [v[0] for v in out[sl]]
            y = tasks[sl]
            lengths = [t[2] for t in y]
            ts = [t[0] for t in y]
            curve.append(
                {
                    "arm": arm,
                    "step": k,
                    "split": name,
                    "hits": sum(hits),
                    "n": len(hits),
                    "accuracy": 100 * st.mean(hits),
                    "token_nll": sum(l * n for l, n in zip(nll[sl], lengths))
                    / sum(lengths),
                    "closed": sum(r[2] for r in out[sl]),
                }
            )
            if name != "held":
                continue
            for t in sorted(set(ts)):
                per_task.append(
                    {
                        "arm": arm,
                        "step": k,
                        "task": t,
                        "n": ts.count(t),
                        "hits": sum(x for x, g in zip(hits, ts) if g == t),
                    }
                )
            if k and arm != "verl":
                for control in (
                    ["verl"]
                    if arm in ("uniform", "dense", "projected")
                    else ["uniform", "verl"]
                ):
                    base = [v[0] for v in all_data["greedy"][control, k][sl]]
                    paired.append(
                        {
                            "baseline": control,
                            "arm": arm,
                            "step": k,
                            **cluster(base, hits, ts),
                        }
                    )
    save("quality.csv", curve)
    save("tasks.csv", per_task)
    save("paired.csv", paired)


def main():
    gradients()
    arms = sys.argv[1:] or ARMS
    runs = [training(a) for a in arms]
    for _, s, _ in runs:
        s["token_ratio"] = s["tokens_s"] / runs[0][1]["tokens_s"]
        s["step_ratio"] = runs[0][1]["seconds"] / s["seconds"]
        print(
            s["arm"],
            *[
                round(s[k], 4)
                for k in [
                    "step_s",
                    "tokens_s",
                    "token_ratio",
                    "mixed_pct",
                    "tv",
                    "weighted_tv",
                ]
            ],
        )
    if len(arms) == len(ARMS):
        save("throughput.csv", [s for _, s, _ in runs])
        save("steps.csv", [r for rows, _, _ in runs for r in rows])
        save("sampling.csv", [r for _, _, rows in runs for r in rows])
        if not sys.argv[1:]:
            evaluation()


if __name__ == "__main__":
    main()
