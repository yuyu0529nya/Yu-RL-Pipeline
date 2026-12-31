"""Check every GPU output against its bank and publish anonymized per-case scores."""

import csv
import json
import sys
from pathlib import Path

from experiments.p23_plan import sha
from experiments.p26_stats import group
from experiments.p27_diagnostics import evidence_error
from experiments.p27_task import CAP, STEPS, N, compact, digest, fields, read, tokenizer
from experiments.p28_counts import predicted
from experiments.p29_eval import LOG, OUT, ROOT, schedule
from experiments.p29_metrics import tables
from experiments.p29_plan import EVALS, checkpoint
from experiments.r2_stats import save

PROBES = ("probe_single", "probe_stock")


def rows(name):
    with (OUT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def extract(mode, bank, changed, t):
    probe = mode in PROBES
    stress = mode.endswith("_stress")
    plan = schedule(mode)
    fingerprints = {
        (name, k): sha(
            checkpoint("prior_" + name if probe else name, k)
            / "adapter_model.safetensors"
        )
        for name, k in plan
    }
    result = []
    files = []
    for rank in range(6):
        path = ROOT / mode / f"{rank}.jsonl"
        files.append({"mode": mode, "rank": rank, "sha": sha(path)})
        with path.open() as f:
            for q, ((key, step), line) in enumerate(zip(plan, f, strict=True), 1):
                name, k, fp, batch = json.loads(line)
                assert (name, k, fp) == (key, step, fingerprints[key, step])
                arm, seed = name.removeprefix("prior_").split("_")
                assert [r[0] for r in batch] == list(range(N, len(bank)))[rank::6]
                for i, stats, y in batch:
                    source = changed.get(i, bank[i]) if stress else bank[i]
                    gold = source["gold"]
                    assert 0 < len(y) <= CAP and (
                        len(y) == CAP or y[-1] in (151643, 151645)
                    )
                    text = t.decode(y, skip_special_tokens=True)
                    assert fields(text, gold, t) == stats
                    check = evidence_error(text, gold["evidence"])
                    assert int(check == "ok") == stats["facts"]
                    result.append(
                        {
                            "arm": arm,
                            "seed": seed,
                            "step": k,
                            "case": i,
                            "task": source["task"],
                            "split": "old" if i < 437 else "new",
                            "pass": q if probe else 1,
                            "adapter": fp,
                            "tokens": len(y),
                            "turns": gold["evidence"]["user_turns"],
                            "prediction": predicted(text, gold["evidence"]),
                            "history_check": check,
                            **stats,
                            "sha": digest(compact(y)),
                        }
                    )
    print(mode, len(result), flush=True)
    return result, files


def probe_scores(records):
    table = []
    for (mode,), b in group(records, "mode").items():
        a, c = ([t for t in b if int(t["pass"]) == v] for v in [1, 2])
        assert len(a) == len(c) == 770 and len(b) == 1540
        assert len({int(z["case"]) for z in a}) == 770
        assert all(
            all(
                x[k] == y[k] for k in ["case", "task", "arm", "seed", "adapter", "step"]
            )
            for x, y in zip(a, c)
        )
        table.append(
            {
                "mode": mode,
                "n": len(a),
                "equal": sum(x["sha"] == y["sha"] for x, y in zip(a, c)),
                "joint_changed": sum(x["joint"] != y["joint"] for x, y in zip(a, c)),
                "call_changed": sum(x["call"] != y["call"] for x, y in zip(a, c)),
                "count_changed": sum(
                    x["prediction"] != y["prediction"] for x, y in zip(a, c)
                ),
            }
        )
    return table


def stress_pairs(baseline, stress, cases):
    def keyed(batch):
        result = {(r["arm"], int(r["seed"]), int(r["case"])): r for r in batch}
        assert len(result) == len(batch)
        return result

    source = keyed([r for r in baseline if int(r["step"]) == STEPS])
    change = keyed(stress)
    eligible = {int(r["case"]) for r in cases}
    assert len(eligible) == 748 and source.keys() == change.keys()
    pairs = []
    for key, r in source.items():
        z = change[key]
        assert r["adapter"] == z["adapter"] and r["task"] == z["task"]
        assert int(z["turns"]) == int(r["turns"]) + int(key[-1] in eligible)
        if key[-1] in eligible:
            pairs.append(
                {
                    **{
                        k: r[k]
                        for k in ("arm", "seed", "case", "task", "turns", "prediction")
                    },
                    "changed_turns": z["turns"],
                    "changed_prediction": z["prediction"],
                    "call": r["call"],
                    "changed_call": z["call"],
                }
            )
    return pairs


def summary():
    save(OUT / "probe_summary.csv", probe_scores(rows("probes")))
    base = rows("eval")
    pairs = stress_pairs(base, rows("stress_eval"), rows("stress_cases"))
    save(OUT / "stress.csv", pairs)
    data, decision = tables(base, rows("training"), rows("repeat"), pairs)
    for name, table in data.items():
        save(OUT / f"{name}.csv", table)
    (OUT / "verdict.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(decision, flush=True)


def export(modes):
    bank = read(Path("long/p28/bank.json"))
    changed = {r["original"]: r for r in read(LOG / "stress.json")}
    assert len(changed) == 748
    t = tokenizer()
    for mode in modes:
        assert mode in PROBES + EVALS
        data, files = extract(mode, bank, changed, t)
        save(LOG / f"{mode}.csv", data)
        save(LOG / f"{mode}_raw.csv", files)


def combine():
    files = []
    buckets = {"probes": [], "eval": [], "repeat": [], "prior": [], "stress_eval": []}
    for mode in PROBES + EVALS:
        with (LOG / f"{mode}_raw.csv").open() as f:
            records = list(csv.DictReader(f))
        assert len(records) == 6
        for rank, r in enumerate(records):
            assert r["mode"] == mode and int(r["rank"]) == rank
            assert sha(ROOT / mode / f"{rank}.jsonl") == r["sha"]
        files.extend(records)
        key = (
            "probes"
            if mode in PROBES
            else "prior"
            if mode == "prior"
            else "stress_eval"
            if mode.endswith("_stress")
            else "repeat"
            if mode.endswith("_cold")
            else "eval"
        )
        with (LOG / f"{mode}.csv").open() as f:
            buckets[key].extend({"mode": mode, **r} for r in csv.DictReader(f))
    save(OUT / "eval_hashes.csv", files)
    for name, b in buckets.items():
        save(OUT / f"{name}.csv", b)
    summary()


if __name__ == "__main__":
    assert __debug__
    which = sys.argv[1:]
    if which == ["summary"]:
        summary()
    elif which == ["merge"]:
        combine()
    elif which:
        export(which)
    else:
        export(PROBES + EVALS)
        combine()
