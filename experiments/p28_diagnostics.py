"""Paired error accounting and post-hoc greedy repeats, separate from the decision."""

import json
from collections import Counter

from experiments.p23_plan import sha
from experiments.p26_stats import group, paired_eval
from experiments.p27_diagnostics import evidence_error
from experiments.p27_task import (
    CAP,
    SEEDS,
    STEPS,
    N,
    compact,
    digest,
    fields,
    read,
    tokenizer,
)
from experiments.p28_data import LOG, OUT
from experiments.p28_metrics import ARMS
from experiments.p28_plan import checkpoint
from experiments.p28_retest import REPEATS, RETEST, endpoints
from experiments.r2_stats import save


def raw_retests(snaps):
    bank = read(LOG / "bank.json")
    t = tokenizer()
    hashes = {s["name"]: s["adapter"] for s in snaps if int(s["step"]) == STEPS}
    for name, k in set(endpoints()):
        assert sha(checkpoint(name, k) / "adapter_model.safetensors") == hashes[name]
    for rank in range(6):
        count = Counter()
        with (RETEST / "heldout" / f"{rank}.jsonl").open() as f:
            for (key, step), line in zip(endpoints(), f, strict=True):
                name, k, fp, rows = json.loads(line)
                assert (name, k) == (key, step) and hashes[name] == fp
                count[name] += 1
                arm, seed = name.split("_")
                assert [r[0] for r in rows] == list(range(N, len(bank)))[rank::6]
                for i, s, y in rows:
                    assert 0 < len(y) <= CAP and (
                        len(y) == CAP or y[-1] in (151643, 151645)
                    )
                    text = t.decode(y, skip_special_tokens=True)
                    assert fields(text, bank[i]["gold"], t) == s
                    error = evidence_error(text, bank[i]["gold"]["evidence"])
                    assert bool(s["facts"]) == (error == "ok")
                    yield {
                        "pass": 1 + count[name],
                        "arm": arm,
                        "seed": seed,
                        "step": step,
                        "case": i,
                        "task": bank[i]["task"],
                        "adapter": fp,
                        "tokens": len(y),
                        "history_check": error,
                        **s,
                        "sha": digest(compact(y)),
                    }


def reason(r):
    """One failure bucket. A wrong next call takes precedence over history."""
    if not int(r["call"]):
        return "next"
    if not int(r["format"]):
        return "format"
    return r["history_check"]


def breakdown(pairs):
    out = {"n": len(pairs)}
    for idx, arm in enumerate(ARMS):
        block = [p[idx] for p in pairs]
        counts = Counter(map(reason, block))
        for k in ("next", "format", "invalid", "turns", "calls", "both", "ok"):
            out[arm + "_" + k] = counts[k]
        assert sum(counts.values()) == len(block)
        assert counts["ok"] == sum(int(r["joint"]) for r in block)
        out[arm + "_wrong_count"] = sum(
            r["history_check"] in ("turns", "both") for r in block
        )
        out[arm + "_wrong_list"] = sum(
            r["history_check"] in ("calls", "both") for r in block
        )
    out["delta"] = out["yu_ok"] - out["verl_ok"]
    shared = [(v, y) for v, y in pairs if int(v["call"]) and int(y["call"])]
    out["common_call"] = len(shared)
    out["common_delta"] = sum(int(y["joint"]) - int(v["joint"]) for v, y in shared)
    out["other_delta"] = out["delta"] - out["common_delta"]
    return out


def attribution(table, cases):
    result = []
    late = [r for r in table if r["version"] == "p28" and int(r["step"]) >= 140]
    for (step,), block in group(late, "step").items():
        by = group(block, "case", "seed")
        assert len(by) == 770 * len(SEEDS) and len(block) == 2 * len(by)
        paired = []
        for (i, s), b in by.items():
            assert int(s) in SEEDS and {r["arm"] for r in b} == set(ARMS)
            c = cases[int(i)]
            paired.append(
                {
                    "task": c["task"],
                    "turns": c["turns"],
                    "split": c["split"],
                    "seed": s,
                    "pair": tuple(sorted(b, key=lambda r: ARMS.index(r["arm"]))),
                }
            )
        for key in ("all", "task", "turns", "split", "seed"):
            chunks = {("all",): paired} if key == "all" else group(paired, key)
            for (value,), g in chunks.items():
                result.append(
                    {
                        "step": step,
                        "by": key,
                        "value": value,
                        **breakdown([r["pair"] for r in g]),
                    }
                )
    return result


def repeats(table, extra, snaps):
    base = [r for r in table if r["version"] == "p28" and int(r["step"]) == STEPS]
    hashes = {s["name"]: s["adapter"] for s in snaps if int(s["step"]) == STEPS}

    def key(r):
        return r["arm"], int(r["seed"]), int(r["case"])

    ref = {key(r): r for r in base}
    assert len(ref) == len(base) == 770 * len(SEEDS) * len(ARMS)
    passes = {1: base}
    for row in extra:
        p = int(row["pass"])
        assert 2 <= p <= 1 + REPEATS
        original = ref[key(row)]
        assert row["adapter"] == hashes[row["arm"] + "_" + str(row["seed"])]
        assert int(row["step"]) == STEPS and str(original["task"]) == str(row["task"])
        assert 0 < int(row["tokens"]) <= CAP and len(row["sha"]) == 64
        assert int(row["facts"]) == int(row["history_check"] == "ok")
        assert int(row["joint"]) == int(reason(row) == "ok")
        passes.setdefault(p, []).append(row)
    assert len(passes) == REPEATS + 1
    stats = []
    for p in sorted(passes):
        b = passes[p]
        assert len(b) == len(ref) and set(map(key, b)) == ref.keys()
        for metric in ("joint", "call"):
            # Each pass has the same 19 task blocks and the original three seeds.
            z = [dict(r, hit=r[metric]) for r in b]
            summary, _ = paired_eval(z)
            rec = {"pass": p, "metric": metric, **summary}
            for arm in ARMS:
                g = [r for r in b if r["arm"] == arm]
                rec[arm] = sum(int(r[metric]) for r in g)
                for k, field in ((metric, "score"), ("sha", "sha")):
                    rec[arm + "_" + field + "_changed"] = sum(
                        str(r[k]) != str(ref[key(r)][k]) for r in g
                    )
            stats.append(rec)
    return stats


def main():
    from experiments.p28_verify import rows

    assert __debug__
    snaps = rows("checkpoints")
    table = rows("eval")
    extra = list(raw_retests(snaps))
    save(OUT / "retest.csv", extra)
    save(OUT / "attribution.csv", attribution(table, rows("cases")))
    save(OUT / "retest_summary.csv", repeats(table, extra, snaps))
    print(
        "Validated", len(extra), "additional evaluations. Primary decision unchanged."
    )


if __name__ == "__main__":
    main()
