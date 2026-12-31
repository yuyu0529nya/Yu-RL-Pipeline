"""P2-2 matched ablations and uncensored vs terminated trajectory checks."""

import fcntl
import json
import os
import statistics as st
import sys
from pathlib import Path

from experiments.p2_matrix import LOG, ROOT, job
from experiments.p2_report import OUT, digest, records, run, save

# Two matched windows at 1024, reversing the relative order for the repeat.
PLAN = [
    ("safe", 1024, "safe_1024"),
    ("drain", 1024, "drain_1024"),
    ("rank", 1024, "rank_1024"),
    ("gate", 1024, "gate_1024"),
    ("safe", 1024, "safe_b_1024"),
    ("yu", 1024, "yu_b_1024"),
    ("safe", 2048, "safe_2048"),
]


def freeze():
    data = {
        "jobs": PLAN,
        "primary": "safe vs yu at 1024",
        "second_window": "safe_b vs yu_b, same seed and order",
        "controls": ["drain", "rank", "gate"],
        "secondary": "safe vs yu at 2048",
        "primary_gates": {
            "effective_ratio": 1.15,
            "p95_ratio": 0.90,
            "reward_diff": 0,
            "active_diff": 0,
            "weight_diff": 0,
        },
        "code": {
            s: digest(Path("experiments") / s)
            for s in (
                "p2_gate.py",
                "p2_yu.sh",
                "dispatch.py",
                "long_live.py",
                "long_slime.py",
            )
        },
    }
    path = OUT / "scheduler.json"
    raw = json.dumps(data, indent=2)
    if path.exists():
        assert path.read_text() == raw
    else:
        path.write_text(raw)


def pair(a, b):
    """Check alignment before attributing differences to a scheduler."""
    rows = []
    runs = [records(ROOT / name / "steps.jsonl") for name in (a, b)]
    for x, y in zip(*runs, strict=True):
        assert x["step"] == y["step"]
        mismatches = active = prefix = labels = deleted = 0
        canceled = y.get("canceled", {})
        for j, (left, right) in enumerate(zip(x["samples"], y["samples"], strict=True)):
            assert left[0] == right[0]
            labels += sum(l != r for l, r in zip(left[1], right[1], strict=True))
            relevant = any(0 < sum(s[1]) < 4 for s in (left, right))
            cut = canceled.get(str(j), [])
            for k, (u, v) in enumerate(zip(left[2], right[2], strict=True)):
                if relevant:
                    active += int(u != v)
                if k in cut:
                    prefix += int(u[: len(v)] != v)
                    deleted += len(u) - len(v)
                else:
                    mismatches += int(u != v)
        rows.append(
            {
                "reference": a,
                "candidate": b,
                "step": x["step"],
                "reward_diff": labels,
                "active_diff": active,
                "uncut_diff": mismatches,
                "prefix_diff": prefix,
                "skipped": deleted,
                "grad_norm_diff": int(x["grad"] != y["grad"]),
                "weight_diff": int(x["weights"] != y["weights"]),
                "before_sha": x["weights"],
                "after_sha": y["weights"],
                "before_s": x["seconds"],
                "after_s": y["seconds"],
            }
        )
    assert len(rows) == 24
    return rows


def report(partial=False):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(os.environ["MODEL"] + "/tokenizer.json")
    os.environ["P2_GPUS"] = json.loads((OUT / "protocol.json").read_text())["gpu_ids"]
    bank = json.loads(Path("results/long/rows.json").read_text())["train"]
    summary = {}
    steps = []
    hashes = []
    checks = []
    pairs = []
    comparisons = PLAN.copy()
    if (OUT / "validation.json").exists():
        from experiments.p2_revision import VALIDATION

        extra = json.loads((OUT / "validation.json").read_text())
        assert extra["job"] == VALIDATION and extra["reference"] == "yu_1024"
        assert extra["gate"] == digest(Path("experiments/p2_gate.py"))
        comparisons.append(tuple(VALIDATION))
    jobs = [("yu", c, f"yu_{c}") for c in (1024, 2048)] + comparisons
    for arm, cap, name in jobs:
        if partial and not (LOG / f"{name}.exit").exists():
            continue
        r, ss, h = run(arm, cap, bank, tokenizer.decode, 24, name)
        summary[name] = r
        steps.extend(ss)
        hashes.append(h)
    for arm, cap, name in comparisons:
        if name not in summary:
            continue
        ref = "yu_b_1024" if name == "safe_b_1024" else f"yu_{cap}"
        if ref not in summary:
            continue
        x, y = summary[ref], summary[name]
        rows = pair(ref, name)
        checks.extend(rows)
        result = {
            "reference": ref,
            "candidate": name,
            "mixed_ratio": y["mixed_s"] / x["mixed_s"],
            "p95_ratio": y["p95"] / x["p95"],
            "step_ratio": y["seconds"] / x["seconds"],
            "faster_steps": sum(r["before_s"] > r["after_s"] for r in rows),
            "mean_saved_s": st.mean(r["before_s"] - r["after_s"] for r in rows),
            "tokens_saved": x["tokens"] - y["tokens"],
            "canceled": y["canceled"],
        }
        for k in (
            "reward_diff",
            "active_diff",
            "uncut_diff",
            "prefix_diff",
            "weight_diff",
            "grad_norm_diff",
        ):
            result[k] = sum(r[k] for r in rows)
        result["identical"] = int(
            all(v == 0 for k, v in result.items() if k.endswith("_diff"))
        )
        result["passed"] = int(
            result["identical"]
            and result["mixed_ratio"] >= 1.15
            and result["p95_ratio"] <= 0.90
        )
        pairs.append(result)
        print(result, flush=True)
    for f, values in (
        ("sched_training", list(summary.values())),
        ("sched_steps", steps),
        ("sched_hashes", hashes),
        ("sched_checks", checks),
        ("sched_pairs", pairs),
    ):
        if values:
            save(OUT / f"{f}.csv", values)


if __name__ == "__main__":
    if "report" in sys.argv:
        report("partial" in sys.argv)
    else:
        freeze()
        if "freeze" not in sys.argv:
            with (LOG / "matrix.lock").open("a") as f:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                for arm, cap, name in PLAN:
                    job(arm, cap, 24, name)
