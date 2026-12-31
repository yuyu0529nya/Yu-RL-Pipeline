"""Verify the benchmark denominators and summarize wall times without PyTorch."""

import hashlib
import json
import statistics
import sys
from pathlib import Path


def paired(a, b):
    assert len(a) == len(b)
    return {
        "n": len(b),
        "before": sum(a),
        "after": sum(b),
        "rescued": sum(x == 0 and y == 1 for x, y in zip(a, b)),
        "lost": sum(x == 1 and y == 0 for x, y in zip(a, b)),
    }


def report(root, name="updates"):
    tape = (root / "tape.json").read_bytes()
    sha = hashlib.sha256(tape).hexdigest()
    d = json.loads(tape)
    k, r = d["group"], d["response"]
    samples = d["samples"]
    assert len({v["prompt_hash"] for v in samples}) == len(samples)
    mixed = sum(0 < sum(s["reward"]) < k for s in samples)
    scores = [x for s in samples for x in s["reward"]]
    shared = [x for s in samples for x in s["shared_reward"]]
    assert mixed == d["mixed"] and len(scores) == k * len(samples)
    assert all(
        len(s["tokens"]) == len(s["old"]) == k
        and all(len(t) == r for t in s["tokens"] + s["old"])
        for s in samples
    )

    def read(name):
        result = [
            json.loads(line)
            for line in (root / (name + ".jsonl")).read_text().splitlines()
        ]
        assert all(v["tape_sha"] == sha for v in result)
        return result

    times = [
        sum(t["seconds"] for t in d["times"] if t["shared"] == v) for v in (False, True)
    ]
    output = {
        "tape_sha": sha,
        "mixed": mixed,
        "prompts": len(samples),
        "generation": {
            "repeated_s": times[0],
            "shared_s": times[1],
            "speedup": times[0] / times[1],
            "same_sequences": sum(sum(s["same_sequence"]) for s in samples),
            **paired(scores, shared),
        },
    }
    raw = read(name)
    methods = {}
    for arm in sorted({v["arm"] for v in raw}):
        runs = [v for v in raw if v["arm"] == arm]
        assert [v["rep"] for v in runs] == [0, 1, 2]
        assert all(len(v["seconds"]) == mixed and min(v["seconds"]) > 0 for v in runs)
        assert runs[0]["before"] == raw[0]["before"] and all(
            v["gpu"] == raw[0]["gpu"] for v in runs
        )
        secs = [sum(v["seconds"]) for v in runs]
        median = statistics.median(secs)
        steps = [s for run in runs for s in run["seconds"]]
        methods[arm] = {
            "times_s": secs,
            "median_s": median,
            "step_ms": 1000 * median / mixed,
            "p95_ms": 1000 * statistics.quantiles(steps, n=100, method="inclusive")[94],
            "peak_mib": max(v["peak_mib"] for v in runs),
            "response_tps": mixed * k * r / median,
            "first_grad_cos": runs[0]["grad_cos"],
            "min_delta_cos": min(v["delta_cos"] for v in runs),
            "heldout": paired(runs[0]["before"], runs[0]["after"]),
        }
    output["methods"] = methods
    output["tree_speedup"] = {
        arm: t["median_s"] / methods["tree-4"]["median_s"] for arm, t in methods.items()
    }
    if name == "updates" and (root / "cycle.jsonl").exists():
        cycles = read("cycle")
        assert {(c["arm"], c["shared_rollout"]) for c in cycles} == {
            ("tree-4", True),
            ("tree-4", False),
            ("slime-1", False),
            ("slime-4", False),
            ("verl-4", False),
        }
        base = next(
            c["total_s"]
            for c in cycles
            if c["arm"] == "tree-4" and not c["shared_rollout"]
        )
        for c in cycles:
            assert c["completions"] == len(scores)
            if not c["shared_rollout"]:
                assert (
                    c["updates"] == mixed
                    and c["hits"] == sum(scores)
                    and c["same_sequences"] == len(scores)
                )
                c["tree_speedup"] = c["total_s"] / base
            else:
                assert c["hits"] == sum(shared)
        output["cycle"] = cycles
    return output


if __name__ == "__main__":
    path = Path(sys.argv[1])
    data = report(path)
    if (path / "matched.jsonl").exists():
        matched = report(path, "matched")
        data["matched"] = {
            "methods": matched["methods"],
            "tree_speedup": matched["tree_speedup"],
        }
    (path / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
    for key, v in data["methods"].items():
        print(
            key,
            *[round(x, 3) for x in v["times_s"]],
            round(v["step_ms"], 2),
            round(v["response_tps"]),
            round(v["peak_mib"]),
            round(v["first_grad_cos"], 5),
            round(v["min_delta_cos"], 5),
            v["heldout"],
        )
