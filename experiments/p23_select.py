"""Require the actual slow-rank replay to match the baseline before timing online."""

import json
from pathlib import Path

from experiments.p23_ops import MODES
from experiments.p23_plan import OUT, ROOT, freeze, sha

JOBS = [
    ("base", "base"),
    ("fast", "fast"),
    ("trim", "trim"),
    ("fast_b", "fast"),
    ("base_b", "base"),
]


def main():
    for step in (13, 16):
        reference = None
        for mode in MODES:
            record = json.loads((ROOT / "prof" / f"{mode}_{step}.json").read_text())
            a = record["info"]
            assert a["mode"] == mode and a["diffs"] == 0 and a["requests"] == 16
            if mode == "base":
                reference = a["digest"]
            assert a["digest"] == reference
            if mode in ("fast", "sample", "trim_sample"):
                assert a["fast_calls"] > 1900
            if mode in ("trim", "fast", "expand", "trim_sample"):
                assert a["layers"] == 28
    checks = json.loads((OUT / "operator_check.json").read_text())
    assert len(checks["checks"]) == 44 and all(r[-1] == 0 for r in checks["checks"])
    freeze(
        OUT / "selection.json",
        {
            "jobs": JOBS,
            "pairs": [
                ["base", "fast"],
                ["base_b", "fast_b"],
                ["base", "trim"],
                ["base", "base_b"],
            ],
            "primary": "fast vs base and reverse run, same seed, 24 full online updates each",
            "secondary": "trim alone vs base",
            "bn": 64,
            "code": {
                s: sha(Path("experiments") / s)
                for s in [
                    "p23_main.py",
                    "p23_dispatch.sh",
                    "p23_expand.py",
                    "p23_ops.py",
                    "p23_prof.py",
                    "p23_prof.sh",
                    "p23_micro.py",
                ]
            },
        },
    )


if __name__ == "__main__":
    main()
