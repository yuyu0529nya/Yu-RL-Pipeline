"""Lock the online P2-4 variant after numerical and live slow-rank checks."""

import json
import statistics as st
from pathlib import Path

from experiments.p23_plan import freeze, sha
from experiments.p24_plan import OUT, ROOT

JOBS = [
    ("base", "base"),
    ("share", "share"),
    ("wide", "wide_3"),
    ("wide_b", "wide_3"),
    ("base_b", "base"),
]
PAIRS = [
    ("base", "wide"),
    ("base_b", "wide_b"),
    ("share", "wide"),
    ("base", "share"),
    ("base", "base_b"),
]
MODES = {
    "prof": ("base-a", "gate_5-a", "both_3-a", "both_3-b", "gate_5-b", "base-b"),
    "wideprobe": ("wide_3-a", "base-a", "wide_3-b", "base-b", "wide_3-c", "base-c"),
}


def main():
    check = json.loads((OUT / "codec.json").read_text())
    assert len(check["patterns"]) == 8 and all(
        t["errors"] == 0 and t["tested"] == 65536 for t in check["patterns"]
    )
    for kind in ("gate", "down"):
        data = json.loads((ROOT / "micro" / (kind + ".json")).read_text())
        chosen = next(d for d in data if d["variant"] == "3")
        native = next(d for d in data if d["m"] == 1 and d["variant"] == "native")
        assert (
            chosen["checked"] > 0
            and chosen["diff"] == 0
            and chosen["median"] < native["median"]
        )
    for step in [13, 16]:
        digests = set()
        times = {}
        for folder, modes in MODES.items():
            for tag in modes:
                d = json.loads((ROOT / folder / f"{tag}_{step}.json").read_text())
                r = d["info"]
                assert r["requests"] == 16 and r["diffs"] == 0 and r["mode"] == tag
                digests.add(r["digest"])
                window = d["stages"][1829:2030]
                assert len(window) == 201 and all(t["n"] == 1 for t in window)
                if folder == "wideprobe":
                    times.setdefault(tag.split("-")[0], []).append(
                        st.mean(t["elapsed"] for t in window)
                    )
        assert len(digests) == 1 and max(times["wide_3"]) < min(times["base"])
        print(step, times)
    paths = [
        p
        for p in sorted(Path("experiments").glob("p24_*"))
        if p.suffix in (".py", ".cu", ".cuh", ".sh")
        and p.stem
        not in ("p24_report", "p24_chart", "p24_reproduce", "p24_verify", "p24_export")
    ]
    paths.append(Path("experiments/p23_prof.py"))
    freeze(
        OUT / "selection.json",
        {
            "jobs": [[n, "fast"] for n, v in JOBS],
            "variants": dict(JOBS),
            "pairs": PAIRS,
            "variant": "wide_3",
            "code": {p.name: sha(p) for p in paths},
            "primary": "fresh P2-3 and P2-4, then reversed order, same seed",
            "isolation": "shared frozen attention/embedding/head with native GEMV vs same sharing and lossless GEMV",
            "micro": "same GPU CUDA Graph, rotate order, 20 samples per shape, median",
            "kernel": "FP32 32-lane ordered reductions, 4 warps/block, 4-way loop unroll, one token only",
        },
    )


if __name__ == "__main__":
    main()
