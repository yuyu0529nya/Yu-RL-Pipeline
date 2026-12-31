"""Gate live P2-5 training on closed-loop sampling and gradient agreement."""

from pathlib import Path

from experiments.p23_plan import freeze, sha
from experiments.p25_install import MODES
from experiments.p25_plan import OUT, ROOT, check_codes, load

JOBS = [
    ("base", "base"),
    ("tile", "tile"),
    ("tail", "tail"),
    ("both", "both"),
    ("both_b", "both"),
    ("base_b", "base"),
]
PAIRS = [
    ("base", "tile"),
    ("base", "tail"),
    ("base", "both"),
    ("base_b", "both_b"),
    ("tile", "both"),
    ("tail", "both"),
    ("base", "base_b"),
]
TAGS = ["base-a", "tile-a", "tile-b", "base-b", "base-c", "tile-c"]


def main():
    check_codes(load(OUT / "protocol.json")["scripts"])
    for m, mode in MODES.items():
        rows = load(ROOT / "search" / f"gate_{m}.json")["samples"]
        ref, chosen = rows[0], next(r for r in rows if r["mode"] == str(mode))
        assert chosen["diff"] == 0 and chosen["checked"] > 0
        if m > 1:
            assert chosen["median_us"] < ref["median_us"]
    for step in (13, 16):
        live = [load(ROOT / "prof" / f"{tag}_{step}.json")["info"] for tag in TAGS]
        assert len({r["digest"] for r in live}) == 1 and all(
            r["diffs"] == 0 for r in live
        )
    grads = load(ROOT / "grad4/0.json")
    assert [v["step"] for v in grads] == [1, 13, 16, 4]
    for v in grads:
        assert v["params"] == 2523136 and v["ordered"]["mismatch"] == 0
    paths = [
        "p25_" + f + ".py"
        for f in ["install", "ops", "route", "main", "precision", "split"]
    ] + ["p25_mma.cu", "p25_build.sh", "p25_dispatch.sh"]
    freeze(
        OUT / "selection.json",
        {
            "jobs": [[k, "fast"] for k, _ in JOBS],
            "variants": dict(JOBS),
            "pairs": PAIRS,
            "control": "P2-4 wide_3. Both vs base in forward and reverse order. Same seed, not independent convergence.",
            "isolation": "tile = 27 cached gate/up projections; tail = response-sharded backprop with BF16 precision alignment",
            "modes": MODES,
            "code": {p: sha(Path("experiments") / p) for p in paths},
            "down": "Keep P2-4: slow and mismatched for m=2/4. m=12 is microbenchmark-only.",
            "guard": "No mismatches in all real answer/logprob/rank probes and selected complete LoRA gradients.",
        },
    )


if __name__ == "__main__":
    main()
