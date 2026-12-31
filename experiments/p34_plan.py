"""Matched six-L40S 24-step online runs, separately from exploratory probes."""

import sys
from pathlib import Path

from experiments.p23_plan import sha
from experiments.p27_task import SEEDS
from experiments.p32_plan import OUT, protocol
from experiments.p34_control import ROOT, control, execute

# Vary order between seeds and measure the original external baseline afresh.
PAIRS = [("base_a", "fast_a"), ("fast_b", "base_b"), ("base_c", "fast_c")]
PRIMARY = [j for a, b in PAIRS for j in (f"verl_{a[-1]}", a, b)]
CONTROL = ["ref_a", "gather_a", "overlap_a", "decode_a", "train_a", "combo_a"]
DECODE = "gate+vocab+final"
TRAIN = "shared+head"
DIAGNOSTICS = {
    **{f"fast_{s}": ("dense", DECODE, TRAIN) for s in "abc"},
    "train_a": ("dense", "none", TRAIN),
    "combo_a": ("dense", DECODE, TRAIN),
    "decode_a": ("dense", DECODE, "mlp"),
    "gather_a": ("gather", "none", "mlp"),
    "overlap_a": ("overlap", "none", "mlp"),
}


def jobs():
    return PRIMARY + CONTROL


def manifest():
    base = protocol("mlp")
    scripts = sorted(
        f
        for f in Path("experiments").glob("p3[34]_*")
        if f.suffix in {".py", ".sh", ".cu"}
        and not f.stem.endswith(("report", "chart", "export", "nsys"))
    )
    return {
        "parent": sha(OUT / "protocol.json"),
        **{
            key: base[key]
            for key in (
                "model",
                "adapter",
                "inputs",
                "gpus",
                "steps",
                "batch",
                "seed",
                "cap",
                "width",
                "temperature",
            )
        },
        "scope": "Three paired 24-update runs. Report aggregate loop and full job performance. The external baseline is the original veRL PPO trainer with GRPO and its own rollout sampler.",
        "control": "One seed with deterministic LoRA-A for six Yu variants. Check exact token, reward, gradient norm, state and adapter digests at all updates.",
        "evaluation": "Each of nine final adapters on 770 held-out prefixes, deterministic greedy decoding with six shards. Repeat on cold engines in reverse order.",
        "jobs": jobs(),
        "settings": {k: list(v) for k, v in DIAGNOSTICS.items()},
        "scripts": {p.name: sha(p) for p in scripts},
    }


def launch(name, comm, decode, train, n=24):
    label = name.split("_")[-1]
    assert label in ("a", "b", "c") and n in (2, 24)
    seed = str(SEEDS["abc".index(label)])
    projection = "native" if name.startswith("fast_") else "stable"
    execute(
        name,
        [
            "bash",
            "experiments/p34_job.sh",
            str(ROOT / name),
            seed,
            str(n),
            projection,
            comm,
            decode,
            train,
        ],
    )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        assert name in jobs()
        if name.startswith(("ref_", "base_", "verl_")):
            control(name)
        else:
            launch(name, *DIAGNOSTICS[name])
