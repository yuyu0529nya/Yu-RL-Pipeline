"""P3-2 primary paired jobs and a separate deterministic scheduling experiment."""

from pathlib import Path

from experiments.p23_plan import sha
from experiments.p27_task import SEEDS, read
from experiments.p31_devices import mapping
from experiments.p211_plan import OUT as P211
from experiments.p211_queue import SCALE

LOG = Path("long/p32")
ROOT = Path("results/p32")
OUT = ROOT / "report"
GPUS = "0,1,2,3,6,7"
SOURCE = SCALE / "report"
STEPS = 24
SCRIPTS = (
    "p32_plan.py",
    "p32_queue.py",
    "p32_route.py",
    "p32_yu.py",
    "p32_job.sh",
    "p32_compact.py",
    "p32_probe.py",
)
PRIMARY = [("base_" + c, "pool_" + c) for c in "abc"]
DIAGNOSTICS = [
    ("ref", "queue", "dispatch only"),
    ("ref", "trim", "masked work only"),
    ("ref", "dynamic", "combined"),
    ("trim", "dynamic", "dispatch given bounded work"),
    ("queue", "dynamic", "bounded work given dispatch"),
    ("fixed", "dynamic", "local ownership vs global queue"),
    ("barrier", "dynamic", "without vs with overlap"),
    ("dynamic", "early", "speculative co-location"),
    ("ref_r", "dynamic_r", "combined, reverse order"),
]
STABLE = (
    "ref",
    "queue",
    "trim",
    "dynamic",
    "fixed",
    "barrier",
    "early",
    "dynamic_r",
    "ref_r",
)


def matrix(kernel):
    # The first comparison starts with the exact published launch script.
    a, b, c = SEEDS
    pairs = [
        ("base_a", a, "native", "legacy", "dense"),
        ("pool_a", a, "native", "pool", kernel),
        ("pool_b", b, "native", "pool", kernel),
        ("base_b", b, "native", "legacy", "dense"),
        ("base_c", c, "native", "legacy", "dense"),
        ("pool_c", c, "native", "pool", kernel),
    ]
    controls = [
        ("ref", "legacy", "dense"),
        ("queue", "pool", "dense"),
        ("trim", "legacy", kernel),
        ("dynamic", "pool", kernel),
        ("fixed", "local", kernel),
        ("barrier", "barrier", kernel),
        ("early", "early", kernel),
        ("dynamic_r", "pool", kernel),
        ("ref_r", "legacy", "dense"),
    ]
    assert [name for name, *_ in controls] == list(STABLE)
    return pairs + [(tag, a, "stable", mode, kind) for tag, mode, kind in controls]


def protocol(kernel):
    assert __debug__ and kernel in (
        "compact",
        "both_aligned",
        "mlp",
        "aligned",
        "head",
        "dense",
    )
    assert tuple(map(int, GPUS.split(","))) == mapping(6)
    assert SEEDS[0] == 271000
    p = read(P211 / "protocol.json")
    return {
        "parent": sha(SOURCE / "protocol.json"),
        "placement": sha(SOURCE / "placement.json"),
        "implementation": sha(P211 / "implementation.json"),
        "model": p["model"],
        "adapter": p["adapter"],
        "inputs": p["inputs"],
        "gpus": GPUS,
        "steps": STEPS,
        "batch": [24, 4],
        "seed": list(SEEDS),
        "cap": 1280,
        "width": 1536,
        "temperature": 1.0,
        "arm": "yu",
        "kernel": kernel,
        "primary": "P3-1 native vLLM LoRA-A path, same initial adapter, seeds and stratified sampler. Three pairs, 24 independent online steps each. Sum tokens / sum seconds, nearest rank P95 on 72 steps. GPU busy averaged per job and weighted by job duration. Also show individual pairs. The earlier P3-1 job is historical only.",
        "controls": "Repeat all scheduler controls with deterministic LoRA-A on both sides, independent of primary. Stable controls and order reversal are one seed. Compare token IDs, rewards, learning rates, gradient norms and every adapter at every step.",
        "timing": "Monotonic seconds. Generation ends once all producer streams are drained even if ready groups are waiting. Backward tail ends after every group returns. No readiness waits moved outside the measured step.",
        "jobs": {
            name: {"seed": s, "projection": proj, "scheduler": mode, "kernel": kind}
            for name, s, proj, mode, kind in matrix(kernel)
        },
        "diagnostic_pairs": list(map(list, DIAGNOSTICS)),
        "primary_pairs": list(map(list, PRIMARY)),
        "scripts": {k: sha(Path("experiments") / k) for k in SCRIPTS},
    }
