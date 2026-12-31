"""Commit evaluation splits, end points, training schedule and scripts before timing."""

import math
import os
from pathlib import Path

from experiments.p23_plan import freeze, sha
from experiments.p25_plan import check_codes
from experiments.p26_plan import JOBS, version
from experiments.p27_task import CAP, GPUS, SEEDS, STEPS, WIDTH, read
from experiments.p28_data import LOG, OUT, ROOT, SOURCE_SHA
from experiments.r2_inputs import make

PEAK = 8e-5
MIN = 0.25
MARGIN = 2.0
CHECKS = (40, 80, 120, 140, 160, 180, 200)
PRIOR_CHECKS = (160, 180, 200)


def rate(step):
    assert 0 <= step < STEPS
    return PEAK * max(
        MIN, math.cos(math.pi * (step / STEPS)) * ((1 - MIN) * 0.5) + (1 + MIN) * 0.5
    )


def policies():
    yield "initial", 0
    for k in CHECKS:
        for seed in SEEDS:
            for arm in ["verl", "yu"]:
                yield f"{arm}_{seed}", k
                if k in PRIOR_CHECKS:
                    yield f"prior_{arm}_{seed}", k


def checkpoint(name, k):
    if k == 0:
        assert name == "initial"
        return Path("long/adapter")
    root = ROOT
    if name.startswith("prior_"):
        root = Path("results/p27")
        name = name[6:]
    return (
        root
        / name
        / (
            f"global_step_{k}/actor/lora_adapter"
            if name.startswith("verl")
            else f"v{k}"
        )
    )


def method():
    return {
        "primary": "Step 200, combined 770 cases. Joint success AND exact call. Yu minus veRL, paired crossed resampling of 19 tasks and 3 seeds, 20000 draws, 95% percentile intervals. BOTH lower bounds strictly above -2 pp. No checkpoint selection.",
        "margin_pp": MARGIN,
        "cost": "All 600 steps per arm, six times sum of measured step seconds / 3600. Also require >=50% savings including job startup, checkpoint writing and exit. Shared offline evaluation, probes and idle gaps excluded.",
        "target": 0.5,
        "secondary": "Report new 525 and old 245 separately. Compare late steps 160,180,200 against previous P2-7 on same evaluator. No threshold substitution.",
        "schedule": "cosine",
        "lr": PEAK,
        "min_ratio": MIN,
        "steps": STEPS,
        "jobs": list(map(list, JOBS)),
        "seeds": list(SEEDS),
        "checks": list(CHECKS),
        "prior_checks": list(PRIOR_CHECKS),
        "width": WIDTH,
        "cap": CAP,
        "gpus": GPUS,
        "model": "Qwen2.5-7B-Instruct",
        "archive": SOURCE_SHA,
        "training": "Replace 32 two-turn training cases with other histories of the same task and target tool. Keep order and scoring of P2-7, 24 x 4, T=1, full EOS, no cancellation, one AdamW update per batch. Yu continuous batched V0 sampler with lexicographic request order, native Punica shrink and P24/P25 backbone kernels.",
    }


def protocol():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == GPUS
    old = read(Path("results/p27/report/protocol.json"))
    assert old["verl"] == version()
    scripts = old["scripts"].copy()
    check_codes(scripts)
    for k in [
        "p28_data.py",
        "p28_sample.py",
        "p28_yu.py",
        "p28_job.sh",
        "p28_eval.py",
        "p28_plan.py",
        "p28_queue.py",
        "p26_stats.py",
        "p28_probe.py",
        "p28_metrics.py",
        "p28_observer.py",
        "r2_seed.py",
        "run_verl_long.sh",
    ]:
        scripts[k] = sha(Path("experiments") / k)
    bank = read(LOG / "bank.json")
    prior = read(Path("long/p27/bank.json"))
    assert bank[192:437] == prior[192:] and len(bank) == 962
    assert sum(a != b for a, b in zip(prior[:192], bank[:192])) == 32
    assert sum(t["gold"]["evidence"]["user_turns"] == 2 for t in bank[:192]) == 128
    for a, b in zip(prior[:192], bank[:192]):
        assert (
            a["task"] == b["task"]
            and a["gold"]["call"]["name"] == b["gold"]["call"]["name"]
        )
    for seed in SEEDS:
        assert make(STEPS, seed) == read(LOG / f"{seed}.order")
        name = f"{seed}.order"
        assert sha(LOG / name) == old["inputs"][name]
        assert read(LOG / f"{seed}.json")["train"] == [
            bank[i] for i in make(STEPS, seed)
        ]
    adapter = sha(checkpoint("initial", 0) / "adapter_model.safetensors")
    assert adapter == old["adapter"]
    p = method()
    assert Path(os.environ["MODEL"]).name == p["model"]
    return {
        **p,
        "scripts": scripts,
        "verl": old["verl"],
        "adapter": adapter,
        "inputs": {k: sha(LOG / k) for k in old["inputs"]},
        "cases": sha(OUT / "cases.csv"),
        "source": sha(OUT / "source.csv"),
        "changes": sha(OUT / "changes.csv"),
        "prior": {
            name + "_" + str(k): sha(checkpoint(name, k) / "adapter_model.safetensors")
            for name, k in policies()
            if name.startswith("prior_")
        },
    }


if __name__ == "__main__":
    freeze(OUT / "protocol.json", protocol())
