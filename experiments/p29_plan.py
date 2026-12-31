"""Lock paired 200-step runs, the three single-factor controls and cold replays."""

import os
from pathlib import Path

from experiments.p23_plan import freeze, sha
from experiments.p25_plan import check_codes
from experiments.p26_plan import JOBS as MAIN
from experiments.p26_plan import version
from experiments.p27_task import CAP, GPUS, SEEDS, STEPS, WIDTH, read
from experiments.p28_plan import CHECKS
from experiments.p28_plan import checkpoint as previous
from experiments.p29_eval import LOG, OUT, ROOT
from experiments.r2_inputs import make

CONTROLS = [
    (a, s)
    for s, order in zip(
        SEEDS,
        [("data", "lr", "stock"), ("stock", "data", "lr"), ("lr", "stock", "data")],
    )
    for a in order
]
JOBS = MAIN + CONTROLS
EVALS = (
    "primary",
    "primary_cold",
    "primary_stress",
    "curve",
    "prior",
    "controls",
    "controls_cold",
    "controls_stress",
)


def checkpoint(name, k):
    if name.startswith("prior_"):
        return previous(name[6:], k)
    if k == 0:
        assert name == "initial"
        return previous(name, 0)
    assert name in {f"{a}_{s}" for a, s in JOBS} and k in range(20, 201, 20)
    return (
        ROOT
        / name
        / (
            f"global_step_{k}/actor/lora_adapter"
            if name.startswith("verl_")
            else f"v{k}"
        )
    )


def evaluations(mode):
    assert mode in EVALS
    if mode == "curve":
        return [(f"{a}_{s}", k) for k in CHECKS if k != STEPS for a, s in MAIN]
    if mode == "prior":
        return [(f"prior_{a}_{s}", STEPS) for a, s in MAIN]
    group = CONTROLS if mode.startswith("controls") else MAIN
    if mode.endswith("_cold"):
        group = group[::-1]
    return [(f"{a}_{s}", STEPS) for a, s in group]


def method():
    return {
        "primary": "Yu vs native veRL 0.6.1, independent 200-step GRPO from the same Qwen2.5-7B-Instruct Q/V rank-8 adapter. No selection. Original P28 770 prompts; same 19 tasks, already used for diagnosis.",
        "quality": "Strict joint and exact call success. First cold engine only. For BOTH, 95% paired crossed percentile CI lower bound of Yu minus veRL must exceed -2 pp; p26_stats.paired_eval, 20000 draws, seed 271000. No averaging of repeats.",
        "cost": "Six times summed train step seconds and six times full monitor seconds (startup through save and exit), summed over all seeds per arm. BOTH savings >=50%. Offline evaluation, ablations and pilots outside cost.",
        "determinism": "Also require exact token ID replay on every primary endpoint with fresh processes and reversed adapter order, same GPU assignment. Non-atomic LoRA A, fixed request origins, no prefix cache. Greedy with unmodified 1280/EOS.",
        "secondary": "Extra full generation for 748 USER-split histories in original slots, keep 22 unchanged. Count paired correctness and +1 response separately. Re-evaluate P28 endpoints under same engine.",
        "conditions": {
            "verl": "mix, cosine 8e-5 to 2e-5, native veRL trainer and vLLM",
            "yu": "mix, cosine 8e-5 to 2e-5, continuous stream with compact sampler",
            "data": "as yu, restore 192 fixed P28 histories for 25 epochs",
            "lr": "as yu, constant 5e-5, same total steps",
            "stock": "as yu, restore stock vLLM sampler only. Same continuous batched RNG and backbone kernels",
        },
        "model": "Qwen2.5-7B-Instruct",
        "gpus": GPUS,
        "steps": STEPS,
        "seeds": list(SEEDS),
        "cap": CAP,
        "width": WIDTH,
        "jobs": list(map(list, JOBS)),
        "evals": {m: list(map(list, evaluations(m))) for m in EVALS},
        "margin_pp": 2.0,
        "target": 0.5,
        "draws": 20000,
    }


def protocol():
    p = method()
    assert (
        os.environ["CUDA_VISIBLE_DEVICES"] == GPUS
        and Path(os.environ["MODEL"]).name == p["model"]
    )
    old = read(Path("results/p28/report/protocol.json"))
    assert (
        version() == old["verl"]
        and sha(checkpoint("initial", 0) / "adapter_model.safetensors")
        == old["adapter"]
    )
    scripts = old["scripts"].copy()
    check_codes(scripts)
    for fn in (
        "p29_data.py",
        "p29_plan.py",
        "p29_job.sh",
        "p29_yu.py",
        "p29_queue.py",
        "p29_eval.py",
        "p29_metrics.py",
        "p28_yu.py",
        "p28_sample.py",
        "p15_shrink.py",
        "p26_stats.py",
        "p27_task.py",
        "p27_data.py",
        "p28_metrics.py",
        "guard.py",
    ):
        scripts[fn] = sha(Path("experiments") / fn)
    prior = Path("long/p28")
    assert sha(OUT / "cases.csv") == old["cases"]
    assert all(sha(prior / f) == v for f, v in old["inputs"].items())
    old_bank = read(prior / "bank.json")
    mix = read(LOG / "mix.json")
    assert len(mix) == 4800 and len(old_bank) == 962
    for i, row in enumerate(mix):
        orig = old_bank[i % 192]
        assert (
            row["task"] == orig["task"]
            and row["gold"]["call"]["name"] == orig["gold"]["call"]["name"]
        )
        assert 0 < len(row["x"]) <= WIDTH and 151643 not in row["x"]
    for seed in SEEDS:
        order = read(LOG / f"{seed}.order")
        assert sorted(order) == list(range(4800)) and [v % 192 for v in order] == make(
            STEPS, seed
        ) == read(prior / f"{seed}.order")
        assert read(LOG / f"{seed}.json")["train"] == [mix[i] for i in order]
    files = [
        LOG / "mix.json",
        LOG / "stress.json",
        prior / "bank.json",
        *[LOG / f"{s}.{ext}" for s in SEEDS for ext in ("order", "json")],
        *[prior / f"{s}.order" for s in SEEDS],
    ]
    return {
        **p,
        "scripts": scripts,
        "verl": old["verl"],
        "adapter": old["adapter"],
        "inputs": {str(f): sha(f) for f in files},
        "indexes": {
            f: sha(OUT / f) for f in ("mix.csv", "stress_cases.csv", "cases.csv")
        },
        "prior": {
            name: sha(checkpoint(name, k) / "adapter_model.safetensors")
            for name, k in evaluations("prior")
        },
    }


if __name__ == "__main__":
    freeze(OUT / "protocol.json", protocol())
