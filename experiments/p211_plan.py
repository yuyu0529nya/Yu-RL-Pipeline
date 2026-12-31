"""Eight-GPU matched online GRPO experiment, with a separate sampling control."""

import os
from pathlib import Path

from experiments.p23_plan import freeze, sha
from experiments.p26_plan import version
from experiments.p27_task import SEEDS, read
from experiments.p28_plan import CHECKS

BASE = Path("long/p28/bank.json")
ROOT = Path("results/p211")
LOG = Path("long/p211")
OUT = ROOT / "report"
PREV = Path("results/p210/report")
DEVICES = "0,1,2,3,4,5,6,7"
ARMS = ("verl", "iid", "yu")
JOBS = [(ARMS[(j + i) % 3], s) for i, s in enumerate(SEEDS) for j in range(3)]
EVALS = ("primary", "primary_cold", "primary_stress", "prior", "curve")


def schedule(mode):
    assert mode in EVALS
    names = [f"{a}_{s}" for a, s in JOBS]
    if mode == "prior":
        return [("previous_" + n, 200) for n in names if not n.startswith("iid_")]
    if mode == "curve":
        return [(n, k) for k in CHECKS if k != 200 for n in names]
    return [(n, 200) for n in (names[::-1] if mode == "primary_cold" else names)]


def adapter(name, k, root=ROOT):
    if name.startswith("previous_"):
        name = name.removeprefix("previous_")
        root = PREV.parent
    return (
        root
        / name
        / (
            f"global_step_{k}/actor/lora_adapter"
            if name.startswith("verl_")
            else f"v{k}"
        )
    )


def protocol():
    prev = read(PREV / "protocol.json")
    for k in ("cases.csv", "stress_cases.csv"):
        assert sha(PREV / k) == sha(OUT / k)
    return {
        "primary": "200-step online Yu stratified vs unmodified veRL 0.6.1 using common custom dataset, task reward and rollout seed plugin. No selection. Same 770 prompts, previously used for diagnosis.",
        "control": "iid uses the same pipeline as Yu but independent sampling. Each arm sees exactly the same 4800 training prompts in the same order within seed. The extra arm is not eligible for primary selection.",
        "cost": "8 GPUs x sum of seconds / 3600 for both train loop and full job including startup and saving, excluding shared evaluation, probes and the distinct control. Both savings >=50%.",
        "single": "Report exact count and joint hits for 1 USER across seeds against both prior Yu and current native, late training last 40 steps, and 2,3,4+ distributions. No replacement of primary endpoint.",
        **{
            k: prev[k]
            for k in (
                "quality",
                "determinism",
                "model",
                "steps",
                "seeds",
                "width",
                "cap",
                "margin_pp",
                "target",
                "draws",
                "verl",
                "adapter",
            )
        },
        "gpus": DEVICES,
        "jobs": list(map(list, JOBS)),
        "evals": {m: list(map(list, schedule(m))) for m in EVALS},
        "batch": [24, 4],
        "temperature": 1.0,
        "lr": [8e-5, 2e-5],
        "lora": [8, 16],
        "fsdp": 4,
        "source_protocol": sha(PREV / "protocol.json"),
        "inputs": {
            k: sha(OUT / k)
            for k in ("inputs.json", "mix.csv", "cases.csv", "stress_cases.csv")
        },
        "scripts": {
            **prev["scripts"],
            **{
                k: sha(Path("experiments") / k)
                for k in ("p211_data.py", "p211_plan.py", "p211_job.sh", "p211_eval.py")
            },
        },
    }


def check():
    assert __debug__
    from experiments.p211_data import verify_raw

    verify_raw()
    p = protocol()
    assert p["verl"] == version()
    assert p["model"] == Path(os.environ["MODEL"]).name
    assert p["adapter"] == sha(Path("long/adapter/adapter_model.safetensors"))
    for k, h in p["scripts"].items():
        assert sha(Path("experiments") / k) == h, k
    freeze(OUT / "protocol.json", p)


if __name__ == "__main__":
    check()
