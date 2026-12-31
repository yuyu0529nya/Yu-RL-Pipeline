"""Freeze data, stopping rules, run order and endpoints before the six long jobs."""

import os
from pathlib import Path

from experiments.p23_plan import freeze, sha
from experiments.p25_plan import check_codes
from experiments.p26_task import (
    CAP,
    CHECKS,
    GPUS,
    LOG,
    OUT,
    SEEDS,
    SOURCE,
    prompt,
    read,
    tokenizer,
)
from experiments.r2_inputs import make, write
from experiments.r2_stats import save

JOBS = [
    ("verl", 271000),
    ("yu", 271000),
    ("yu", 271041),
    ("verl", 271041),
    ("verl", 271097),
    ("yu", 271097),
]


def prepare():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == GPUS
    assert sha(SOURCE) == read(Path("results/p0/bank.json"))["sha256"]
    OUT.mkdir(exist_ok=True, parents=True)
    t = tokenizer()
    data = read(SOURCE)
    bank = [
        {"task": r["task"], "x": prompt(t, r["x"], "full"), "gold": r["gold"]}
        for r in data
    ]
    assert len(bank) == 616 and len({tuple(r["x"]) for r in bank}) == 616
    assert all((i < 192) == (r["split"] == "train") for i, r in enumerate(data))
    assert not {r["task"] for r in bank[:192]} & {r["task"] for r in bank[192:]}
    write(LOG / "bank.json", bank)
    for seed in SEEDS:
        order = make(200, seed)
        write(LOG / f"{seed}.order", order)
        write(LOG / f"{seed}.json", {"train": [bank[i] for i in order]})
    pilot = [
        {k: v for k, v in r.items() if k != "text"}
        for rank in range(6)
        for r in read(LOG / f"probe/{rank}.json")
    ]
    assert len(pilot) == 96
    save(OUT / "pilot.csv", pilot)
    save(
        OUT / "cases.csv",
        [
            {
                "case": i,
                "task": r["task"],
                "split": "train" if i < 192 else "test",
                "source": data[i]["source"],
            }
            for i, r in enumerate(bank)
        ],
    )
    print("Prepared", len(bank), len(pilot), flush=True)


def version():
    root = Path(os.environ["VERL_SRC"]) / "verl"
    return {
        k: sha(root / k)
        for k in [
            "trainer/main_ppo.py",
            "trainer/ppo/ray_trainer.py",
            "workers/fsdp_workers.py",
            "workers/rollout/vllm_rollout/vllm_rollout_spmd.py",
            "workers/reward_manager/naive.py",
            "trainer/ppo/core_algos.py",
        ]
    }


def protocol():
    prior = Path("results/p25/report")
    scripts = {
        **read(prior / "protocol.json")["scripts"],
        **read(prior / "selection.json")["code"],
    }
    check_codes(scripts)
    for k in [
        "p25_main.py",
        "p26_task.py",
        "p26_reward.py",
        "p26_yu.py",
        "p26_eval.py",
        "p26_probe.py",
        "p26_queue.py",
        "p26_job.sh",
        "p26_plan.py",
        "r2_seed.py",
        "long_data.py",
        "run_verl_long.sh",
    ]:
        scripts[k] = sha(Path("experiments") / k)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == GPUS
    assert (
        sha(Path("long/adapter/adapter_model.safetensors"))
        == read(prior / "protocol.json")["adapter"]
    )
    return {
        "seeds": SEEDS,
        "jobs": JOBS,
        "model": Path(os.environ["MODEL"]).name,
        "adapter": read(prior / "protocol.json")["adapter"],
        "source": sha(SOURCE),
        "inputs": {
            k: sha(LOG / k)
            for k in [
                "bank.json",
                *[f"{seed}.{ext}" for seed in SEEDS for ext in ("order", "json")],
            ]
        },
        "gpus": GPUS,
        "width": 768,
        "cap": CAP,
        "train_steps": 200,
        "checkpoints": [0, *CHECKS],
        "prompts": 24,
        "responses": 4,
        "order": {s: make(200, s) for s in SEEDS},
        "scripts": scripts,
        "verl": version(),
        "seed_note": "Same shuffled epochs, vLLM engine seeds 0/41/97. Yu uses per-request streams. Token equivalence is not expected.",
        "generation": "Detailed English handover then NEXT_CALL JSON. No minimum, no padding counted, no forced EOS, no early cancellation. Temperature and top_p 1, top_k -1.",
        "reward": "Final JSON name and arguments exact match. Prose length and style have no reward.",
        "primary": "Answer tokens/s and 96 requests/step from online generation through update. P95 rank 190 of 200, include first step. Job throughput includes initialization, save and teardown. Common evaluation outside both.",
        "quality": "Fixed task-disjoint 424 greedy cases at 0/50/100/150/200 using a common vLLM stack. Primary final exact accuracy, paired bootstrap seeds and tasks. Training summary windows 25 steps. No best checkpoint selection.",
        "long_check": "Report actual length and clipping for both arms including last 25 steps. Mean >=512 on both arms for the whole workload and final window required to call the result sustained long generation.",
    }


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "prepare":
        prepare()
    else:
        freeze(OUT / "protocol.json", protocol())
