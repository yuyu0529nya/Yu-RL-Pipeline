"""Pre-register fixed-step and time-to-quality endpoints before main runs."""

import csv
import os
import statistics as st
from pathlib import Path

from experiments.p23_plan import freeze, sha
from experiments.p25_plan import check_codes
from experiments.p26_plan import JOBS, version
from experiments.p27_task import (
    CAP,
    CHECKS,
    GPUS,
    LOG,
    LR,
    OUT,
    SEEDS,
    STEPS,
    WIDTH,
    read,
)
from experiments.r2_inputs import make

GAINS = (5, 10, 15, 20)
PRIMARY = 5


def check_grad():
    with (OUT / "gradient.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(t["step"]) for t in rows] == list(range(1, 25))
    good = [r for r in rows if float(r["target"]) > 0]
    assert len(good) >= 20
    for key in ("", "split_"):
        assert st.mean(float(r[key + "cos"]) for r in good) >= 0.9999
        assert st.mean(float(r[key + "rel"]) for r in good) <= 0.01
    return len(good)


def protocol():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == GPUS
    previous = read(Path("results/p26/report/protocol.json"))
    scripts = previous["scripts"].copy()
    check_codes(scripts)
    for k in [
        "p27_data.py",
        "p27_task.py",
        "p27_job.sh",
        "p27_grad.py",
        "p27_eval.py",
        "p27_route.py",
        "p27_loss.py",
        "p27_yu.py",
        "p27_plan.py",
        "p27_queue.py",
        "p0_shards.py",
        "p0_observer.py",
        "p26_plan.py",
        "p26_eval.py",
        "p15_order.py",
        "p27_metrics.py",
    ]:
        scripts[k] = sha(Path("experiments") / k)
    adapter = sha(Path("long/adapter/adapter_model.safetensors"))
    assert adapter == previous["adapter"] and version() == previous["verl"]
    for seed in SEEDS:
        assert make(STEPS, seed) == read(LOG / f"{seed}.order")
    return {
        "model": Path(os.environ["MODEL"]).name,
        "adapter": adapter,
        "scripts": scripts,
        "verl": version(),
        "gpus": GPUS,
        "grad_steps": check_grad(),
        "gradient_sha": sha(OUT / "gradient.csv"),
        "inputs": {
            f: sha(LOG / f)
            for f in [
                "bank.json",
                *[f"{s}.{ext}" for s in SEEDS for ext in ("order", "json")],
            ]
        },
        "cases": sha(OUT / "cases.csv"),
        "jobs": JOBS,
        "seeds": SEEDS,
        "width": WIDTH,
        "cap": CAP,
        "steps": STEPS,
        "lr": LR,
        "sampling": "24 unique prompts per step, four completions with temperature 1, top_p 1 and no early cancellation. Full shuffled epochs. Different engine vs request streams.",
        "effective": "At least 25% of 4-response groups with nonconstant training reward over all 200 steps. Report exact call and strict joint variation separately.",
        "quality": "Greedy joint success: exact next call, user turn count and ordered call history, ten numbered sections and >=512 body tokens. Also report exact call alone.",
        "checks": [0, *CHECKS],
        "primary_pp": PRIMARY,
        "sensitivity_pp": GAINS,
        "gate": "Joint >= initial + target in percentage points, call >= initial - 2pp and mean response >=512, two consecutive checkpoints, cost through second. No interpolation. Require all three pairs to compare total savings.",
        "cost": "Cumulative sum of step time x 6 / 3600. Include first step, generation, reward and actor. Report full job separately. Common evaluations, pilot and gradient checks excluded.",
        "final": "Endpoint at 200, resample task and paired seed together, 20000 draws. Require lower bounds above -2 pp on both joint and exact call for a non-inferiority claim.",
    }


if __name__ == "__main__":
    freeze(OUT / "protocol.json", protocol())
