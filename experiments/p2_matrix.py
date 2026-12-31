"""Run the matched, single-host length experiment. Keep each run in its own directory."""

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("results/p2")
LOG = Path("long/p2")
CAPS = (1024, 256, 512, 2048)
# Rotate the order over the first three cap settings. Never overlap GPU jobs.
MATRIX = [
    (arm, cap)
    for index, cap in enumerate(CAPS)
    for arm in (
        ("base", "tuned", "yu"),
        ("yu", "base", "tuned"),
        ("tuned", "yu", "base"),
        ("base", "yu", "tuned"),
    )[index]
]


def cmd(arm, cap, n=24, alias=None):
    if arm == "mesh":
        assert cap == 2048 and n == 24 and alias is None
        return ["bash", "experiments/p2_mesh.sh", "mesh_2048"]
    tool = "verl" if arm in ("base", "tuned") else "yu"
    return [
        "bash",
        f"experiments/p2_{tool}.sh",
        arm,
        str(cap),
        str(n),
        alias or f"{arm}_{cap}",
    ]


def job(arm, cap, n=24, alias=None):
    from experiments.r2_jobs import wait_for_gpus

    command = cmd(arm, cap, n, alias)
    name = command[-1]
    exit_file = LOG / f"{name}.exit"
    directory = ROOT / name
    if exit_file.exists():
        if exit_file.read_text().strip() != "0":
            raise RuntimeError(f"Prior failure: {name}")
        marker = directory / (
            "steps.txt" if arm in ("base", "tuned", "mesh") else "steps.jsonl"
        )
        assert sum(1 for _ in marker.open()) == n
        print("Completed", name, flush=True)
        return
    wait_for_gpus()
    assert not directory.exists()
    with (LOG / f"{name}.log").open("x") as f:
        t = time.time()
        print("START", name, time.ctime(), flush=True)
        result = subprocess.run(
            command, stdout=f, stderr=subprocess.STDOUT, check=False
        )
    metadata = {
        "command": command,
        "start": t,
        "end": time.time(),
        "returncode": result.returncode,
    }
    (LOG / f"{name}.json").write_text(json.dumps(metadata))
    exit_file.write_text(str(result.returncode) + "\n")
    print("DONE", name, time.ctime(), result.returncode, flush=True)
    result.check_returncode()


def freeze():
    from experiments.r2_inputs import make

    path = ROOT / "report/protocol.json"
    order = make(24, 271000)
    cfg = {
        "seed": 271000,
        "steps": 24,
        "prompts": 24,
        "responses": 4,
        "prompt_tokens": 768,
        "matrix": MATRIX,
        "order": order,
        "grpo": "uniform, same policy, one AdamW update per step",
        "native": "veRL 0.6.1, FSDP 3, microbatch 4",
        "tuned": "veRL 0.6.1, FSDP 2, microbatch 8",
        "yu": "shared MLP, dense, deterministic GEMV, request seeds and ordered sum",
        "gpu_ids": os.environ["CUDA_VISIBLE_DEVICES"],
        "primary_cap": 1024,
        "goals": {
            "yu_over_base_tokens_s": 3,
            "scheduler_mixed_per_second": 1.15,
            "scheduler_p95_ratio": 0.9,
        },
        "hashes": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path("results/long/rows.json"),
                Path("long/adapter/adapter_model.safetensors"),
                Path("experiments/run_verl_long.sh"),
                Path("experiments/p2_verl.sh"),
                Path(os.environ["VERL_SRC"]) / "verl/trainer/ppo/ray_trainer.py",
                Path(os.environ["VERL_SRC"]) / "verl/workers/actor/dp_actor.py",
            ]
        },
    }
    data = json.dumps(cfg, indent=2)
    if path.exists():
        assert path.read_text() == data
    else:
        path.write_text(data)


def main():
    LOG.mkdir(exist_ok=True, parents=True)
    (ROOT / "report").mkdir(exist_ok=True, parents=True)
    with (LOG / "matrix.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze()
        if "freeze" in sys.argv:
            return
        for arm, cap in MATRIX:
            if arm == "tuned" and cap == 2048 and "mesh" in sys.argv:
                job("mesh", cap)
            else:
                job(arm, cap)


if __name__ == "__main__":
    main()
