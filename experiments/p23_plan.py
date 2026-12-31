"""Freeze baseline, matched sequence and acceptance criteria before profiling."""

import hashlib
import json
import os
from pathlib import Path

ROOT = Path("results/p23")
OUT = ROOT / "report"
LOG = Path("long/p23")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def freeze(file, value):
    data = json.dumps(value, indent=2) + "\n"
    if file.exists():
        if data != file.read_text():
            raise ValueError(f"Cannot change frozen protocol {file}")
    else:
        with file.open("x") as f:
            f.write(data)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ids = os.environ["CUDA_VISIBLE_DEVICES"]
    assert ids == "0,1,3,4,5,7"
    cfg = json.loads(Path("results/p2/report/protocol.json").read_text())
    script_names = [
        "dispatch.py",
        "run_dispatch.sh",
        "p2_gate.py",
        "p15_gemv.py",
        "p15_shrink.py",
        "p15_order.py",
        "long_live.py",
        "long_slime.py",
        "p23_run.sh",
    ]
    order = json.loads(Path("long/r2/24-271000.order").read_text())
    assert order == cfg["order"]
    freeze(
        OUT / "protocol.json",
        {
            "control": "base = fresh P2 safe_2048",
            "gpus": ids,
            "seed": 271000,
            "steps": 24,
            "cap": 2048,
            "prompt": 768,
            "responses": 4,
            "order": order,
            "same_config_except_output": True,
            "p95": "nearest rank 23/24 of full training step, include step 1",
            "goal_s": 52.47,
            "stretch": "reduce P95 by at least 10% vs fresh safe control",
            "checks": [
                "all tokens including canceled prefixes",
                "cancellation decisions",
                "rewards",
                "gradient norms",
                "weight hashes",
                "adapter files",
                "48 greedy checks before and after",
            ],
            "measurements": "Fresh P2 control, operator microbenchmark, isolated slow-rank probes, online candidate and reversed-order repeat. Keep failures separately.",
            "probe_steps": [13, 16],
            "perf_scope": "training steps, excludes initialization and evaluation",
            "scripts": {s: sha(Path("experiments") / s) for s in script_names},
            "adapter": sha(Path("long/adapter/adapter_model.safetensors")),
            "inputs": sha(Path("results/long/rows.json")),
        },
    )


if __name__ == "__main__":
    main()
