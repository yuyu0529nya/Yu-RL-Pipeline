"""Reference P2-4 wide_3. Lock train, inference, batch and matching checks."""

import json
import os
from pathlib import Path

from experiments.p23_plan import freeze, sha

ROOT = Path("results/p25")
OUT = ROOT / "report"
LOG = Path("long/p25")


def load(name):
    return json.loads(name.read_text())


def check_codes(d):
    for name, digest in d.items():
        assert sha(Path("experiments") / name) == digest, name


def main():
    ref = Path("results/p24/report")
    cfg = load(ref / "protocol.json")
    cfg["scripts"].update(load(ref / "selection.json")["code"])
    check_codes(cfg["scripts"])
    assert cfg["gpus"] == os.environ["CUDA_VISIBLE_DEVICES"] == "0,1,3,4,5,7"
    assert cfg["order"] == load(Path("long/r2/24-271000.order"))
    assert sha(Path("results/long/rows.json")) == cfg["inputs"]
    assert sha(Path("long/adapter/adapter_model.safetensors")) == cfg["adapter"]
    cfg["scripts"]["p25_job.sh"] = sha(Path("experiments/p25_job.sh"))
    cfg.update(
        control="Fresh P2-4 wide_3, 39 cached projections, full frozen-weight sharing",
        target="higher end-to-end answer token/s and lower nearest-rank P95, with identical trajectories",
        measurements="Fresh online control, small-batch projection microbenchmarks, scheduler-only and GEMM-only isolation, combined and reverse-order confirmation. Report any divergence separately.",
        schedule="No lookahead to response lengths, rewards or future steps. Use the same cancellation gates, optimizer and seed schedule.",
    )
    OUT.mkdir(parents=True, exist_ok=True)
    freeze(OUT / "protocol.json", cfg)


if __name__ == "__main__":
    main()
