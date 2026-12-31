"""Keep P2-3 fixed as the reference implementation for the dense decoder."""

import json
import os
from pathlib import Path

from experiments.p23_plan import freeze, sha

ROOT = Path("results/p24")
OUT = ROOT / "report"

if __name__ == "__main__":
    previous = json.loads(Path("results/p23/report/protocol.json").read_text())
    assert os.environ["CUDA_VISIBLE_DEVICES"] == previous["gpus"]
    assert previous["inputs"] == sha(Path("results/long/rows.json"))
    assert previous["adapter"] == sha(Path("long/adapter/adapter_model.safetensors"))
    assert previous["order"] == json.loads(Path("long/r2/24-271000.order").read_text())
    for k, v in previous["scripts"].items():
        assert sha(Path("experiments") / k) == v
    for k in [
        "p23_main.py",
        "p23_ops.py",
        "p23_dispatch.sh",
        "p23_expand.py",
        "p24_job.sh",
    ]:
        previous["scripts"][k] = sha(Path("experiments") / k)
    del previous["goal_s"], previous["stretch"]
    previous.update(
        control="base = fresh P2-3 fast",
        measurements="BF16, unchanged token budget. Full online 24-step training, generation wall time, end-to-end throughput, P95, and trace parity. Report drift separately from exact results. Reverse order for confirmation.",
        target="improve throughput and reduce generation time vs matched control",
    )
    OUT.mkdir(parents=True, exist_ok=True)
    freeze(OUT / "protocol.json", previous)
