"""Launch only new jobs and never resume an interrupted job into the same directory."""

import fcntl
import json
import os
import sys
from pathlib import Path

from experiments.p23_plan import freeze, sha
from experiments.p32_plan import GPUS, LOG, OUT, ROOT, STEPS, protocol
from experiments.p211_queue import lock_impl, run


def verify(name, spec):
    path = ROOT / name
    cfg = json.loads((path / "config.json").read_text())
    assert cfg["world"] == 6 and cfg["steps"] == STEPS and cfg["seed"] == spec["seed"]
    assert cfg["single_split"] == (spec["projection"] == "stable")
    assert (
        cfg.get("scheduler", "legacy") == spec["scheduler"]
        and cfg.get("kernel", "dense") == spec["kernel"]
    )
    with (path / "steps.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    assert len(rows) == STEPS
    for j, r in enumerate(rows, 1):
        assert r["step"] == j and not r["canceled"] and len(r["samples"]) == 24
        assert (path / f"v{j}/adapter_model.safetensors").stat().st_size > 4_000_000
    print(
        "VALID",
        name,
        round(sum(r["seconds"] for r in rows), 3),
        round(sum(r["tail"] for r in rows) / STEPS, 4),
        sum(len(r["routes"]) for r in rows),
        rows[-1]["weights"][:14],
        flush=True,
    )


def main(kernel, selection):
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == GPUS
    lock_impl()
    p = protocol(kernel)
    OUT.mkdir(exist_ok=True, parents=True)
    freeze(OUT / "protocol.json", p)
    print("P32 LOCKED", sha(OUT / "protocol.json"), flush=True)
    jobs = p["jobs"]
    if selection:
        assert set(selection) <= set(jobs)
    for name, spec in jobs.items():
        if selection and name not in selection:
            continue
        assert protocol(kernel) == p
        run(
            LOG,
            name,
            [
                "bash",
                "experiments/p32_job.sh",
                str(ROOT / name),
                str(spec["seed"]),
                str(STEPS),
                spec["projection"],
                spec["scheduler"],
                spec["kernel"],
            ],
            GPUS,
        )
        verify(name, spec)
    print("P32 COMPLETE", selection or "all", flush=True)


if __name__ == "__main__":
    LOG.mkdir(exist_ok=True, parents=True)
    with Path("long/p211/queue.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(sys.argv[1], sys.argv[2:])
