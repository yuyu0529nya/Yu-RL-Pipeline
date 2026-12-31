"""Serial 6x200 online jobs. Fail closed on partial output and warm-start attempts."""

import fcntl
import json
import os
import subprocess
import sys
import time

from experiments.p23_plan import freeze
from experiments.p26_eval import checkpoint, policies
from experiments.p26_plan import JOBS, protocol
from experiments.p26_task import CHECKS, GPUS, LOG, OUT, ROOT, read
from experiments.r2_jobs import wait_for_gpus


def lines(path):
    with path.open() as f:
        return sum(1 for _ in f)


def run(name, cmd):
    marker = LOG / f"{name}.exit"
    if marker.exists():
        assert marker.read_text().strip() == "0", name
        return
    wait_for_gpus()
    assert not (ROOT / name).exists()
    print("START", name, time.ctime(), flush=True)
    with (LOG / f"{name}.log").open("x") as f:
        rc = subprocess.run(
            cmd, stdout=f, stderr=subprocess.STDOUT, check=False
        ).returncode
    marker.write_text(str(rc) + "\n")
    assert rc == 0, (name, rc)
    print("EXIT", name, time.ctime(), flush=True)


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == GPUS
    freeze(OUT / "protocol.json", protocol())
    for arm, seed in JOBS:
        name = f"{arm}_{seed}"
        path = ROOT / name
        run(name, ["bash", "experiments/p26_job.sh", arm, str(seed), "200", name])
        if arm == "yu":
            assert lines(path / "steps.jsonl") == 200
            assert len(read(path / "shared_end.json")) == 6
            with (path / "steps.jsonl").open() as f:
                for i, line in enumerate(f, 1):
                    t = json.loads(line)
                    assert (
                        i == t["step"] and len(t["samples"]) == 24 and not t["canceled"]
                    )
        else:
            assert (
                lines(path / "steps.txt") == 200
                and lines(path / "scores.jsonl") == 19200
            )
        for k in CHECKS:
            assert (
                checkpoint(name, k) / "adapter_model.safetensors"
            ).stat().st_size > 4000000
        print("PASS", name, time.ctime(), flush=True)
    run(
        "heldout",
        [
            sys.executable,
            "experiments/guard.py",
            sys.executable,
            "-um",
            "experiments.p26_eval",
            "heldout",
            str(len(list(policies()))),
        ],
    )
    for r in range(6):
        assert lines(ROOT / f"heldout/{r}.jsonl") == 25
    print("COMPLETE", time.ctime(), flush=True)


if __name__ == "__main__":
    with (LOG / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
