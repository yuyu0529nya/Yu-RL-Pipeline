"""Serialize jobs on one host. Keep complete evidence; fail closed on occupied GPUs."""

import fcntl
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

LOG = Path("long/r2")
ROOT = Path("results/r2")


def wait_for_gpus():
    from experiments.guard import free

    assert len(set(os.environ["CUDA_VISIBLE_DEVICES"].split(","))) == 6
    for _ in range(60):
        if free() >= 44000:
            return
        time.sleep(3)
    raise RuntimeError("reserved devices not free, stopping queue")


def run(name, *args):
    cmd = list(map(str, args))
    status = LOG / (name + ".exit")
    meta = LOG / (name + ".json")
    log = LOG / (name + ".log")
    if status.exists():
        assert (
            status.read_text().strip() == "0"
            and json.loads(meta.read_text())["command"] == cmd
        ), name
        return
    wait_for_gpus()
    assert not log.exists(), name
    print("START", name, datetime.now().isoformat(), flush=True)
    before = time.time()
    with log.open("x") as stream:
        print(shlex.join(cmd), file=stream, flush=True)
        result = subprocess.run(
            cmd, check=False, stdout=stream, stderr=subprocess.STDOUT
        )
    meta.write_text(
        json.dumps(
            {
                "command": cmd,
                "started": before,
                "ended": time.time(),
                "returncode": result.returncode,
            },
            indent=2,
        )
    )
    status.write_text(str(result.returncode))
    print("DONE", name, result.returncode, datetime.now().isoformat(), flush=True)
    result.check_returncode()


def native(name, n, seed, close, probe=0, save=-1, extra=()):
    run(
        name,
        "bash",
        "experiments/r2_native.sh",
        name,
        n,
        seed,
        int(close),
        probe,
        save,
        *extra,
    )


def yu(name, n, seed, close, mode, *extra):
    run(name, "bash", "experiments/r2_yu.sh", name, n, seed, int(close), mode, *extra)


def grad(name, arms):
    run(
        name,
        "env",
        "R2_GRAD=" + arms,
        "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        "python3",
        "experiments/guard.py",
        "python3",
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node",
        "6",
        "--module",
        "experiments.r2_grad",
    )


def p1():
    if (LOG / "A.log").exists():
        while not (LOG / "A.exit").exists():
            time.sleep(5)
        assert (LOG / "A.exit").read_text().strip() == "0"
        if not (LOG / "A.json").exists():
            lines = (LOG / "A.log").read_text().splitlines()
            start, end = [
                datetime.fromisoformat(v).timestamp() for v in (lines[0], lines[-1])
            ]
            (LOG / "A.json").write_text(
                json.dumps(
                    {
                        "command": [
                            "bash",
                            "experiments/r2_native.sh",
                            "A",
                            "24",
                            "271000",
                            "0",
                            "1",
                            "24",
                        ],
                        "started": start,
                        "ended": end,
                        "returncode": 0,
                    }
                )
            )
    else:
        native("A", 24, 271000, 0, 1, 24)
    native("B", 24, 271000, 1, 1, 24)
    yu("C", 24, 271000, 0, "pool")
    yu("D", 24, 271000, 1, "pool")
    grad("gAB", "A B")


def p2():
    close = json.loads((ROOT / "p1/decision.json").read_text())["close"]
    yu("sched", 24, 271000, close, "pool", "--schedules")


def p3():
    close = json.loads((ROOT / "p1/decision.json").read_text())["close"]
    mode = json.loads((ROOT / "p2/decision.json").read_text())["mode"]
    yu("uniform", 104, 271000, close, mode, "--audit-grad")
    yu("weighted", 104, 271000, close, mode, "--audit-grad", "--corrected")
    yu(
        "replay",
        104,
        271000,
        close,
        mode,
        "--audit-grad",
        "--replay",
        "results/r2/weighted/steps.jsonl",
    )
    grad("gW", "weighted replay uniform")


if __name__ == "__main__":
    LOG.mkdir(exist_ok=True, parents=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    with (LOG / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for stage in sys.argv[1:]:
            if stage in ("p1", "p2", "p3"):
                {"p1": p1, "p2": p2, "p3": p3}[stage]()
                subprocess.run(
                    [sys.executable, "-m", "experiments.r2_stats", stage], check=True
                )
            else:
                subprocess.run(
                    [sys.executable, "-u", "-m", "experiments.r2_long", stage],
                    check=True,
                )
