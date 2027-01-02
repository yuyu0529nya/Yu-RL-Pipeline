"""Resume successful arms, preserve failed directories and never stop unrelated jobs."""

import fcntl
import os
import signal
import time
from contextlib import contextmanager
from pathlib import Path

from experiments.p211_queue import run
from experiments.p421_plan import DEVICES, FIRST, LOG, REPORT, command, protocol, seal


@contextmanager
def exclusive():
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == DEVICES
    with Path("long/p211/queue.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def clean_failed_workers(name):
    """Only orphaned workers carrying this failed job's exact output path."""
    marker = b"LONG_SCORES=" + os.fsencode(
        (REPORT.parent / name / "scores.jsonl").resolve()
    )

    def owned(p):
        try:
            return (
                p.joinpath("comm").read_text().strip().startswith("ray::WorkerDict")
                and p.joinpath("stat").read_text().split(") ")[1].split()[1] == "1"
                and marker in p.joinpath("environ").read_bytes().split(b"\0")
            )
        except OSError:
            return False

    for sig, delay in [(signal.SIGTERM, 12), (signal.SIGKILL, 3)]:
        targets = [p for p in Path("/proc").glob("[0-9]*") if owned(p)]
        if not targets:
            return
        for p in targets:
            if owned(p):
                try:
                    os.kill(int(p.name), sig)
                except ProcessLookupError:
                    continue
        time.sleep(delay)


def job(name, config, seed, steps, optional=False):
    assert name.isidentifier()
    argv = command(name, config, seed, steps)
    seal(
        REPORT / f"{name}.json",
        dict(
            name=name,
            config=config.record() if config else None,
            seed=seed,
            steps=steps,
            argv=argv,
        ),
    )
    rc = LOG / f"{name}.exit"
    prev = os.environ["PYTHONPATH"]
    if config and config.packed:
        assert (LOG / "fa/flash_attn/__init__.py").is_file()
        os.environ["PYTHONPATH"] = (
            str((LOG / "fa").resolve()) + ":" + os.environ["PYTHONPATH"]
        )
    try:
        run(LOG, name, argv, DEVICES)
    except AssertionError:
        if not (optional and rc.exists() and rc.read_text().strip() != "0"):
            raise
        print("REJECT", name, "see log", flush=True)
        clean_failed_workers(name)
        return False
    finally:
        os.environ["PYTHONPATH"] = prev
    return True


def first():
    with exclusive():
        protocol()
        for name, cfg in FIRST.items():
            job(name, cfg, 173, 3, optional=name != "s00")


if __name__ == "__main__":
    first()
