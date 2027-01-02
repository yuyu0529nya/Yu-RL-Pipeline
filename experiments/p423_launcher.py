"""Validate AReaL 0.5.1 local trainer completion against torchrun's own status."""

import json
import os
from pathlib import Path


def check_exit(root, steps):
    if (root / "torchrun.rc").read_text().strip() != "0":
        raise RuntimeError("AReaL torchrun failed")
    for rank in range(3):
        status = json.loads((root / f"rank{rank}.done").read_text())
        if status != dict(rank=rank, version=steps, updates=steps):
            raise RuntimeError(f"Incomplete AReaL rank {rank}")
    if not (root / f"v{steps}/adapter_model.safetensors").stat().st_size:
        raise RuntimeError("Empty final adapter")


def run(launcher, root, steps):
    try:
        launcher.main()
    except launcher.JobException as e:
        # LocalLauncher.wait reports both failures and normal exits as events.
        # The subprocess pipeline ends in tee, so COMPLETED alone is insufficient.
        if not (
            e.reason == launcher.JobState.COMPLETED
            and e.run_name == "yu-airline_" + root.name
            and e.worker_type == "trainer"
            and e.host == "local"
        ):
            raise
    check_exit(root, steps)
    print("P423_TRAINER_EXIT_VERIFIED", root.name, steps, flush=True)


if __name__ == "__main__":
    from areal.launcher import local

    run(local, Path(os.environ["P423_RUN"]), int(os.environ["P423_STEPS"]))
