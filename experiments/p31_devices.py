"""Paired fallback for a shared host. Keep the frozen trainer and first four GPUs.

Only use after the normal queue has stopped. If a non-contiguous set of six
cards is required, lock its physical IDs before launching either framework.
"""

import fcntl
import os
import sys
from pathlib import Path

from experiments.guard import free
from experiments.p23_plan import freeze, sha
from experiments.p27_task import read
from experiments.p211_queue import LOG, SCALE, SCALING, SLOG, lock_impl, train

PROTOCOL = SCALE / "report/protocol.json"
PLACEMENT = SCALE / "report/placement.json"


def mapping(w, placement=PLACEMENT):
    fallback = read(placement) if placement.exists() else {}
    if fallback:
        assert fallback["protocol"] == sha(placement.with_name("protocol.json"))
        assert fallback["script"] == sha(Path(__file__))
    ids = tuple(fallback.get("devices", {}).get(str(w), range(w)))
    assert (
        ids == tuple(sorted(set(ids))) and len(ids) == w and set(ids) <= set(range(8))
    )
    return ids


def resume(ids, include_eight=False):
    assert len(ids) == 6 and ids[:4] == [0, 1, 2, 3] and ids == sorted(set(ids))
    assert set(ids) <= set(range(8))
    lock_impl()
    for arm, w in SCALING:
        if w < 6:
            assert (SLOG / f"{arm}_{w}.exit").read_text().strip() == "0"
    if not PLACEMENT.exists():
        assert all(not (SLOG / f"{a}_6.start").exists() for a in ["verl", "yu"])
    freeze(
        PLACEMENT,
        {
            "protocol": sha(PROTOCOL),
            "script": sha(Path(__file__)),
            "reason": "Other tenants on physical devices. Match device IDs within each pair. All other settings unchanged.",
            "devices": {"6": ids},
        },
    )
    for a, w in SCALING:
        if w < 6 or (w == 8 and not include_eight):
            continue
        device_list = ",".join(map(str, mapping(w)))
        name = f"{a}_{w}"
        if not (SLOG / f"{name}.exit").exists():
            os.environ["CUDA_VISIBLE_DEVICES"] = device_list
            if free() < 44000:
                print("WAITING FOR FREE DEVICES", name, device_list, flush=True)
                return
        train(SLOG, SCALE, name, a, 271000, 24, device_list)
    print("P31 COMPLETE" if include_eight else "P31 THROUGH SIX COMPLETE", flush=True)


if __name__ == "__main__":
    assert (
        __debug__ and len(sys.argv) >= 2 and sys.argv[2:] in ([], ["--include-eight"])
    )
    with (LOG / "queue.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        resume(list(map(int, sys.argv[1].split(","))), bool(sys.argv[2:]))
