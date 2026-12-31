"""Recover P2-9 group-level predictions from the six primary training runs on CPU.

The portable check compares all reward strings to the earlier step export,
and checks the entire count confusion matrix in every 20-step window.
"""

import os
import sys
from pathlib import Path

from experiments import p29_training
from experiments.p29_plan import MAIN, checkpoint
from experiments.p210_plan import PREV, rows
from experiments.p210_training import ARMS, audit_run, verify_groups
from experiments.r2_stats import save

OUTPUT = Path("results/p29/diagnosis210")


def signals(groups):
    def main_rows(key):
        return [r for r in rows(key, PREV) if r["arm"] in ARMS]

    return verify_groups(
        main_rows("steps"),
        main_rows("train_counts"),
        [int(r["turns"]) for r in rows("mix", PREV)],
        groups,
    )


def recover():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    labels = [int(r["turns"]) for r in rows("mix", PREV)]
    groups = []
    for arm, seed in MAIN:
        run = audit_run(p29_training, arm, seed, checkpoint, labels)
        groups.extend(run["train_groups"])
        print(arm, seed, len(groups), flush=True)
    summary = signals(groups)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    save(OUTPUT / "train_groups.csv", groups)
    save(OUTPUT / "train_signal.csv", summary)


def verify():
    groups = rows("train_groups", OUTPUT)
    assert [{k: str(v) for k, v in r.items()} for r in signals(groups)] == rows(
        "train_signal", OUTPUT
    )
    print("P2-9 paired groups verified", len(groups))


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] in ([], ["recover"])
    if sys.argv[1:]:
        recover()
    verify()
