"""13 uniform passes with independently shuffled prompt order after pass one."""

import json
from pathlib import Path

from tau2_rl_pipeline.online_plan import choose, observe

ROOT = Path("results/p0")
STEPS = 104
SEED = 271000
EVAL = [0, 8, 24, 48, 72, 96, 104]


def plan():
    history = {}
    order = []
    for k in range(STEPS):
        ids = choose(k, SEED, history, False)
        observe(history, [(i, [0] * 4) for i in ids])
        order += ids
    assert all(
        sorted(order[i : i + 192]) == list(range(192))
        for i in range(0, len(order), 192)
    )
    return order


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    rows = json.loads(Path("results/long/rows.json").read_text())["train"]
    for name, data in [
        ("order", plan()),
        ("rows", {"train": [rows[i] for i in plan()]}),
    ]:
        f = ROOT / (name + ".json")
        raw = json.dumps(data, separators=(",", ":"))
        if f.exists():
            assert f.read_text() == raw
        else:
            f.write_text(raw)
