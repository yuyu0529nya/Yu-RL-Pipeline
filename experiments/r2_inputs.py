"""Immutable episode orders and optional tool-call generation boundary."""

import json
import os
import sys
from pathlib import Path

from tau2_rl_pipeline.online_plan import choose, observe


def make(n, seed):
    order = []
    hist = {}
    for k in range(n):
        picks = choose(k, seed, hist, False)
        observe(hist, [(i, [0] * 4) for i in picks])
        order.extend(picks)
    return order


def write(path, obj):
    raw = json.dumps(obj, separators=(",", ":"))
    if path.exists():
        assert path.read_text() == raw
    else:
        path.write_text(raw)


if __name__ == "__main__":
    n, seed, close = map(int, sys.argv[1:])
    root = Path("long/r2")
    root.mkdir(exist_ok=True, parents=True)
    name = f"{n}-{seed}"
    rows = json.loads(Path("results/long/rows.json").read_text())["train"]
    order = make(n, seed)
    write(root / f"{name}.order", order)
    write(root / f"{name}.json", {"train": [rows[i] for i in order]})
    if close:
        source = Path(os.environ["MODEL"])
        target = root / "tool_stop"
        target.mkdir(exist_ok=True)
        for f in source.iterdir():
            if f.name == "generation_config.json":
                cfg = json.loads(f.read_text())
                assert cfg["eos_token_id"] == [151645, 151643]
                cfg["eos_token_id"].append(151658)
                write(target / f.name, cfg)
            elif not (target / f.name).exists():
                (target / f.name).symlink_to(f.resolve())
            else:
                assert (target / f.name).resolve() == f.resolve()
