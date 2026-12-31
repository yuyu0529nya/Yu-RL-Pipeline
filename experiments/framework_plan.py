"""Freeze only prompt order. No old rewards or completions enter the jobs."""

import hashlib
import json
from pathlib import Path

from tau2_rl_pipeline.online_plan import choose, observe


def create():
    root = Path("results/framework24")
    root.mkdir(exist_ok=True)
    source = Path("results/dispatch/pool")
    cfg = json.loads((source / "config.json").read_text())
    bank = Path("results/long/rows.json")
    assert hashlib.sha256(bank.read_bytes()).hexdigest() == cfg["inputs"]
    rows = json.loads(bank.read_text())["train"]
    history, order = {}, []
    for step, line in enumerate((source / "steps.jsonl").read_text().splitlines()):
        rec = json.loads(line)
        planned = choose(step, cfg["seed"], history, True)
        assert planned == [r[0] for r in rec["samples"]]
        observe(history, [(r[0], r[1]) for r in rec["samples"]])
        order.extend(planned)
    assert len(order) == 576 and len(set(order)) == 192
    for name, data in [
        ("order.json", order),
        ("rows.json", {"train": [rows[i] for i in order]}),
    ]:
        payload = json.dumps(data, separators=(",", ":")).encode()
        file = root / name
        if file.exists():
            assert file.read_bytes() == payload
        else:
            file.write_bytes(payload)
        print(hashlib.sha256(payload).hexdigest(), file)


if __name__ == "__main__":
    create()
