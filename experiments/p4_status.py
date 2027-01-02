"""Print progress without invoking CUDA, deserializing prompts, or acquiring a GPU lock."""

import json
import os
import re
from pathlib import Path

STAGES = [
    ("P4-2.1", "post2", "p421", "complete.json"),
    ("P4-2.2 train", "slime_next2", "p422", "trained.json"),
    ("P4-2.2 eval", "slime_check2", "p422", "complete.json"),
    ("P4-2.3", "areal_next3", "p423", "complete.json"),
    ("P4-3", "long_next3", "p43", "complete.json"),
    ("P4-4", "math_next3", "p44", "complete.json"),
]


def state(path):
    if path.is_file() and path.stat().st_size:
        return path.read_text().strip()
    return ""


def query():
    gate = True
    for label, name, folder, finish in STAGES:
        driver = Path("long/p421") / name
        root = Path("results") / folder
        logs = Path("long") / folder
        pid = state(driver.with_suffix(".pid"))
        code = state(driver.with_suffix(".rc"))
        alive = False
        if pid.isdecimal():
            try:
                os.kill(int(pid), 0)
                alive = True
            except ProcessLookupError:
                pass
        ok = code == "0" and (root / "report" / finish).is_file()
        if ok:
            mode = "verified"
        elif code or not alive:
            mode = "check logs"
        else:
            mode = "running" if gate else "waiting"
        info = dict(stage=label, driver=name, state=mode, pid=pid, rc=code)
        if gate and not ok:
            for item in logs.glob("*.start"):
                if state(item.with_suffix(".exit")):
                    continue
                d = root / item.stem
                info["job"] = item.stem
                if (d / "publish.jsonl").exists():
                    rows = (d / "publish.jsonl").read_text().splitlines()
                    if rows and rows[-1].endswith("]"):
                        info["exported_step"] = json.loads(rows[-1])[0]
                elif (d / "steps.jsonl").exists():
                    with (d / "steps.jsonl").open() as f:
                        info["steps"] = sum(1 for _ in f)
                elif (d / "console.log").exists():
                    stream = (d / "console.log").read_text(errors="replace")
                    info["steps"] = len(re.findall("training/global_step:", stream))
                else:
                    info["eval_shards"] = sum(
                        p.read_bytes().count(b"\n") for p in d.glob("[0-5].jsonl")
                    )
        gate = gate and ok
        print(json.dumps(info))


if __name__ == "__main__":
    query()
