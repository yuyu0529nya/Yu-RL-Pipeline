"""Snapshot the queue without taking the training lock or reading any answers into the report."""

import re
import time

from experiments.p421_plan import FORMAL, LOG, OUT, REPORT, read
from experiments.p421_stats import save, screen


def status():
    now = time.time()
    rows = []
    for start in sorted(LOG.glob("*.start"), key=lambda p: p.stat().st_mtime):
        key = start.stem
        code = start.with_suffix(".exit")
        if not code.exists() or not code.read_text().strip():
            log = start.with_suffix(".log")
            data = log.read_text(errors="replace") if log.exists() else ""
            if key.startswith("fast_"):
                n = len(re.findall("P32_STEP ", data))
            elif key.startswith(("quality", "reverse")):
                n = sum(
                    f.read_text(errors="replace").count("EVAL ")
                    for f in (OUT / key).glob("*.log")
                )
            else:
                n = len(re.findall(r"step:[0-9]+ - .*training/global_step:", data))
            print(
                "RUNNING",
                key,
                "progress",
                n,
                "wall_s",
                int(now - float(start.read_text())),
            )
        elif int(code.read_text()):
            print("REJECT", key, "rc", code.read_text().strip())
        elif key in FORMAL or key in ("quality", "reverse"):
            print("DONE", key)
        else:
            rows.append(screen(key))
    if rows:
        save("progress", rows)
        for r in rows:
            print(
                r["job"],
                *[
                    round(r[k], 2)
                    for k in (
                        "loop_tps",
                        "step_s",
                        "peak_gib",
                        "gen_s",
                        "old_s",
                        "update_s",
                    )
                ],
            )
    for stamp in ["winner", "complete"]:
        if (REPORT / (stamp + ".json")).exists():
            d = read(REPORT / (stamp + ".json"))
            print(stamp, d.get("winner", d))


if __name__ == "__main__":
    status()
