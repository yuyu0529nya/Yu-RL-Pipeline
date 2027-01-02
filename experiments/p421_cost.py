"""Tuning and re-evaluation resources. Never fold them into formal speedups."""

import csv
import re

from experiments.p421_plan import FORMAL, LOG, OUT, REPORT, read, sha
from experiments.p421_stats import save, screen


def classify(text):
    for pattern, label in [
        ("free VRAM below 5500 MiB", "VRAM guard"),
        ("Expects sharded strategy", "incompatible NO_SHARD"),
        (
            "FSDP expects uniform original parameter dtype",
            "FSDP2 mixed parameter dtype",
        ),
        ("needs idle L40S", "GPUs already occupied"),
        ("OutOfMemoryError|CUDA out of memory", "OOM"),
        ("ModuleNotFoundError", "missing module"),
        ("flash_attn.*not installed", "missing FlashAttention"),
        ("NCCL.*timed out", "collective timeout"),
    ]:
        if re.search(pattern, text):
            return label
    return "inspect log"


def budget():
    rows = []
    for exit_path in sorted(LOG.glob("*.exit"), key=lambda p: p.stat().st_mtime_ns):
        key = exit_path.stem
        rc = exit_path.read_text().strip()
        if not rc:
            continue
        phase = (
            "formal"
            if key in FORMAL
            else "evaluation"
            if key in ("quality", "reverse")
            else "confirm"
            if key.startswith("c_")
            else "tune"
        )
        wall = int(exit_path.with_suffix(".end").read_text()) - int(
            exit_path.with_suffix(".start").read_text()
        )
        logfile = exit_path.with_suffix(".log")
        reason = classify(logfile.read_text(errors="replace")) if int(rc) else ""
        name = OUT / key / "gpu.csv"
        peak = ""
        if name.exists():
            with name.open() as f:
                peak = max((int(r[3]) for r in csv.reader(f) if len(r) == 5), default=0)
        if phase in ("confirm", "tune"):
            args = read(REPORT / f"{key}.json")
            assert args["seed"] == (283 if phase == "confirm" else 173)
            if not int(rc):
                screen(key)
        rows.append(
            dict(
                job=key,
                phase=phase,
                exit=int(rc),
                reason=reason,
                outer_s=wall,
                allocated_gpu_h=wall / 600,
                observed_peak_mib=peak,
                log_sha=sha(logfile),
            )
        )
    save("budget", rows)
    for phase in ("tune", "confirm", "formal", "evaluation"):
        subset = [r for r in rows if r["phase"] == phase]
        if subset:
            print(
                phase,
                len(subset),
                "failures",
                sum(r["exit"] != 0 for r in subset),
                "allocated GPU-h",
                round(sum(r["allocated_gpu_h"] for r in subset), 3),
            )
    return rows


if __name__ == "__main__":
    budget()
