"""Classify CUDA kernel time inside learner NVTX ranges. Never ship raw traces."""

import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

from experiments.r2_stats import save


def category(name):
    if name.startswith("nccl"):
        if "AllReduce" in name:
            return "nccl_reduce"
        if "AllGather" in name:
            return "nccl_gather"
        return "nccl_other"
    if name.startswith("fmha_cutlassB"):
        return "attention_backward"
    if name.startswith("fmha_cutlassF"):
        return "attention_forward"
    if name == "Kernel2" or "gemm" in name:
        return "gemm"
    if "elementwise" in name:
        return "elementwise"
    return "other"


def summarize(folder):
    conn = sqlite3.connect(f"file:{folder}/session.sqlite?mode=ro", uri=True)
    intervals = defaultdict(list)
    for pid, start, end, name in conn.execute(
        "SELECT globalTid>>24,start,end,text FROM NVTX_EVENTS WHERE text IS NOT NULL ORDER BY start"
    ):
        kind = name.split("/")[0]
        if kind == "exchange":
            kind = name.split("/")[1]
        if (
            kind in {"backward", "gather", "dense", "optimizer_and_write", "publish"}
            and end
        ):
            intervals[pid].append((start, end, kind))
    counts = Counter()
    duration = Counter()
    kernels = Counter()
    for pid, items in intervals.items():
        for start, end, kind in items:
            counts[kind] += 1
            duration[kind] += end - start
    assert counts["backward"] > 0 and counts["gather"] == counts["dense"] == 24
    assert counts["optimizer_and_write"] == 6 and counts["publish"] == 6
    for pid, start, end, name in conn.execute(
        "SELECT globalPid>>24,start,end,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id"
    ):
        group = next((tag for a, b, tag in intervals[pid] if a <= start < b), "other")
        key = (group, category(name))
        kernels[key] += 1
        duration[key] += end - start
    assert (
        kernels["dense", "nccl_reduce"] >= 24 and kernels["gather", "nccl_gather"] >= 48
    )
    assert kernels["backward", "attention_backward"] == 28 * counts["backward"]
    rows = [
        {
            "phase": phase,
            "ranges": counts[phase],
            "category": kind,
            "kernels": kernels[phase, kind],
            "sum_ms": duration[phase, kind] / 1e6,
        }
        for phase, kind in sorted(kernels)
    ]
    save(folder.parent / "report" / "nsys.csv", rows)
    print(counts)
    for r in rows:
        if r["phase"] == "backward" or r["category"].startswith("nccl"):
            print(r)


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
