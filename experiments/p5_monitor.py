"""Read P5 progress without Ray, model access or a CUDA context."""

import argparse
import csv
import json
import math
import time
from pathlib import Path

from experiments.p5_checkpoint import read, require


def devices(source):
    """Keep counters per physical GPU. A live writer may have one unfinished row."""
    counters = {}
    with source.open() as f:
        for line in f:
            if not line.endswith("\n"):
                break
            _, gpu, busy, used, _ = next(csv.reader([line], skipinitialspace=True))
            busy, used = int(busy), int(used)
            require(0 <= busy <= 100 and used >= 0, "invalid nvidia-smi sample")
            row = counters.setdefault(gpu, {"samples": 0, "busy_sum": 0, "peak_mib": 0})
            row["samples"] += 1
            row["busy_sum"] += busy
            row["peak_mib"] = max(used, row["peak_mib"])
    return counters


def summarize(records):
    if not records:
        return {}
    seconds = math.fsum(r["seconds"] for r in records)
    tokens = sum(sum(a[2] for a in r["answers"]) for r in records)
    effective = sum(r["effective"] for r in records)
    times = sorted(r["seconds"] for r in records)
    return {
        "steps": len(records),
        "answers": sum(len(r["answers"]) for r in records),
        "tokens": tokens,
        "seconds": seconds,
        "tok_s": tokens / seconds,
        "p95_s": times[math.ceil(len(times) * 0.95) - 1],
        "effective_s": effective / seconds,
        "gen_mean_s": math.fsum(r["gen"] for r in records) / len(records),
        "tail_mean_s": math.fsum(r["tail"] for r in records) / len(records),
    }


def status(root, stale_after, now=None):
    # A commit may become visible before its progress event is written.
    cfg = read(root / "config.json")
    current = root / "status.json"
    event = (
        read(current)
        if current.exists()
        else {"event": "initializing", "attempt": 0, "time": root.stat().st_mtime}
    )
    history = sorted(root.glob("step-*"))
    records = []
    for i, path in enumerate(history, 1):
        row = read(path / "record.json")
        require(
            path.name == f"step-{i:06d}"
            and row["step"] == i
            and (path / "manifest.json").is_file(),
            "invalid committed history",
        )
        records.append(row)
    age = max(0, (time.time() if now is None else now) - event["time"])
    return {
        "event": event["event"],
        "attempt": event["attempt"],
        "committed": len(records),
        "target": cfg["steps"],
        "age_s": round(age, 2),
        "stale": age > stale_after
        and event["event"] not in ("complete", "interrupted"),
        "pending": len(list(root.glob(".pending-*"))),
        **summarize(records),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="single run directory with config.json")
    parser.add_argument(
        "--gpu", type=Path, help="optional nvidia-smi CSV for this attempt"
    )
    parser.add_argument("--stale-after", type=float, default=300, metavar="SECONDS")
    args = parser.parse_args()
    report = status(args.root, args.stale_after)
    if args.gpu:
        report["gpus"] = {
            gpu: {
                "busy_pct": x["busy_sum"] / x["samples"],
                "peak_mib": x["peak_mib"],
                "samples": x["samples"],
            }
            for gpu, x in devices(args.gpu).items()
        }
    print(json.dumps(report, indent=2, allow_nan=False))
    if report["stale"] or report["event"] == "interrupted":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
