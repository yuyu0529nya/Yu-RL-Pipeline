"""Export timing intervals and request comparisons, without text or token IDs."""

import hashlib
import json

from experiments.p2_report import OUT, ROOT, records, save


def timing(name, rows):
    result = []
    for r in rows:
        for device, (a, b) in enumerate(r["generations"]):
            result.append(
                {
                    "name": name,
                    "step": r["step"],
                    "device": device,
                    "work": "decode",
                    "start": a,
                    "end": b,
                    "same_gpu_s": 0.0,
                }
            )
        for a, b, n, device in r["backwards"]:
            x, y = r["generations"][device]
            assert n == 1 and 0 <= a <= b <= r["seconds"]
            common = max(0.0, min(b, y) - max(a, x))
            result.append(
                {
                    "name": name,
                    "step": r["step"],
                    "device": device,
                    "work": "backward",
                    "start": a,
                    "end": b,
                    "same_gpu_s": common,
                }
            )
    return result


def sequence_hash(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def first_difference(a, b):
    """1-based token offset, including an unexpected end. Zero denotes equality."""
    if a == b:
        return 0
    return next(
        (i for i, (x, y) in enumerate(zip(a, b), 1) if x != y), min(len(a), len(b)) + 1
    )


def compare(ref, name, a, b):
    result = []
    for x, y in zip(a, b, strict=True):
        assert x["step"] == y["step"]
        for j, (c, d) in enumerate(zip(x["samples"], y["samples"], strict=True)):
            assert c[0] == d[0]
            active = 0 < sum(c[1]) < 4
            for k, (u, v) in enumerate(zip(c[2], d[2], strict=True)):
                stop = k in y.get("canceled", {}).get(str(j), [])
                expected = u[: len(v)] if stop else u
                result.append(
                    {
                        "reference": ref,
                        "candidate": name,
                        "step": x["step"],
                        "slot": j,
                        "prompt": c[0],
                        "branch": k,
                        "before_hit": c[1][k],
                        "after_hit": d[1][k],
                        "before_len": len(u),
                        "after_len": len(v),
                        "before_active": int(active),
                        "after_active": int(0 < sum(d[1]) < 4),
                        "canceled": int(stop),
                        "first_diff": first_difference(expected, v),
                        "ref_sha": sequence_hash(expected),
                        "trial_sha": sequence_hash(v),
                    }
                )
    return result


def diagnostics(name, rows, intervals):
    # Card seconds here are elapsed host-time intervals. They can overlap
    # across devices and must not be added to wall-clock step seconds.
    work = [r for r in intervals if r["work"] == "backward"]
    useful = sum(
        sum(map(len, ids))
        for step in rows
        for _, hits, ids, _ in step["samples"]
        if 0 < sum(hits) < 4
    )
    seconds = sum(step["seconds"] for step in rows)
    return {
        "name": name,
        "useful_tokens": useful,
        "useful_tokens_s": useful / seconds,
        "backwards": len(work),
        "overlapped_backwards": sum(r["same_gpu_s"] > 0 for r in work),
        "same_gpu_s": sum(r["same_gpu_s"] for r in work),
        "mean_backward_s": (
            sum(r["end"] - r["start"] for r in work) / len(work) if work else 0.0
        ),
    }


def main():
    import csv

    with (OUT / "sched_training.csv").open() as f:
        names = [r["name"] for r in csv.DictReader(f)]
    data = {n: records(ROOT / n / "steps.jsonl") for n in names}
    intervals = {n: timing(n, data[n]) for n in names}
    save(OUT / "timeline.csv", [r for n in names for r in intervals[n]])
    save(
        OUT / "diagnostics.csv", [diagnostics(n, data[n], intervals[n]) for n in names]
    )
    with (OUT / "sched_pairs.csv").open() as f:
        pairs = [(r["reference"], r["candidate"]) for r in csv.DictReader(f)]
    audit = []
    for ref, n in pairs:
        audit.extend(compare(ref, n, data[ref], data[n]))
    save(OUT / "answers.csv", audit)
    # Weight file digests cover the saved adapters, not Adam moments.
    save(
        OUT / "endpoints.csv",
        [
            {
                "name": n,
                "step": r["step"],
                "weights": r["weights"],
                "adapter": hashlib.sha256(
                    (
                        ROOT / n / f"v{r['step']}" / "adapter_model.safetensors"
                    ).read_bytes()
                ).hexdigest(),
            }
            for n in names
            for r in data[n]
        ],
    )


if __name__ == "__main__":
    main()
