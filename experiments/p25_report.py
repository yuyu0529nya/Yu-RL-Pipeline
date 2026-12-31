"""Rescore six matched jobs and export per-stage timings and group placement."""

import csv
import os
import statistics as st
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from experiments.p23_report import compare, summarize_job
from experiments.p25_plan import LOG, OUT, ROOT, check_codes, load
from experiments.p25_route import targets
from experiments.r2_stats import save


def metadata(name, variant, gpus):
    path = ROOT / name
    assert load(path / "operators.json").get("p25", "base") == variant
    assert "# cuda blocks: 3705," in (path / "console.log").read_text()
    for bound in ("start", "end"):
        data = load(path / f"shared_{bound}.json")
        assert len(data) == 6 and all(
            r["extra_views"] == 114 and r["extra_bytes"] == 3824156672 for r in data
        )
    rows = []
    for gpu in gpus.split(","):
        status = load(path / f"worker_{gpu}.json")
        cache = load(path / f"dense_{gpu}.json")
        tile = path / f"tile_{gpu}.json"
        assert tile.exists() == (variant in ("tile", "both"))
        t = load(tile) if tile.exists() else {}
        assert (
            cache["variant"] == "wide_3"
            and cache["layers"] == 39
            and cache["bytes"] == 6721634304
        )
        assert status["gpu"] == cache["gpu"] == gpu
        rows.append(
            {
                "name": name,
                **status,
                "variant": variant,
                "cache_bytes": cache["bytes"],
                "captures": ",".join(
                    f"{m}x{n}"
                    for m, n in sorted(
                        t.get("captures", {}).items(), key=lambda p: int(p[0])
                    )
                ),
                "tile_layers": t.get("layers", 0),
                "tile_bytes": t.get("bytes", 0),
            }
        )
    return rows


def annotate(path, data, variant):
    job, steps, _, raw = data
    with (path / "gpu.csv").open() as stream:
        lines = [r[0] for r in csv.reader(stream) if len(r) == 5]
    first, last = (
        datetime.strptime(t, "%Y/%m/%d %H:%M:%S.%f") for t in (lines[0], lines[-1])
    )
    job.update(
        variant=variant,
        monitor_first=first.isoformat(),
        monitor_last=last.isoformat(),
        monitor_s=(last - first).total_seconds(),
    )
    job["job_tokens_s"] = job["tokens"] / job["monitor_s"]
    job["gen_tokens_s"] = job["tokens"] / sum(s["gen"] for s in steps)
    job["wait_s"] = st.mean(s["tail"] for s in steps)
    job["splits"] = 0
    rows = []
    for s, record in zip(steps, raw, strict=True):
        splits = record.get("splits", [])
        assert len(splits) <= 1
        jobs = record["backwards"]
        assert sum(j[2] for j in jobs) == s["mixed"]
        assert len(jobs) == s["mixed"] + 3 * len(splits)
        s.update(sharded=len(splits), shard_slot=-1, shard_s=0.0, communication_bytes=0)
        if not splits:
            continue
        assert variant in ("both", "tail")
        ev = splits[0]
        ranks = ev["ranks"]
        slot = ev["slot"]
        assert len(ranks) == 4 and ranks == targets(
            slot // 4, ev["remaining"], ev["busy"], 1, False
        )
        assert [a[0] for a in ev["traces"]] == ranks and [
            a[3] for a in ev["traces"]
        ] == [1, 0, 0, 0]
        assert [slot, ranks[0]] in record["routes"]
        job["splits"] += 1
        for rank, begin, end, owner, traffic in ev["traces"]:
            assert [begin, end, owner, rank] in jobs
            assert record["generations"][rank][1] <= ev["launched"] <= begin < end
            rows.append(
                {
                    "arm": path.name,
                    "step": s["step"],
                    "slot": slot,
                    "rank": rank,
                    "owner": owner,
                    "emitted": record["samples"][slot][3],
                    "drained": record["generations"][rank][1],
                    "launch": ev["launched"],
                    "begin": begin,
                    "end": end,
                    "seconds": end - begin,
                    "busy": ",".join(map(str, ev["busy"])),
                    "remaining": ",".join(map(str, ev["remaining"])),
                }
            )
        s.update(
            shard_slot=slot,
            shard_s=max(a[2] for a in ev["traces"]) - ev["launched"],
            communication_bytes=ev["traces"][0][-1],
        )
    if variant in ("both", "tail"):
        assert job["splits"] > 0
    return rows


def placements(name, data):
    """Full timeline of all effective groups, including non-sharded controls."""
    job, steps, _, raw = data
    rows = []
    for s, record in zip(steps, raw, strict=True):
        work = iter(record["backwards"])
        free = [end for _, end in record["generations"]]
        for slot, owner in record["routes"]:
            n = 4 if slot == s["shard_slot"] else 1
            tasks = [next(work) for _ in range(n)]
            assert tasks[0][3] == owner and [v[2] for v in tasks] == [1] + [0] * (n - 1)
            prompt, _, responses, emitted = record["samples"][slot]
            for start, end, _, rank in tasks:
                assert max(free[rank], emitted) <= start < end <= s["gen"] + s["tail"]
                free[rank] = end
            begin = min(t[0] for t in tasks)
            end = max(t[1] for t in tasks)
            rows.append(
                {
                    "arm": name,
                    "step": s["step"],
                    "slot": slot,
                    "prompt": prompt,
                    "owner": owner,
                    "tokens": sum(map(len, responses)),
                    "emitted": emitted,
                    "begin": begin,
                    "end": end,
                    "elapsed": end - begin,
                    "workers": n,
                    "worker_s": sum(b - a for a, b, _, _ in tasks),
                    "last": int(end == max(t[1] for t in record["backwards"])),
                    "exposed_s": max(0.0, end - max(s["gen"], begin)),
                }
            )
        assert next(work, None) is None
    job["split_last"] = sum(r["last"] for r in rows if r["workers"] == 4)
    job["worker_s"] = sum(r["worker_s"] for r in rows)
    return rows


def timeline(name, data):
    for r in data[-1]:
        step = r["step"]
        for rank, (a, b) in enumerate(r["generations"]):
            yield {
                "arm": name,
                "step": step,
                "rank": rank,
                "task": "generate",
                "slot": -1,
                "start": a,
                "end": b,
            }
        work = iter(r["backwards"])
        for slot, _ in r["routes"]:
            sharded = any(x["slot"] == slot for x in r.get("splits", []))
            for _ in range(4 if sharded else 1):
                a, b, _, rank = next(work)
                yield {
                    "arm": name,
                    "step": step,
                    "rank": rank,
                    "task": "split" if sharded else "dense",
                    "slot": slot,
                    "start": a,
                    "end": b,
                }


def telemetry(name, data):
    """Physical GPU summary. Ray rank ordering can differ from device order."""
    samples = defaultdict(list)
    peaks = defaultdict(int)
    spans = iter((r["epoch_end"] - r["seconds"], r["epoch_end"]) for r in data[-1])
    a, b = next(spans)
    with (ROOT / name / "gpu.csv").open() as f:
        for row in csv.reader(f):
            if len(row) != 5:
                continue
            stamp, device, busy, used, _ = row
            device = device.strip()
            peaks[device] = max(peaks[device], int(used))
            t = (
                datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f")
                .replace(tzinfo=timezone.utc)
                .timestamp()
            )
            while t > b:
                a, b = next(spans, (float("inf"), float("inf")))
            if a <= t <= b:
                samples[device].append(int(busy))
    for device, values in sorted(samples.items()):
        yield {
            "arm": name,
            "gpu": device,
            "samples": len(values),
            "busy_total": sum(values),
            "mean_busy": st.mean(values),
            "job_peak_mib": peaks[device],
        }


def main():
    from tokenizers import Tokenizer

    cfg = load(OUT / "protocol.json")
    selection = load(OUT / "selection.json")
    check_codes({**cfg["scripts"], **selection["code"]})
    os.environ["P2_GPUS"] = cfg["gpus"]
    tokenizer = Tokenizer.from_file(os.environ["MODEL"] + "/tokenizer.json")
    bank = load(Path("results/long/rows.json"))["train"]
    runs = {}
    workers = []
    routes = []
    groups = []
    for name, variant in selection["variants"].items():
        data = summarize_job(name, cfg, bank, tokenizer.decode, root=ROOT, log_dir=LOG)
        workers.extend(metadata(name, variant, cfg["gpus"]))
        routes.extend(annotate(ROOT / name, data, variant))
        groups.extend(placements(name, data))
        runs[name] = data
        print(
            name,
            *[
                round(data[0][k], 4)
                for k in (
                    "tokens_s",
                    "gen_tokens_s",
                    "p95",
                    "wait_s",
                    "peak_gib",
                    "splits",
                )
            ],
        )
    save(OUT / "training.csv", [d[0] for d in runs.values()])
    save(OUT / "steps.csv", [s for d in runs.values() for s in d[1]])
    save(OUT / "hashes.csv", [d[2] for d in runs.values()])
    save(OUT / "workers.csv", workers)
    save(OUT / "routes.csv", routes)
    save(OUT / "groups.csv", groups)
    save(OUT / "timeline.csv", [t for n, d in runs.items() for t in timeline(n, d)])
    save(OUT / "telemetry.csv", [t for n, d in runs.items() for t in telemetry(n, d)])
    pairs = []
    answers = []
    for a, b in selection["pairs"]:
        record, items = compare(a, b, runs[a], runs[b])
        for key, col in (
            ("job_ratio", "job_tokens_s"),
            ("gen_ratio", "gen_tokens_s"),
            ("wait_ratio", "wait_s"),
        ):
            record[key] = runs[b][0][col] / runs[a][0][col]
        pairs.append(record)
        answers.extend(items)
        print(a, b, record["identical"], record["throughput"], record["p95_reduction"])
    save(OUT / "paired.csv", pairs)
    save(OUT / "answers.csv", answers)


if __name__ == "__main__":
    main()
