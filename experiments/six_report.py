"""Aggregate synchronized rank logs and wall-clock GPU samples. Standard library only."""

import csv
import json
import math
import statistics as st
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


def read_run(path):
    ranks = sorted(path.glob("rank*.jsonl"))
    records = defaultdict(list)
    for rank, file in enumerate(ranks):
        for line in file.read_text().splitlines():
            r = json.loads(line)
            assert r["rank"] == rank and r["world"] == len(ranks)
            records[r["rep"], r["arm"]].append(r)
    assert records
    return records, read_traces(path)


def read_traces(path):
    traces = defaultdict(list)
    with (path / "gpu.csv").open() as stream:
        for row in csv.reader(stream):
            if len(row) != 5:
                continue
            date, device, gpu, memory, _ = row
            ts = (
                datetime.strptime(date, "%Y/%m/%d %H:%M:%S.%f")
                .replace(tzinfo=timezone.utc)
                .timestamp()
            )
            traces[int(device)].append((ts, int(gpu), int(memory)))
    return traces


def gpu_busy(traces, devices, start, end):
    values = []
    for gpu in devices:
        points = [u for t, u, _ in traces[gpu] if start <= t < end]
        assert points, (gpu, start, end)
        values.append(st.mean(points))
    return st.mean(values)


def audit(
    path, parts=("sampling", "batch", "native", "cycle", "scale1", "scale2", "scale3")
):
    rows = []
    ref = {}
    collected = {}
    evidence = []
    for part in parts:
        records, traces = read_run(path / part)
        count = {"sampling": 5, "batch": 3, "native": 2, "cycle": 7}.get(part, 1)
        assert len(records) == count * 3, (part, len(records))
        for (rep, arm), group in records.items():
            r = group[0]
            world = r["world"]
            devices = [v["gpu"] for v in group]
            assert len(set(devices)) == len(group) == world and rep in range(3)
            assert all(
                v["adapter"] == ref.setdefault("adapter", v["adapter"]) for v in group
            )
            prompts = [v["prompt_sha"] for v in group]
            assert ref.setdefault(("inputs", world), prompts) == prompts
            tokens = sum(v["tokens"] for v in group)
            hits = sum(v["hits"] for v in group)
            assert tokens == 18432
            start = min(v["start"] for v in group)
            end = max(v["end"] for v in group)
            middle = max(v.get("middle", v["end"]) for v in group)
            train = end - middle
            log = {
                "part": part,
                "arm": arm,
                "rep": rep,
                "gpus": world,
                "seconds": end - start,
                "gpu_s": world * (end - start),
                "gpu_busy": gpu_busy(traces, devices, start, end),
                "output_tokens": tokens,
                "hits": hits,
                "peak_mib": r["peak_mib"]
                if r["peak_mib"] is None
                else max(v["peak_mib"] for v in group),
                "sample_s": middle - start,
                "sample_tps": tokens / (middle - start),
            }
            signature = [(v["output_sha"], v["logp_sha"], v["hits"]) for v in group]
            if "tape" in r:
                assert len({v["delta_sha"] for v in group}) == 1
                assert all(
                    v["init_sha"] == ref.setdefault("initial", v["init_sha"])
                    for v in group
                )
                assert all(
                    v["tape"] == r["tape"] and v["counts"] == r["counts"] for v in group
                )
                method, sampler = arm.split("/")
                mixed = sum(r["counts"])
                key = (rep, sampler)
                # Same global tape and reward count even across world sizes.
                assert ref.setdefault(key, (r["tape"], mixed, hits)) == (
                    r["tape"],
                    mixed,
                    hits,
                ), (part, arm, rep)
                if world == 6:
                    assert (signature, mixed) == collected[key], (part, arm, rep)
                steps = len(r["step_ends"])
                assert all(
                    len(v["step_ends"]) == steps == math.ceil(mixed / 6) for v in group
                )
                n = sum(len(v["after"]) for v in group)
                assert n == 255
                log.update(
                    update_s=train,
                    steps=steps,
                    train_tokens=mixed * 32,
                    train_tps=mixed * 32 / train,
                    update_busy=gpu_busy(traces, devices, middle, end),
                    sample_busy=gpu_busy(traces, devices, start, middle),
                    redistribution_ms=1000
                    * (middle - max(v["generated"] for v in group)),
                    sample_peak_mib=max(v["collection_peak_mib"] for v in group),
                    heldout=sum(sum(v["after"]) for v in group),
                    initial_hits=sum(sum(v["before"]) for v in group),
                    max_local_groups=max(r["counts"]),
                    step_ms=1000 * train / steps,
                )
                assert log["initial_hits"] == 200
                for other, cos in r["cosines"].items():
                    if other != arm and other.split("/")[1] == sampler:
                        evidence.append(
                            {
                                "rep": rep,
                                "sampler": sampler,
                                "actors": sorted([method, other.split("/")[0]]),
                                "cos": cos,
                            }
                        )
            else:
                mixed = sum(v["mixed"] for v in group)
                for v in group:
                    assert v["mixed"] == sum(0 < sum(g) < 4 for g in v["scores"])
                    assert v["hits"] == sum(map(sum, v["scores"]))
                    assert len(v["ids"]) == 96 and all(
                        len(g) == 4 and all(len(y) == 8 for y in g) for g in v["ids"]
                    )
                collected[rep, arm] = signature, mixed
            log.update(
                mixed=mixed,
                mixed_per_s=mixed / (middle - start),
                effective_per_s=mixed / (end - start),
            )
            rows.append(log)
    return rows, evidence


def aggregate(rows):
    summary = []
    for part, arm in sorted({(v["part"], v["arm"]) for v in rows}):
        group = [v for v in rows if v["part"] == part and v["arm"] == arm]
        assert sorted(v["rep"] for v in group) == [0, 1, 2]

        def total(key, group=group):
            return sum(v[key] for v in group)

        obj = {
            "part": part,
            "arm": arm,
            "gpus": group[0]["gpus"],
            "mean_s": total("seconds") / 3,
            "mean_gpu_s": total("gpu_s") / 3,
            "busy_pct": st.mean(v["gpu_busy"] for v in group),
            "hits": total("hits"),
            "mixed": total("mixed"),
            "sample_s": total("sample_s") / 3,
            "sample_tps": total("output_tokens") / total("sample_s"),
            "mixed_per_s": total("mixed") / total("sample_s"),
            "effective_per_s": total("mixed") / total("seconds"),
            "peak_mib": max(v["peak_mib"] or 0 for v in group) or None,
        }
        if "train_tps" in group[0]:
            obj.update(
                update_s=total("update_s") / 3,
                steps=total("steps"),
                step_ms=1000 * total("update_s") / total("steps"),
                update_busy_pct=st.mean(v["update_busy"] for v in group),
                train_tps=total("train_tokens") / total("update_s"),
                heldout=[v["heldout"] for v in group],
                max_collect_mib=max(v["sample_peak_mib"] for v in group),
            )
        summary.append(obj)
    return summary


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
            lineterminator="\n",
        )
        w.writeheader()
        for row in rows:
            w.writerow(
                {k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}
            )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    rows, evidence = audit(folder)
    write(folder / "runs.csv", rows)
    write(folder / "summary.csv", aggregate(rows))
    (folder / "cosines.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print("Audited", len(rows), "synchronized runs")
