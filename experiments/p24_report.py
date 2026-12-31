"""Re-score all online outputs. Reuse the P2-3 measurements and trajectory checks."""

import csv
import json
import os
from datetime import datetime
from pathlib import Path

from experiments.p23_plan import sha
from experiments.p23_report import compare, summarize_job
from experiments.p24_plan import OUT, ROOT
from experiments.p24light import supplemental
from experiments.r2_stats import save


def main():
    from tokenizers import Tokenizer

    cfg, selection = [
        json.loads((OUT / (n + ".json")).read_text()) for n in ("protocol", "selection")
    ]
    supplemental(selection)
    os.environ["P2_GPUS"] = cfg["gpus"]
    for filename, digest in {**cfg["scripts"], **selection["code"]}.items():
        assert sha(Path("experiments") / filename) == digest, filename
    tokenizer = Tokenizer.from_file(os.environ["MODEL"] + "/tokenizer.json")
    bank = json.loads(Path("results/long/rows.json").read_text())["train"]
    runs = {}
    workers = []
    for name, mode in selection["jobs"]:
        assert mode == "fast"
        runs[name] = summarize_job(
            name, cfg, bank, tokenizer.decode, root=ROOT, log_dir=Path("long/p24")
        )
        stats, steps, _, records = runs[name]
        for step, raw in zip(steps, records, strict=True):
            offset = step["slow_rank"] * 4
            lengths = sorted(
                len(y)
                for _, _, seqs, _ in raw["samples"][offset : offset + 4]
                for y in seqs
            )
            assert len(lengths) == 16
            step["slow_longest"], step["slow_next"] = lengths[-1], lengths[-2]
            # Proxy only. Cancellations and admission can move the exact boundary.
            step["length_gap"] = lengths[-1] - lengths[-2]
        assert stats["method"] == mode
        dense = selection["variants"][name]
        for bound in ("start", "end"):
            views = json.loads((ROOT / name / f"shared_{bound}.json").read_text())
            for v in views:
                assert v.get("extra_views", 0) == (0 if dense == "base" else 114)
                assert v.get("extra_bytes", 0) == (0 if dense == "base" else 3824156672)
        kv = (ROOT / name / "console.log").read_text()
        assert "# cuda blocks: 3705," in kv
        with (ROOT / name / "gpu.csv").open() as stream:
            timestamps = [r[0] for r in csv.reader(stream) if len(r) == 5]
        first, last = (
            datetime.strptime(t, "%Y/%m/%d %H:%M:%S.%f")
            for t in (timestamps[0], timestamps[-1])
        )
        stats.update(
            monitor_first=first.isoformat(),
            monitor_last=last.isoformat(),
            monitor_s=(last - first).total_seconds(),
        )
        stats["job_tokens_s"] = stats["tokens"] / stats["monitor_s"]
        stats["gemv"] = dense
        stats["kv_blocks"] = 3705
        stats["length_gap"] = sum(s["length_gap"] for s in steps)
        stats["gen_tokens_s"] = stats["tokens"] / sum(s["gen"] for s in steps)
        files = list((ROOT / name).glob("dense_*.json"))
        assert len(files) == (0 if dense == "base" else 6)
        for gpu in cfg["gpus"].split(","):
            r = json.loads((ROOT / name / f"worker_{gpu}.json").read_text())
            assert r["gpu"] == gpu
            info = (
                {}
                if dense == "base"
                else json.loads((ROOT / name / f"dense_{gpu}.json").read_text())
            )
            assert info.get("gpu", gpu) == gpu and info.get("variant", "base") == dense
            workers.append(
                {
                    "name": name,
                    **r,
                    "gemv": dense,
                    "bytes": info.get("bytes", 0),
                    "extra_bytes": 0 if dense == "base" else 3824156672,
                    "layers_cached": info.get("layers", 0),
                    "escapes": info.get("escapes", 0),
                }
            )
        print(
            name,
            *[
                round(stats[k], 4)
                for k in [
                    "s_step",
                    "p95",
                    "gen",
                    "gen_tokens_s",
                    "tokens_s",
                    "gpu_h",
                    "peak_gib",
                    "busy",
                ]
            ],
        )
    save(OUT / "training.csv", [s[0] for s in runs.values()])
    save(OUT / "steps.csv", [r for s in runs.values() for r in s[1]])
    save(OUT / "workers.csv", workers)
    save(OUT / "hashes.csv", [s[2] for s in runs.values()])
    comparisons = []
    data = []
    for a, b in selection["pairs"]:
        record, items = compare(a, b, runs[a], runs[b])
        record["gen_ratio"] = runs[b][0]["gen_tokens_s"] / runs[a][0]["gen_tokens_s"]
        record["job_ratio"] = runs[b][0]["job_tokens_s"] / runs[a][0]["job_tokens_s"]
        comparisons.append(record)
        data.extend(items)
        print(record)
    save(OUT / "paired.csv", comparisons)
    save(OUT / "answers.csv", data)


if __name__ == "__main__":
    main()
