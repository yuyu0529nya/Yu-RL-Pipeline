"""Re-score complete GRPO jobs and compare every request against its paired control."""

import hashlib
import json
import os
import statistics as st
import sys
from pathlib import Path

from experiments.p2_report import gpu, pipeline, records, save, summarize
from experiments.p23_plan import LOG, OUT, ROOT, sha


def hash_ids(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def read_config(d):
    cfg = json.loads((d / "config.json").read_text())
    assert Path(cfg.pop("out")).resolve() == d.resolve()
    return cfg


def summarize_job(name, protocol, bank, decode, *, root=ROOT, log_dir=LOG):
    d = root / name
    assert (log_dir / f"{name}.exit").read_text().strip() == "0"
    cfg = read_config(d)
    assert (
        cfg == read_config(root / "base") == read_config(Path("results/p2/safe_2048"))
    )
    assert cfg["initial"] == protocol["adapter"] and cfg["inputs"] == protocol["inputs"]
    mode = (
        json.loads((d / "operators.json").read_text())["mode"]
        if (d / "operators.json").is_file()
        else "base"
    )
    if mode != "base":
        assert "P23_INSTALLED " + mode in (d / "console.log").read_text()
    steps, spans, trace, config = pipeline(
        "safe", 2048, d, protocol["order"], bank, 24, decode
    )
    peak, busy = gpu(d, spans)
    summary = summarize(mode, 2048, steps, peak, busy, None)
    del summary["monitored_s"]
    raw = records(d / "steps.jsonl")
    for r, s in zip(raw, steps, strict=True):
        start, end = max(r["generations"], key=lambda pair: pair[1])
        s["slow_rank"] = max(range(6), key=lambda j: r["generations"][j][1])
        s["slow_s"] = end - start
        s["tail"] = r["tail"]
        s["reduce"] = r["reduce"]
        s["active_tokens"] = sum(
            len(seq) for _, hs, ids, _ in r["samples"] if 0 < sum(hs) < 4 for seq in ids
        )
        s["capped_active"] = sum(
            len(seq) == 2048
            for _, hs, ids, _ in r["samples"]
            if 0 < sum(hs) < 4
            for seq in ids
        )
        s["weights"] = r["weights"]
        s["adapter"] = sha(d / f"v{r['step']}" / "adapter_model.safetensors")
        s["answers_sha"] = hash_ids([sample[:3] for sample in r["samples"]])
        s["stops_sha"] = hash_ids(sorted(r.get("canceled", {}).items()))
    valid = json.loads((d / "valid.json").read_text())
    assert len(valid["initial"]) == len(valid["after"]) == 48
    summary.update(
        median=st.median(r["seconds"] for r in steps),
        worst=max(r["seconds"] for r in steps),
        active_tokens_s=sum(s["active_tokens"] for s in steps) / summary["seconds"],
        initial_hits=sum(r[1] for r in valid["initial"]),
        end_hits=sum(r[1] for r in valid["after"]),
    )
    manifest = {
        "name": name,
        "trace": trace,
        "config": config,
        "monitor": sha(d / "gpu.csv"),
        "valid": sha(d / "valid.json"),
        "config_common": hash_ids(cfg),
    }
    return summary, steps, manifest, raw


def compare(reference, trial, a, b):
    before, ss, hash_a, rows = a
    after, tt, hash_b, trials = b
    assert hash_a["config_common"] == hash_b["config_common"]
    answers = []
    for u, v in zip(rows, trials, strict=True):
        assert u["step"] == v["step"]
        for j, (x, y) in enumerate(zip(u["samples"], v["samples"], strict=True)):
            assert x[0] == y[0]
            for k, (p, q) in enumerate(zip(x[2], y[2], strict=True)):
                answers.append(
                    {
                        "reference": reference,
                        "trial": trial,
                        "step": u["step"],
                        "slot": j,
                        "branch": k,
                        "prompt": x[0],
                        "before_len": len(p),
                        "after_len": len(q),
                        "before_hit": x[1][k],
                        "after_hit": y[1][k],
                        "before_cut": int(k in u.get("canceled", {}).get(str(j), [])),
                        "after_cut": int(k in v.get("canceled", {}).get(str(j), [])),
                        "before_hash": hash_ids(p),
                        "after_hash": hash_ids(q),
                    }
                )
    diff = {
        key + "_diff": sum(r["before_" + key] != r["after_" + key] for r in answers)
        for key in ["len", "hit", "cut", "hash"]
    }
    for k in ("grad", "weights", "adapter"):
        diff[k + "_diff"] = sum(u[k] != v[k] for u, v in zip(ss, tt, strict=True))
    diff["valid_diff"] = int(hash_a["valid"] != hash_b["valid"])
    summary = {
        "reference": reference,
        "trial": trial,
        "p95_before": before["p95"],
        "p95_after": after["p95"],
        "p95_reduction": 1 - after["p95"] / before["p95"],
        "step_reduction": 1 - after["seconds"] / before["seconds"],
        "gen_reduction": 1 - after["gen"] / before["gen"],
        "throughput": after["tokens_s"] / before["tokens_s"],
        "mixed_ratio": after["mixed_s"] / before["mixed_s"],
        "gpu_h_saved": before["gpu_h"] - after["gpu_h"],
        "faster": sum(u["seconds"] > v["seconds"] for u, v in zip(ss, tt, strict=True)),
        **diff,
        "identical": int(not any(diff.values())),
    }
    return summary, answers


def main(names):
    from tokenizers import Tokenizer

    protocol = json.loads((OUT / "protocol.json").read_text())
    os.environ["P2_GPUS"] = protocol["gpus"]
    for file, digest in protocol["scripts"].items():
        assert sha(Path("experiments") / file) == digest, file
    tok = Tokenizer.from_file(os.environ["MODEL"] + "/tokenizer.json")
    bank = json.loads(Path("results/long/rows.json").read_text())["train"]
    data = {}
    rows = []
    selection = json.loads((OUT / "selection.json").read_text())
    modes = dict(selection["jobs"])
    for file, digest in selection["code"].items():
        assert sha(Path("experiments") / file) == digest, file
    for name in names:
        data[name] = summarize_job(name, protocol, bank, tok.decode)
        r = data[name][0]
        assert modes[name] == r["method"]
        if modes[name] != "base":
            metas = [
                json.loads(f.read_text())
                for f in sorted((ROOT / name).glob("worker_*.json"))
            ]
            assert len(metas) == 6 and {a["gpu"] for a in metas} == set(
                protocol["gpus"].split(",")
            )
            for row in metas:
                assert row["mode"] == r["method"] and row["layers"] == 28
                assert (row["fast_calls"] > 0) == (r["method"] == "fast")
                rows.append({"name": name, **row})
        print(
            name,
            *[
                round(r[k], 5)
                for k in (
                    "s_step",
                    "p95",
                    "gen",
                    "tokens_s",
                    "mixed_s",
                    "peak_gib",
                    "busy",
                    "gpu_h",
                )
            ],
        )
    if rows:
        save(OUT / "workers.csv", rows)
    save(OUT / "training.csv", [a[0] for a in data.values()])
    save(OUT / "steps.csv", [s for a in data.values() for s in a[1]])
    save(OUT / "hashes.csv", [a[2] for a in data.values()])
    comparisons = []
    answers = []
    for name in names:
        if name == "base":
            continue
        ref = (
            "base_b"
            if name.endswith("_b") and name != "base_b" and "base_b" in names
            else "base"
        )
        result, items = compare(ref, name, data[ref], data[name])
        comparisons.append(result)
        answers.extend(items)
        print(result)
    if comparisons:
        save(OUT / "paired.csv", comparisons)
        save(OUT / "answers.csv", answers)


if __name__ == "__main__":
    main(sys.argv[1:])
