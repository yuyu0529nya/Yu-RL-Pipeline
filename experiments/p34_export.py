"""Replay job settings, reward and held-out answers on the server. Only export counters and hashes."""

import json
import os
import sys
from collections import defaultdict

from experiments import p32_export as yu
from experiments import p211_export as native
from experiments.p23_plan import sha
from experiments.p27_task import CAP, SEEDS, N, compact, digest, fields, read, tokenizer
from experiments.p32_plan import GPUS
from experiments.p34_control import LOG, ROOT
from experiments.p34_eval import schedule
from experiments.p211_plan import BASE, adapter
from experiments.r2_stats import save

DEST = ROOT / "report"


def training(names, t):
    src = read(native.LOG / "mix.json")
    tables = defaultdict(list)
    yu.ROOT = ROOT
    yu.LOG = native.SLOG = LOG
    for name in names:
        path = ROOT / name
        assert (LOG / f"{name}.exit").read_text().strip() == "0"
        kind, suffix = name.rsplit("_", 1)
        seed = SEEDS["abc".index(suffix)]
        if kind == "verl":
            data = native.audit(path, "verl", seed, 24, 6, t, src)
        else:
            spec = {
                "projection": "native" if kind in ("base", "fast") else "stable",
                "scheduler": "pool",
                "kernel": "mlp",
                "seed": seed,
            }
            data = yu.export_job(name, spec, src, t)
            variant = path / "variant.json"
            if kind not in ("ref", "base", "repeat"):
                settings = read(variant)
                data["hashes"].append(
                    {
                        "arm": "yu",
                        "seed": seed,
                        "world": 6,
                        "file": variant.name,
                        "sha": sha(variant),
                    }
                )
                if settings["decode"] != "none":
                    for gpu in GPUS.split(","):
                        config = read(path / f"vocab_{gpu}.json")
                        table = config.pop("calls")
                        tables["workers"].append(
                            dict(
                                job=name,
                                gpu=gpu,
                                **config,
                                **{f"m{i}": table.get(str(i), 0) for i in range(1, 17)},
                            )
                        )
                if settings["comm"] == "overlap":
                    with (path / "steps.jsonl").open() as f:
                        for line in f:
                            r = json.loads(line)
                            tables["waves"].append(
                                {
                                    "job": name,
                                    "step": r["step"],
                                    "waves": r["early_exchanges"],
                                }
                            )
            else:
                assert not variant.exists()
                settings = {"comm": "dense", "decode": "none", "train": "mlp"}
            if settings["train"].startswith("shared"):
                from experiments.p32_compact import PAD, WIDTH
                from experiments.p34_span import span

                with (path / "steps.jsonl").open() as f:
                    batch = [json.loads(l)["samples"] for l in f]
                for task in data["tasks"]:
                    i, h, ys, _ = batch[task["step"] - 1][task["slot"]]
                    prompt = src[i]["x"]
                    x = [PAD] * (WIDTH - len(prompt)) + prompt
                    task["mlp_width"] = span(([x + y for y in ys], h)).length
            tables["variants"].append(dict(job=name, **spec, **settings))
        for key, part in data.items():
            tables[key].extend({"job": name, **r} for r in part)
    for key, items in tables.items():
        if items:
            save(DEST / f"{key}.csv", items)


def held_out(t):
    bank = read(BASE)
    assert len(bank) - N == 770
    rows = []
    for mode in ("quality", "reverse"):
        assert (LOG / f"{mode}.exit").read_text().strip() == "0"
        for rank in range(6):
            with (ROOT / mode / f"{rank}.jsonl").open() as f:
                for exp, line in zip(schedule(mode), f, strict=True):
                    name, k, fp, batch = json.loads(line)
                    assert (name, k) == exp and fp == sha(
                        adapter(name, k, ROOT) / "adapter_model.safetensors"
                    )
                    assert [x[0] for x in batch] == list(range(N, len(bank)))[rank::6]
                    for i, stats, y in batch:
                        assert 0 < len(y) <= CAP and (
                            len(y) == CAP or y[-1] in (151643, 151645)
                        )
                        text = t.decode(y, skip_special_tokens=True)
                        assert fields(text, bank[i]["gold"], t) == stats
                        rows.append(
                            dict(
                                mode=mode,
                                job=name,
                                step=k,
                                case=i,
                                task=bank[i]["task"],
                                adapter=fp,
                                tokens=len(y),
                                sha=digest(compact(y)),
                                **stats,
                            )
                        )
    save(DEST / "eval.csv", rows)


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    DEST.mkdir(exist_ok=True)
    if sys.argv[1:] == ["held"]:
        held_out(tokenizer())
    elif sys.argv[1:]:
        training(sys.argv[1:], tokenizer())
    else:
        from experiments.p34_plan import jobs, manifest

        (DEST / "protocol.json").write_text(json.dumps(manifest(), indent=2) + "\n")

        training(jobs(), tokenizer())
        held_out(tokenizer())
