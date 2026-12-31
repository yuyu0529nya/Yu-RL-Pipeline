"""Decode and rescore every P2-10 endpoint, replay, split pair and curve."""

import json
from collections import defaultdict

from experiments import p29_export
from experiments.p23_plan import sha
from experiments.p27_task import read, tokenizer
from experiments.p29_export import stress_pairs
from experiments.p210_data import BASE, LOG, OUT, ROOT
from experiments.p210_metrics import tables
from experiments.p210_plan import EVALS, checkpoint, evaluations, rows
from experiments.r2_stats import save


def export():
    bank = read(BASE)
    stress = {r["original"]: r for r in read(LOG / "stress.json")}
    t = tokenizer()
    assert len(bank) == 962 and len(stress) == 748
    p29_export.ROOT = ROOT
    p29_export.checkpoint = checkpoint
    p29_export.schedule = evaluations
    buckets = defaultdict(list)
    files = []
    for mode in EVALS:
        target = {
            "primary": "eval",
            "curve": "eval",
            "primary_cold": "repeat",
            "primary_stress": "stress_eval",
        }[mode]
        data, raw = p29_export.extract(mode, bank, stress, t)
        buckets[target].extend({"mode": mode, **r} for r in data)
        files.extend(raw)
    save(OUT / "eval_hashes.csv", files)
    for key, b in buckets.items():
        save(OUT / f"{key}.csv", b)
    base = rows("eval")
    pairs = stress_pairs(base, rows("stress_eval"), rows("stress_cases"))
    save(OUT / "stress.csv", pairs)
    detail, decision = tables(base, rows("training"), rows("repeat"), pairs)
    for key, table in detail.items():
        save(OUT / f"{key}.csv", table)
    (OUT / "verdict.json").write_text(json.dumps(decision, indent=2) + "\n")
    (OUT / "checks.sha256").write_text(
        "".join(
            f"{sha(p)}  {p.name}\n"
            for p in sorted(OUT.iterdir())
            if p.suffix in {".csv", ".json", ".svg"}
        )
    )
    print(decision, flush=True)


if __name__ == "__main__":
    assert __debug__
    export()
