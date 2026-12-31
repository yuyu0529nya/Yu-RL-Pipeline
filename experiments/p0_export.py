"""Verify live labels against the original input bank. Export compact records."""

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

from experiments.framework_export import score
from experiments.long_report import records
from experiments.p0_plan import ROOT, STEPS, plan


def audit(arm):
    folder = ROOT / arm
    rows = json.loads(Path("results/long/rows.json").read_text())["train"]
    checked = []
    if arm == "verl":
        order = plan()
        raw = records(folder / "scores.jsonl")
        assert len(raw) == 96 * STEPS
        for i, (slot, hit, text) in enumerate(raw):
            assert slot == i // 4
            idx = order[slot]
            assert score(text, rows[idx]["gold"]) == hit
            checked.append(
                [slot, idx, hit, None, hashlib.sha256(text.encode()).hexdigest()]
            )
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(os.environ["MODEL"])
        data = records(folder / "steps.jsonl")
        assert len(data) == STEPS
        compact = []
        for k, r in enumerate(data):
            assert r["step"] == k + 1 and len(r["samples"]) == 24
            for j, (idx, hits, seqs, _) in enumerate(r.pop("samples")):
                assert len(hits) == len(seqs) == 4
                for hit, ids in zip(hits, seqs):
                    text = tokenizer.decode(ids, skip_special_tokens=True)
                    assert score(text, rows[idx]["gold"]) == hit and 0 < len(ids) <= 256
                    checked.append(
                        [
                            k * 24 + j,
                            idx,
                            hit,
                            len(ids),
                            hashlib.sha256(text.encode()).hexdigest(),
                        ]
                    )
            compact.append(r)
        (folder / "timing.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in compact)
        )
    assert len(checked) == STEPS * 96
    (folder / "audit.jsonl").write_text("".join(json.dumps(s) + "\n" for s in checked))
    with (folder / "gpu.csv").open() as stream:
        samples = [r for r in csv.reader(stream) if len(r) == 5]
    assert {int(r[1]) for r in samples} == {0, 1, 3, 4, 5, 7}
    mem = {
        str(i): max(int(r[3]) for r in samples if int(r[1]) == i)
        for i in (0, 1, 3, 4, 5, 7)
    }
    (folder / "gpu_peak.json").write_text(json.dumps(mem, indent=2))
    print(arm, len(checked), sum(r[2] for r in checked))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        audit(name)
    rows = json.loads(Path("long/p0/eval_bank.json").read_text())
    (ROOT / "tasks.json").write_text(
        json.dumps([[r["task"], r["split"], len(r["y"]), r["source"]] for r in rows])
    )
