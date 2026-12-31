"""Memory and throughput with identical prompt indices and importance weights."""

import json
import os

from tokenizers import Tokenizer

from experiments.p15_stats import OUT, ROOT, read_csv
from experiments.r2_stats import gpu, mask_check, records, save, score


def main():
    path = ROOT / "locked"
    ref = records(ROOT / "mix0/steps.jsonl")
    trial = records(path / "steps.jsonl")
    tok = Tokenizer.from_file(os.environ["MODEL"] + "/tokenizer.json")
    bank = json.loads((ROOT.parent / "long/rows.json").read_text())["train"]
    assert len(ref) == len(trial) == 200
    rows = []
    spans = []
    for a, b in zip(ref, trial, strict=True):
        assert a.get("design") == b.get("design") and a["step"] == b["step"]
        assert [s[0] for s in a["samples"]] == [s[0] for s in b["samples"]]
        assert len(b["samples"]) == 24
        for idx, h, ys, _ in b["samples"]:
            assert len(ys) == len(h) == 4
            for y, r in zip(ys, h, strict=True):
                mask_check(y, False)
                assert (
                    score(tok.decode(y, skip_special_tokens=True), bank[idx]["gold"])
                    == r
                )
        mixed = sum(0 < sum(s[1]) < 4 for s in b["samples"])
        assert mixed == len(b["routes"]) == sum(t[2] for t in b["backwards"])
        spans.append((b["epoch_end"] - b["seconds"], b["epoch_end"]))
        rows.append(
            {
                "step": b["step"],
                "seconds": b["seconds"],
                "mixed": mixed,
                "tokens": sum(len(y) for s in b["samples"] for y in s[2]),
            }
        )
    peak, util = gpu(path, spans)
    secs = sum(x["seconds"] for x in rows)
    speed = sum(x["tokens"] for x in rows) / secs
    main = next(r for r in read_csv(OUT / "training.csv") if r["arm"] == "mix0")
    summary = {
        "slots": 4800,
        "steps": len(rows),
        "seconds": secs,
        "peak_GiB": peak,
        "busy": util,
        "control_tokens_s": speed,
        "mix_tokens_s": main["tokens_s"],
        "speed": float(main["tokens_s"]) / speed,
        "mixed_s": sum(r["mixed"] for r in rows) / secs,
        "mix_mixed_s": main["mixed_s"],
    }
    print(summary)
    save(OUT / "locked_steps.csv", rows)
    save(OUT / "locked.csv", [summary])
    assert summary["speed"] >= 0.95


if __name__ == "__main__":
    main()
