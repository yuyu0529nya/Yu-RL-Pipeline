"""Check matched Yu schedules and summarize greedy validation without GPU packages."""

import json
import statistics
from pathlib import Path

from experiments.long_report import overlap, records


def compare(root):
    stream, serial = (root / key for key in ("stream", "serial"))
    a, b = (records(d / "scores.jsonl") for d in (stream, serial))
    assert len(a) == len(b) == 768
    aa, bb = (records(d / "steps.jsonl") for d in (stream, serial))
    assert len(aa) == len(bb) == 8
    assert all(r["mode"] == "stream" for r in aa)
    assert all(r["mode"] == "serial" for r in bb)
    pairs = []
    for i, (u, v) in enumerate(zip(aa, bb)):
        assert u["step"] == v["step"] == i + 1
        s = slice(i * 96, (i + 1) * 96)
        pairs.append(
            {
                "step": i + 1,
                "identical_token_sequences": sum(
                    x[3] == y[3] for x, y in zip(a[s], b[s])
                ),
                "same_weights": u["weights"] == v["weights"],
                "same_rewards": [x[1] for x in a[s]] == [x[1] for x in b[s]],
                "stream_seconds": u["seconds"],
                "serial_seconds": v["seconds"],
                "overlap": overlap(u["generations"], u["backwards"]),
            }
        )
    return {
        "same_sequences": sum(r["identical_token_sequences"] for r in pairs),
        "same_model_steps": sum(r["same_weights"] for r in pairs),
        "faster_steps": sum(r["stream_seconds"] < r["serial_seconds"] for r in pairs),
        "mean_overlap": statistics.mean(r["overlap"] for r in pairs),
        "change_pct": 100
        * (sum(r["seconds"] for r in aa) / sum(r["seconds"] for r in bb) - 1),
        "pairs": pairs,
    }


def greedy(report):
    baseline = report["initial"]
    results = {}
    for name, data in report.items():
        assert len(data) == 48 and [x[:2] for x in data] == [x[:2] for x in baseline]
        results[name] = {
            "hits": sum(x[2] for x in data),
            "recovered": sum(x[2] > y[2] for x, y in zip(data, baseline)),
            "lost": sum(x[2] < y[2] for x, y in zip(data, baseline)),
            "mean_tokens": sum(x[3] for x in data) / len(data),
        }
    return results


if __name__ == "__main__":
    folder = Path("results/long")
    results = compare(folder)
    if (folder / "heldout.json").exists():
        results["heldout"] = greedy(json.loads((folder / "heldout.json").read_text()))
    if (folder / "slime_sleep/heldout.json").exists():
        extra = json.loads((folder / "slime_sleep/heldout.json").read_text())
        assert (
            extra["initial"]
            == json.loads((folder / "heldout.json").read_text())["initial"]
        )
        results["heldout"].update(greedy(extra))
    (folder / "paired.json").write_text(json.dumps(results, indent=2) + "\n")
    print({k: v for k, v in results.items() if k != "pairs"})
