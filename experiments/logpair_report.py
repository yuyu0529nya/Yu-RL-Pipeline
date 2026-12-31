"""Summarize paired logprob trials, retaining token and model identity checks."""

import csv
import json
import sys
from pathlib import Path


def unpack(record):
    answers = []
    for idx, scores, ids, _ in record["samples"]:
        assert len(scores) == len(ids) == 4
        answers.extend((idx, score, seq) for score, seq in zip(scores, ids))
    assert len(answers) == 96 and all(0 < len(a[2]) <= 256 for a in answers)
    return answers


def audit(pair):
    k = pair["step"]
    assert pair["order"] == (["logs", "ids"] if k % 2 else ["ids", "logs"])
    row = {"step": k, "first": pair["order"][0]}
    records = pair["records"]
    a, b = [unpack(records[key]) for key in ("logs", "ids")]
    assert [x[0] for x in a] == [x[0] for x in b]
    for key, seqs in (("logs", a), ("ids", b)):
        rec = records[key]
        assert rec["step"] == k
        for metric in (
            "seconds",
            "gen",
            "tail",
            "reduce",
            "publish",
            "grad",
            "weights",
        ):
            row[f"{key}_{metric}"] = rec[metric]
        row[f"{key}_tokens"] = sum(len(x[2]) for x in seqs)
    row.update(
        same_answers=sum(x[2] == y[2] for x, y in zip(a, b)),
        same_rewards=sum(x[1] == y[1] for x, y in zip(a, b)),
        same_weights=int(row["logs_weights"] == row["ids_weights"]),
        start_state=pair["start_state"],
    )
    return row


def main(root):
    rows = [
        audit(json.loads(line))
        for line in (root / "pairs.jsonl").read_text().splitlines()
    ]
    assert [r["step"] for r in rows] == list(range(1, len(rows) + 1))
    with (root / "paired.csv").open("w") as stream:
        out = csv.DictWriter(stream, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)
    for name, group in (
        ("all", rows),
        ("after_first", rows[1:]),
        ("logs_first", rows[::2]),
        ("ids_first", rows[1::2]),
    ):
        if not group:
            continue
        print(
            name,
            len(group),
            "ids faster",
            sum(r["ids_seconds"] < r["logs_seconds"] for r in group),
        )
        rates = []
        for key in ("logs", "ids"):
            totals = {
                m: sum(r[f"{key}_{m}"] for r in group)
                for m in ("seconds", "gen", "tail", "tokens")
            }
            rates.append(totals["tokens"] / totals["seconds"])
            print(key, totals, rates[-1])
        print("speedup", rates[-1] / rates[0])
    for k in ("same_answers", "same_rewards", "same_weights"):
        print(k, sum(r[k] for r in rows))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
