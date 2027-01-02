"""Export answer-count histograms and check raw GSM8K evaluation coverage."""

import json
from collections import Counter

from experiments.p27_task import compact, digest
from experiments.p44_eval import model, schedule
from experiments.p44_task import LOG, OUT, REPORT
from experiments.p421_plan import FORMAL, read, seal, sha
from experiments.p421_replay import load_csv


def hits(job):
    """Yield the number of correct answers in each group of four in input order."""
    if job.startswith("verl_"):
        with (OUT / job / "scores.jsonl").open() as f:
            for i in range(24 * 24):
                group = [json.loads(next(f)) for _ in range(4)]
                assert all(index == i for index, _, _ in group)
                yield sum(stat["correct"] for _, stat, _ in group)
            assert next(f, None) is None
    else:
        with (OUT / job / "steps.jsonl").open() as f:
            for j, line in enumerate(f):
                samples = json.loads(line)["samples"]
                assert len(samples) == 24
                for slot, (i, values, _, _) in enumerate(samples):
                    assert i == j * 24 + slot and len(values) == 4
                    assert set(values) <= {0, 1}
                    yield int(sum(values))


def extract():
    hashes, timing, groups = {}, {}, {}
    for job in FORMAL:
        assert (LOG / f"{job}.exit").read_text().strip() == "0"
        source = "scores.jsonl" if job.startswith("verl_") else "steps.jsonl"
        for key in ("console.log", "gpu.csv", source):
            hashes[f"{job}/{key}"] = sha(OUT / job / key)
        data = list(hits(job))
        assert len(data) == 576 and set(data) <= set(range(5))
        groups[job] = [data[i : i + 24] for i in range(0, 576, 24)]
    scores = {
        (r["mode"], r["job"], int(r["case"])): r for r in load_csv(REPORT, "eval")
    }
    for mode in ("primary", "reverse"):
        assert (LOG / f"{mode}.exit").read_text().strip() == "0"
        start, end = [int((LOG / f"{mode}.{k}").read_text()) for k in ("start", "end")]
        timing[mode] = end - start
        for rank in range(6):
            path = OUT / mode / f"{rank}.jsonl"
            hashes[f"{mode}/{rank}.jsonl"] = sha(path)
            with path.open() as f:
                for (job, step), line in zip(schedule(mode), f, strict=True):
                    name, k, fp, batch = json.loads(line)
                    assert (job, step) == (name, k)
                    assert fp == sha(model(job, k) / "adapter_model.safetensors")
                    if step:
                        assert fp == read(REPORT / f"{job}_audit.json")["checkpoint"]
                    assert [b[0] for b in batch] == list(range(1319))[rank::6]
                    for i, stat, ids in batch:
                        row = scores.pop((mode, job, i))
                        assert digest(compact(ids)) == row["sha"] and len(ids) == int(
                            row["tokens"]
                        )
                        assert all(
                            stat[key] == int(row[key]) for key in ("parsed", "correct")
                        )
    assert not scores
    seal(REPORT / "evidence.json", dict(hashes=hashes, seconds=timing, groups=groups))


def group_stats(records):
    data = read(REPORT / "evidence.json")
    assert (
        set(data["seconds"]) == {"primary", "reverse"}
        and min(data["seconds"].values()) > 0
    )
    assert len(data["hashes"]) == 30 and all(
        len(v) == 64 for v in data["hashes"].values()
    )
    assert set(data["groups"]) == set(records) == set(FORMAL)
    counts = {arm: [0] * 5 for arm in ("verl", "fast")}
    for job, block in data["groups"].items():
        total = counts[job.split("_")[0]]
        for hist, row in zip(block, records[job]["steps"], strict=True):
            assert len(hist) == 24 and set(hist) <= set(range(5))
            assert sum(hist) == row["correct"]
            assert sum(0 < n < 4 for n in hist) == row["mixed"]
            for n in hist:
                total[n] += 1
    return dict(groups_by_hits=counts, eval_gpu_h=sum(data["seconds"].values()) / 600)


def baseline_changes(rows):
    """Pair each seed with one common initial decoding, counting format failures."""

    def category(row):
        if int(row["correct"]):
            return "correct"
        return "wrong" if int(row["parsed"]) else "unparsed"

    outcomes = {
        (r["job"], r["case"]): category(r) for r in rows if r["mode"] == "primary"
    }
    changes = {arm: Counter() for arm in ("verl", "fast")}
    for (job, case), value in outcomes.items():
        if job != "initial":
            changes[job.split("_")[0]][outcomes["initial", case] + "_to_" + value] += 1
    assert all(sum(out.values()) == 3957 for out in changes.values())
    return changes


if __name__ == "__main__":
    extract()
    print(group_stats({job: read(REPORT / f"{job}_audit.json") for job in FORMAL}))
