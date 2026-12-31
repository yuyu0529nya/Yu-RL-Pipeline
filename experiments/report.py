"""Verify the paired design and rebuild all tables from public-safe per-run JSONL."""

import argparse
import json
from pathlib import Path
from statistics import mean


def zip_equal(*columns):
    if len({len(x) for x in columns}) != 1:
        raise ValueError("unpaired evidence")
    return zip(*columns)


def read(p):
    return [json.loads(line) for line in p.read_text().splitlines()]


def training(root):
    records = []
    ref = {}
    for seed in [137, 241]:
        for arm in ["single-all", "single-selected", "dual-selected", "dual-balanced"]:
            folder = root / f"{arm}-{seed}"
            logs = [read(path) for path in sorted(folder.glob("rank*.jsonl"))]
            world = 1 if arm.startswith("single") else 2
            assert len(logs) == world, folder
            cfg = logs[0][0]
            assert cfg["world"] == world and cfg["seed"] == seed and not cfg["smoke"]
            assert cfg["mode"] == arm.split("-")[1]
            for r, log in enumerate(logs):
                assert log[0]["rank"] == r and log[0]["init_sha"] == cfg["init_sha"]
                assert (
                    log[-1]["kind"] == "done"
                    and log[-1]["final_sha"] == logs[0][-1]["final_sha"]
                )
            steps = [[v for v in l if v["kind"] == "step"] for l in logs]
            assert all(len(s) == 15 for s in steps)
            order = []
            seconds = 0.0
            skew = 0.0
            total = 0
            labels = 0
            for j, step in enumerate(zip_equal(*steps)):
                batch = step[0]["batch"]
                assert all(s["batch"] == batch and s["step"] == j for s in step)
                assert sorted(i for s in step for i in s["local"]) == sorted(batch)
                order += batch
                seconds += max(s["seconds"] for s in step)
                total += sum(s["inputs"] for s in step)
                labels += sum(s["targets"] for s in step)
                skew += max(s["compute"] for s in step) - min(
                    s["compute"] for s in step
                )
            assert len(set(order)) == len(order) == 90
            data = {
                "seed": seed,
                "arm": arm,
                "seconds": seconds,
                "input": total,
                "targets": labels,
                "input_per_s": total / seconds,
                "targets_per_s": labels / seconds,
                "gpu_s": world * seconds,
                "peak_GiB": max(s["allocated"] for a in steps for s in a) / 2**30,
                "skew_s": skew,
            }
            for kind in ["before", "after"]:
                valid = [v for l in logs for v in l if v["kind"] == kind]
                data[kind + "_hits"] = sum(v["correct"] for v in valid)
                data["valid_tokens"] = sum(v["tokens"] for v in valid)
                data[kind + "_nll"] = (
                    sum(v["nll_sum"] for v in valid) / data["valid_tokens"]
                )
                assert len(valid) == 24 and {v["index"] for v in valid} == set(
                    range(114)
                ) - set(order)
            signature = (
                order,
                cfg["encoded_sha"],
                cfg["init_sha"],
                total,
                labels,
                data["valid_tokens"],
                data["before_hits"],
            )
            assert ref.setdefault(seed, signature) == signature
            records.append(data)
    summary = {}
    for arm in dict.fromkeys(r["arm"] for r in records):
        group = [r for r in records if r["arm"] == arm]
        mean_s = mean(r["seconds"] for r in group)
        summary[arm] = {
            "seconds": mean_s,
            "input_per_s": group[0]["input"] / mean_s,
            "targets_per_s": group[0]["targets"] / mean_s,
            "peak_GiB": max(r["peak_GiB"] for r in group),
            "gpu_s": mean(r["gpu_s"] for r in group),
            "skew_s": mean(r["skew_s"] for r in group),
            "nll": mean(r["after_nll"] for r in group),
            "token_accuracy": mean(r["after_hits"] / r["valid_tokens"] for r in group),
        }
    return {"runs": records, "summary": summary}


def paired(before, after):
    return {
        "hits": sum(after),
        "fixed": sum(b and not a for a, b in zip_equal(before, after)),
        "lost": sum(a and not b for a, b in zip_equal(before, after)),
    }


def routes(root, compact=False):
    arms = ["sft", "gated"] if compact else ["sft", "binary", "shaped", "gated"]
    subdir = "compact" if compact else "router"
    sims = []
    first = None
    for seed in [137, 241, 353]:
        ref = None
        hits = {}
        for arm in arms:
            log = read(root / subdir / f"{arm}-{seed}" / "router.jsonl")
            c = log[0]
            assert c.get("compact", False) == compact
            assert c["seed"] == seed and c["arm"] == arm and not c["smoke"]
            assert log[1]["kind"] == "before" and log[-1]["kind"] == "after"
            steps = log[2:-1]
            train = [
                (key, y) for s in steps for key, y in zip_equal(s["keys"], s["labels"])
            ]
            assert len(set(train)) == len(train) == 495 and len(steps) == 31
            before = log[1]["predictions"]
            if first is None:
                first = before
            assert before == first
            signature = (train, c["init_sha"], c["data_sha"])
            if ref is None:
                ref = signature
            assert signature == ref
            pred = log[-1]["predictions"]
            assert len({e["context"] for e in pred}) == len(pred) == 104
            assert all(
                (a["context"], a["label"], a["key"])
                == (b["context"], b["label"], b["key"])
                for a, b in zip_equal(before, pred)
            )
            if not hits:
                hits["base"] = [e["prediction"] == e["label"] for e in before]
                hits["majority"] = [e["label"] == c["majority"] for e in before]
            hits[arm] = [e["label"] == e["prediction"] for e in pred]
            stats = {}
            if arm != "sft":
                wf = [
                    (w, b) for s in steps for w, b in zip_equal(s["wins"], s["active"])
                ]
                assert len(wf) == 495
                stats = {
                    "fail_groups": sum(w == 0 for w, b in wf),
                    "active_fail_groups": sum(w == 0 and b for w, b in wf),
                    "active": sum(b for w, b in wf),
                }
            sims.append(
                {
                    "seed": seed,
                    "arm": arm,
                    **paired(hits["base"], hits[arm]),
                    **stats,
                    "seconds": sum(s["seconds"] for s in steps),
                }
            )
        for arm in ["base", "majority"]:
            sims.append({"seed": seed, "arm": arm, **paired(hits["base"], hits[arm])})
        if not compact:
            next(row for row in sims if row["arm"] == "gated" and row["seed"] == seed)[
                "vs_shaped"
            ] = paired(hits["shaped"], hits["gated"])
        else:
            for arm in arms:
                original = read(root / "router" / f"{arm}-{seed}" / "router.jsonl")
                alternate = read(root / "compact" / f"{arm}-{seed}" / "router.jsonl")
                assert original[0]["init_sha"] == alternate[0]["init_sha"]
                assert [(s["keys"], s["labels"]) for s in original[2:-1]] == [
                    (s["keys"], s["labels"]) for s in alternate[2:-1]
                ]
                labels = original[-1]["predictions"]
                assert [(e["key"], e["label"]) for e in labels] == [
                    (e["key"], e["label"]) for e in first
                ]
                prev = [e["label"] == e["prediction"] for e in labels]
                next(r for r in sims if r["seed"] == seed and r["arm"] == arm)[
                    "vs_raw"
                ] = paired(prev, hits[arm])
        for row in sims[-(len(arms) + 2) :]:
            row["by_task"] = {
                task: sum(
                    ok
                    for e, ok in zip_equal(first, hits[row["arm"]])
                    if e["task"] == task
                )
                for task in sorted({e["task"] for e in first}, key=int)
            }
    summary = {}
    for arm in ["majority", "base", *arms]:
        vals = [r for r in sims if r["arm"] == arm]
        summary[arm] = {
            "hits": [r["hits"] for r in vals],
            "acc": mean(r["hits"] for r in vals) / 104,
            "fixed": sum(r["fixed"] for r in vals),
            "lost": sum(r["lost"] for r in vals),
            "macro": mean(
                ok / sum(e["task"] == task for e in first)
                for r in vals
                for task, ok in r["by_task"].items()
            ),
        }
    return {"runs": sims, "summary": summary}


def transfer(root):
    results = {}
    expected = {}
    for mode in ("router", "compact"):
        sets = json.loads((root / f"transfer-{mode}.json").read_text())
        results[mode] = {}
        for split, rows in sets.items():
            assert len(rows) == (104 if split == "internal" else 409)
            pairs = [(x["task"], x["key"], x["label"]) for x in rows]
            assert expected.setdefault(split, pairs) == pairs
            report = {}
            for arm in ("majority", "nearest", "base", "sft", "gated"):
                names = (
                    [f"{arm}-{i}" for i in (137, 241, 353)]
                    if arm in ("sft", "gated")
                    else [arm]
                )
                counts = [
                    sum(
                        (4 if name == "majority" else e[name]) == e["label"]
                        for e in rows
                    )
                    for name in names
                ]
                report[arm] = {"hits": counts, "acc": mean(counts) / len(rows)}
            results[mode][split] = report
    assert not {x[0] for x in expected["internal"]} & {
        x[0] for x in expected["transfer"]
    }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run with assertions enabled")
    result = {"training": training(args.root)}
    if not args.train_only:
        result["routing"] = routes(args.root)
        result["compact"] = routes(args.root, True)
    for name, section in result.items():
        print(name, json.dumps(section["summary"], indent=2))
    if not args.train_only:
        if (args.root / "transfer-router.json").exists():
            result["transfer"] = transfer(args.root)
            print("transfer", result["transfer"])
        (args.root / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
