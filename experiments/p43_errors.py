"""Post-training diagnostics on P4-3 endpoints. Never used for checkpoint selection."""

import json
from collections import Counter

from experiments.p27_diagnostics import evidence_error
from experiments.p27_task import N, compact, digest, fields, tokenizer
from experiments.p28_counts import predicted
from experiments.p43_eval import schedule
from experiments.p43_train import LOG, OUT, REPORT, STEPS
from experiments.p211_plan import BASE
from experiments.p421_plan import FORMAL, read, seal, sha
from experiments.p421_replay import load_csv
from experiments.p421_stats import save


def extract():
    """Decode on the experiment host and export only scores, counts and hashes."""
    assert sha(BASE) == read(REPORT / "protocol.json")["heldout"]
    bank, t = read(BASE), tokenizer()
    results = []
    timing = {}
    for mode in ("curve", "reverse"):
        assert (LOG / f"{mode}.exit").read_text().strip() == "0"
        start, end = [int((LOG / f"{mode}.{k}").read_text()) for k in ("start", "end")]
        timing[mode] = dict(
            seconds=end - start,
            shards=[sha(OUT / mode / f"{i}.jsonl") for i in range(6)],
        )
    for rank in range(6):
        with (OUT / "curve" / f"{rank}.jsonl").open() as f:
            for (job, step), line in zip(schedule("curve"), f, strict=True):
                if step != STEPS:
                    continue
                name, k, fp, batch = json.loads(line)
                assert (job, step) == (name, k)
                assert (
                    fp
                    == read(REPORT / f"{job}_audit.json")["hashes"][f"checkpoint_{k}"]
                )
                assert [r[0] for r in batch] == list(range(N, N + 770))[rank::6]
                for i, stat, ids in batch:
                    gold = bank[i]["gold"]
                    text = t.decode(ids, skip_special_tokens=True)
                    assert fields(text, gold, t) == stat
                    results.append(
                        dict(
                            job=job,
                            case=i,
                            sha=digest(compact(ids)),
                            turns=gold["evidence"]["user_turns"],
                            prediction=predicted(text, gold["evidence"]),
                            history=evidence_error(text, gold["evidence"]),
                            tool=stat["tool"],
                            long=stat["long"],
                            sections=stat["sections"],
                        )
                    )
    assert len(results) == 4620
    seal(REPORT / "eval_timing.json", timing)
    save("endpoint", results, REPORT)


def diagnostics(observed):
    ref = {
        (r["job"], r["case"]): r
        for r in observed
        if int(r["step"]) == STEPS and r["mode"] == "curve"
    }
    assert len(ref) == 4620
    labels = {}
    measures = {arm: Counter() for arm in ("verl", "fast")}
    for row in load_csv(REPORT, "endpoint"):
        r = ref.pop((row["job"], row["case"]))
        assert row["sha"] == r["sha"] and row["job"] in FORMAL
        assert labels.setdefault(row["case"], row["turns"]) == row["turns"]
        hit, joint = int(r["call"]), int(r["joint"])
        tool, long, sections = (int(row[k]) for k in ("tool", "long", "sections"))
        assert hit <= tool <= 1 and long in (0, 1) and sections in (0, 1)
        history = row["history"]
        assert history in ("ok", "turns", "calls", "both", "invalid")
        count_ok = row["prediction"] == row["turns"]
        assert count_ok == (history in ("ok", "calls"))
        assert joint == hit * (history == "ok") * long * sections
        c = measures[row["job"].split("_")[0]]
        c["tool_miss"] += 1 - tool
        c["arguments_miss"] += tool - hit
        c["history_miss_after_hit"] += hit * (history != "ok")
        c["format_miss_after_hit_and_history"] += (
            hit * (history == "ok") * (1 - long * sections)
        )
        c["joint"] += joint
        c["history_" + history] += 1
        c["count_correct"] += count_ok
        if int(row["turns"]) == 1:
            c["single_count"] += 1
            c["single_correct"] += count_ok
    assert not ref and len(labels) == 770
    timing = read(REPORT / "eval_timing.json")
    assert set(timing) == {"curve", "reverse"}
    for v in timing.values():
        assert len(v["shards"]) == 6 and v["seconds"] > 0
    return dict(
        endpoint=measures, eval_gpu_h=sum(v["seconds"] for v in timing.values()) / 600
    )


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--extract"]:
        extract()
    print(json.dumps(diagnostics(load_csv(REPORT, "eval"))))
