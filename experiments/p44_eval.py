"""All 1,319 GSM8K test questions, cold reverse replay and paired score counts."""

import json
import os
import subprocess
import sys
from pathlib import Path

from experiments.p27_task import compact, digest, tokenizer
from experiments.p44_task import LOG, OUT, REPORT, fields
from experiments.p211_plan import adapter
from experiments.p211_queue import run
from experiments.p421_plan import DEVICES, FORMAL, read, seal, sha
from experiments.p421_queue import exclusive
from experiments.p421_stats import save


def model(name, k):
    if name == "initial":
        assert k == 0
        return Path("long/adapter")
    return adapter(name, k, OUT)


def schedule(mode):
    assert mode in ("primary", "reverse")
    todo = [("initial", 0)] + [(n, 24) for n in FORMAL]
    return todo if mode == "primary" else todo[::-1]


def worker(mode, rank):
    from experiments import p29_eval, p29_plan

    assert os.environ["CUDA_VISIBLE_DEVICES"] == DEVICES.split(",")[rank]

    def test_rows(path):
        assert path == Path("long/p28/bank.json")
        return read(LOG / "test.json")

    # Retain vLLM, fixed sharding and sampling parameters of the shared evaluator.
    p29_eval.read = test_rows
    p29_eval.N = 0
    p29_eval.ROOT = OUT

    def scored(text, gold, tokenizer):
        result = fields(text, gold)
        return dict(**result, joint=result["correct"])

    p29_eval.fields = scored
    p29_eval.schedule = schedule
    p29_plan.checkpoint = model
    p29_eval.worker(mode, rank)


def launch(mode):
    (OUT / mode).mkdir(exist_ok=True)
    tasks = []
    for rank, gpu in enumerate(DEVICES.split(",")):
        with (OUT / mode / f"{rank}.log").open("a") as f:
            tasks.append(
                subprocess.Popen(
                    [sys.executable, "-um", "experiments.p44_eval", mode, str(rank)],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    env=dict(
                        os.environ,
                        CUDA_VISIBLE_DEVICES=gpu,
                        VLLM_PORT=str(36200 + 100 * rank),
                    ),
                )
            )
    codes = [t.wait() for t in tasks]
    assert not any(codes), codes


def extract():
    rows = []
    test = read(LOG / "test.json")
    t = tokenizer()
    assert (
        len(test) == 1319
        and sha(LOG / "test.json") == read(REPORT / "inputs.json")["inputs"]["test"]
    )
    for mode in ("primary", "reverse"):
        for rank in range(6):
            with (OUT / mode / f"{rank}.jsonl").open() as f:
                for expected, line in zip(schedule(mode), f, strict=True):
                    job, k, fp, batch = json.loads(line)
                    assert (job, k) == expected and fp == sha(
                        model(job, k) / "adapter_model.safetensors"
                    )
                    assert [r[0] for r in batch] == list(range(1319))[rank::6]
                    for i, s, ids in batch:
                        assert 0 < len(ids) <= 1280 and (
                            len(ids) == 1280 or ids[-1] in (151643, 151645)
                        )
                        obs = fields(
                            t.decode(ids, skip_special_tokens=True), test[i]["gold"]
                        )
                        assert obs == {key: s[key] for key in ("correct", "parsed")}
                        rows.append(
                            dict(
                                mode=mode,
                                job=job,
                                case=i,
                                sha=digest(compact(ids)),
                                tokens=len(ids),
                                **obs,
                            )
                        )
    assert len(rows) == 1319 * 14
    save("eval", rows, REPORT)
    return rows


def summarize(rows):
    positions = {(r["mode"], r["job"], int(r["case"])): r for r in rows}
    assert len(rows) == len(positions) == 1319 * 14
    data = []
    identical = 0

    def get(job, i):
        return positions["primary", job, i]

    for job, _ in schedule("primary"):
        vals = [get(job, j) for j in range(1319)]
        identical += sum(
            r["sha"] == positions["reverse", job, j]["sha"] for j, r in enumerate(vals)
        )
        for r in vals:
            assert 0 <= int(r["correct"]) <= int(r["parsed"]) <= 1
        data.append(
            dict(
                job=job,
                count=len(vals),
                correct=sum(int(r["correct"]) for r in vals),
                parsed=sum(int(r["parsed"]) for r in vals),
                mean_len=sum(int(r["tokens"]) for r in vals) / len(vals),
            )
        )
    pairs = []
    for letter in "abc":
        obs = [
            (
                int(get("verl_" + letter, i)["correct"]),
                int(get("fast_" + letter, i)["correct"]),
            )
            for i in range(1319)
        ]
        pairs.append(
            dict(
                seed=letter,
                improved=obs.count((0, 1)),
                regressed=obs.count((1, 0)),
                delta_pp=100 * (obs.count((0, 1)) - obs.count((1, 0))) / len(obs),
            )
        )
    return data, pairs, identical


def run_all():
    with exclusive():
        perf = read(REPORT / "trained.json")
        assert perf["pair"] == "all"
        for mode in ("primary", "reverse"):
            run(
                LOG,
                mode,
                [
                    sys.executable,
                    "experiments/guard.py",
                    sys.executable,
                    "-um",
                    "experiments.p44_eval",
                    mode,
                    "launch",
                ],
                DEVICES,
            )
        results, pairs, same = summarize(extract())
        save("quality", results, REPORT)
        save("differences", pairs, REPORT)
        seal(
            REPORT / "complete.json",
            dict(
                performance=perf,
                repeat_identical=same,
                repeat_count=7 * 1319,
                paired_delta_pp=sum(r["delta_pp"] for r in pairs) / 3,
            ),
        )
        print("P44 VERIFIED", read(REPORT / "complete.json"), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run_all()
    elif sys.argv[2] == "launch":
        launch(sys.argv[1])
    else:
        worker(sys.argv[1], int(sys.argv[2]))
