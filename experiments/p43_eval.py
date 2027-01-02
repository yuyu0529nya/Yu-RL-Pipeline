"""Crossed paired endpoint bootstrap and confirmed time to a common quality target."""

import json
import os
import subprocess
import sys

from experiments.p27_task import CAP, N, compact, digest, fields, tokenizer
from experiments.p34_report import uncertainty
from experiments.p43_train import (
    CHECKS,
    LOG,
    MARGIN_PP,
    OUT,
    REPORT,
    STEPS,
    TARGET,
    plan,
)
from experiments.p211_plan import BASE, adapter
from experiments.p211_queue import run
from experiments.p421_plan import DEVICES, FORMAL, SEEDS, read, seal, sha
from experiments.p421_queue import exclusive
from experiments.p421_stats import save


def schedule(mode):
    assert mode in ("curve", "reverse")
    if mode == "reverse":
        return [(n, STEPS) for n in FORMAL[::-1]]
    return [(n, k) for k in CHECKS for n in FORMAL]


def worker(mode, rank):
    from experiments import p29_eval, p29_plan

    assert os.environ["CUDA_VISIBLE_DEVICES"] == DEVICES.split(",")[rank]
    p29_eval.ROOT = OUT
    p29_eval.schedule = schedule
    p29_plan.checkpoint = lambda job, k: adapter(job, k, OUT)
    p29_eval.worker(mode, rank)


def launch(mode):
    (OUT / mode).mkdir(exist_ok=True)
    tasks = []
    for rank, gpu in enumerate(DEVICES.split(",")):
        with (OUT / mode / f"{rank}.log").open("a") as f:
            tasks.append(
                subprocess.Popen(
                    [sys.executable, "-um", "experiments.p43_eval", mode, str(rank)],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    env=dict(
                        os.environ,
                        CUDA_VISIBLE_DEVICES=gpu,
                        VLLM_PORT=str(36200 + rank * 100),
                    ),
                )
            )
    codes = [p.wait() for p in tasks]
    assert not any(codes), codes


def extract():
    bank = read(BASE)
    t = tokenizer()
    observed = []
    for mode in ("curve", "reverse"):
        assert (LOG / f"{mode}.exit").read_text().strip() == "0"
        for rank in range(6):
            with (OUT / mode / f"{rank}.jsonl").open() as f:
                for expected, line in zip(schedule(mode), f, strict=True):
                    name, k, fp, batch = json.loads(line)
                    assert (name, k) == expected
                    assert [r[0] for r in batch] == list(range(N, len(bank)))[rank::6]
                    assert fp == sha(
                        adapter(name, k, OUT) / "adapter_model.safetensors"
                    )
                    for i, stat, ids in batch:
                        assert 0 < len(ids) <= CAP and (
                            len(ids) == CAP or ids[-1] in (151643, 151645)
                        )
                        assert (
                            fields(
                                t.decode(ids, skip_special_tokens=True),
                                bank[i]["gold"],
                                t,
                            )
                            == stat
                        )
                        observed.append(
                            dict(
                                mode=mode,
                                job=name,
                                step=k,
                                case=i,
                                task=bank[i]["task"],
                                adapter=fp,
                                sha=digest(compact(ids)),
                                tokens=len(ids),
                                call=int(stat["call"]),
                                joint=int(stat["joint"]),
                            )
                        )
    assert len(observed) == 66 * 770
    save("eval", observed, REPORT)
    return observed


def confirmed(curve):
    prev = None
    for row in curve:
        if all(row[key] >= threshold for key, threshold in TARGET.items()):
            if prev is not None and row["step"] == prev + 20:
                return row
            prev = row["step"]
        else:
            prev = None
    return None


def summarize(records, observed):
    grouped = {}
    for row in observed:
        n, k = row["job"], int(row["step"])
        assert (n, k) in schedule(row["mode"])
        assert row["adapter"] == records[n]["hashes"][f"checkpoint_{k}"]
        assert (
            0 < int(row["tokens"]) <= CAP
            and 0 <= int(row["joint"]) <= int(row["call"]) <= 1
        )
        cases = grouped.setdefault((n, k, row["mode"]), {})
        assert int(row["case"]) not in cases
        cases[int(row["case"])] = row
    curves = []
    costs = []
    end = {}
    same = 0
    cases = set(range(N, N + 770))
    for name in FORMAL:
        subset = []
        for k in CHECKS:
            obs = grouped[name, k, "curve"]
            assert set(obs) == cases
            row = dict(
                job=name,
                step=k,
                train_gpu_h=sum(s["seconds"] for s in records[name]["steps"][:k]) / 600,
                **{key: sum(int(q[key]) for q in obs.values()) / 770 for key in TARGET},
            )
            subset.append(row)
        end[name] = [obs[i] for i in sorted(cases)]
        cold = grouped[name, STEPS, "reverse"]
        assert set(cold) == cases
        same += sum(obs[i]["sha"] == cold[i]["sha"] for i in cases)
        curves.extend(subset)
        hit = confirmed(subset)
        costs.append(
            dict(
                job=name,
                confirmed_step=hit["step"] if hit else "",
                target_gpu_h=hit["train_gpu_h"] if hit else "",
                full_gpu_h=records[name]["wall"] / 600,
            )
        )
    intervals = []
    for key in TARGET:
        arms = [
            [end[arm + "_" + letter] for letter in "abc"] for arm in ("verl", "fast")
        ]
        lo, hi = uncertainty(*arms, key)
        a, b = [
            sum(int(row[key]) for data in group for row in data) / 2310
            for group in arms
        ]
        intervals.append(
            dict(metric=key, verl=a, fast=b, delta_pp=100 * (b - a), lo95=lo, hi95=hi)
        )

    def cost_ratio(key):
        if not all(r[key] for r in costs):
            return None
        a, b = [
            sum(r[key] for r in costs if r["job"].startswith(arm + "_"))
            for arm in ("verl", "fast")
        ]
        return 1 - b / a

    final = cost_ratio("full_gpu_h")
    quality = all(r["lo95"] > -MARGIN_PP for r in intervals) and same == 4620
    info = dict(
        steps_per_seed=STEPS,
        seeds=list(SEEDS),
        repeat_identical=same,
        at_target_savings=cost_ratio("target_gpu_h"),
        fixed_step_savings=final,
        final_noninferior=quality,
        final_half_budget_and_noninferior=bool(quality and final >= 0.5),
    )
    return curves, costs, intervals, info


def run_all():
    with exclusive():
        plan()
        records = {name: read(REPORT / (name + "_audit.json")) for name in FORMAL}
        for name, data in records.items():
            assert len(data["steps"]) == STEPS and data["name"] == name
        for mode in ("curve", "reverse"):
            run(
                LOG,
                mode,
                [
                    sys.executable,
                    "experiments/guard.py",
                    sys.executable,
                    "-um",
                    "experiments.p43_eval",
                    mode,
                    "launch",
                ],
                DEVICES,
            )
        curves, costs, intervals, info = summarize(records, extract())
        for key, rows in [
            ("curve", curves),
            ("targets", costs),
            ("intervals", intervals),
        ]:
            save(key, rows, REPORT)
        seal(REPORT / "complete.json", info)
        print("P43 VERIFIED", info, flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run_all()
    elif sys.argv[2] == "launch":
        launch(sys.argv[1])
    else:
        worker(sys.argv[1], int(sys.argv[2]))
