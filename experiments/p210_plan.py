"""Lock the matched two-arm study and verify portable inputs before any GPU work."""

import csv
import os
from pathlib import Path

from experiments import p29_plan
from experiments.p23_plan import freeze, sha
from experiments.p25_plan import check_codes
from experiments.p26_plan import JOBS, version
from experiments.p27_task import GPUS, SEEDS, STEPS, WIDTH, N, read
from experiments.p210_data import BASE, LOG, OUT, PREV, ROOT, turns
from experiments.p210_replay import replay
from experiments.r2_inputs import make

EVALS = ("primary", "primary_cold", "primary_stress", "curve")


def evaluations(mode):
    assert mode in EVALS
    return p29_plan.evaluations(mode)


def checkpoint(name, k):
    if name == "initial":
        assert k == 0
        return Path("long/adapter")
    assert name in {f"{a}_{s}" for a, s in JOBS} and k in range(20, STEPS + 1, 20)
    return (
        ROOT
        / name
        / (
            f"global_step_{k}/actor/lora_adapter"
            if name.startswith("verl_")
            else f"v{k}"
        )
    )


def rows(key, folder=OUT):
    with (folder / f"{key}.csv").open() as f:
        return list(csv.DictReader(f))


def verify_inputs():
    assert __debug__
    info = read(OUT / "inputs.json")
    prev = read(PREV / "protocol.json")
    assert info["p29"] == sha(PREV / "protocol.json")
    assert info["calibration_steps"] == sha(PREV / "steps.csv")
    check_codes(info["scripts"])
    for k, v in info["indexes"].items():
        assert sha(OUT / k) == v, k
    for k in ("cases.csv", "stress_cases.csv"):
        assert info["indexes"][k] == prev["indexes"][k]
    assert sha(PREV / "mix.csv") == prev["indexes"]["mix.csv"]
    assert info["inputs"][str(BASE)] == prev["inputs"][str(BASE)]
    for f in ["stress.json", *[f"{s}.order" for s in SEEDS]]:
        assert info["inputs"][str(LOG / f)] == prev["inputs"][f"long/p29/{f}"]
    mix = rows("mix")
    cases = rows("cases")
    modified = {int(t["case"]): t for t in rows("stress_cases")}
    assert len(cases) == 962 and len(modified) == 748
    train = {r["task"] for r in cases[:N]}
    assert len(train) == 23 and not train & {r["task"] for r in cases[N:]}
    forbidden = {r["history"] for r in cases[N:] + list(modified.values())}
    old = rows("mix", PREV)
    table = replay(old, rows("steps", PREV), mix)
    assert [{k: str(v) for k, v in r.items()} for r in table] == rows("replay")
    assert len(mix) == len(old) == 4800
    for j, (z, b) in enumerate(zip(mix, old)):
        assert (
            z["task"] in train
            and z["history"] not in forbidden
            and z["source_history"] not in forbidden
        )
        assert (
            int(z["case"]) == j % N
            and int(z["epoch"]) == 1 + j // N
            and 0 < int(z["length"]) <= WIDTH
        )
        assert z["old_history"] == b["history"] and z["old_turns"] == b["turns"]
        if z["mode"] == "project_long":
            assert int(z["turns"]) >= 4 and int(z["source_length"]) > WIDTH
            assert int(z["previous_visits"]) > 0 and int(b["turns"]) == 2
        elif z["mode"] == "project_short":
            assert z["source_history"] == b["history"] and z["history"] != b["history"]
            assert all(z[f] == b[f] for f in ("task", "tool", "turns"))
        else:
            assert all(z[f] == b[f] for f in b)
    for j in range(0, len(mix), N):
        block = mix[j : j + N]
        assert len({r["history"] for r in block}) == N
        n = sum(r["mode"] == "project_long" for r in block)
        assert n <= 10
        controls = sorted(r["turns"] for r in block if r["mode"] == "project_short")
        assert controls == ["2"] * n + ["3"] * n
    return cases, mix, modified


def verify_raw():
    _, index, _ = verify_inputs()
    inputs = read(OUT / "inputs.json")["inputs"]
    assert all(sha(Path(p)) == h for p, h in inputs.items())
    mix = read(LOG / "mix.json")
    assert len(mix) == len(index)
    forbidden = {tuple(r["x"]) for r in read(BASE)[N:] + read(LOG / "stress.json")}
    for r, z in zip(mix, index):
        assert (
            tuple(r["x"]) not in forbidden
            and 151643 not in r["x"]
            and r["split"] == "train"
        )
        assert (
            r["task"],
            r["history"],
            turns(r),
            len(r["x"]),
            r["gold"]["call"]["name"],
        ) == (z["task"], z["history"], int(z["turns"]), int(z["length"]), z["tool"])
    for seed in SEEDS:
        order = read(LOG / f"{seed}.order")
        assert order == [j // N * N + i for j, i in enumerate(make(STEPS, seed))]
        assert read(LOG / f"{seed}.json")["train"] == [mix[i] for i in order]


def protocol():
    old = read(PREV / "protocol.json")
    scripts = old["scripts"].copy()
    check_codes(scripts)
    for key in (
        "p29_training.py",
        "p29_train_signal.py",
        "p29_export.py",
        "p29_breakdown.py",
        "p29_verify.py",
        "p29_queue.py",
        "p28_counts.py",
        "r2_inputs.py",
        "r2_jobs.py",
        "r2_stats.py",
        "p210_data.py",
        "p210_plan.py",
        "p210_replay.py",
        "p210_run.py",
        "p210_job.sh",
        "p210_training.py",
        "p210_metrics.py",
        "p210_source.py",
        "p210_verify.py",
        "p210_report.py",
        "p210_queue.py",
        "p210_run.sh",
    ):
        scripts[key] = sha(Path("experiments") / key)
    return {
        **{
            k: old[k]
            for k in (
                "primary",
                "quality",
                "cost",
                "determinism",
                "model",
                "gpus",
                "steps",
                "seeds",
                "width",
                "cap",
                "margin_pp",
                "target",
                "draws",
                "verl",
                "adapter",
            )
        },
        "jobs": list(map(list, JOBS)),
        "evals": {k: list(map(list, evaluations(k))) for k in EVALS},
        "conditions": {k: old["conditions"][k] for k in ("verl", "yu")},
        "data": "P29 train only. Replace up to 10 repeated two-USER slots per epoch with 4+ real USER histories under tool projection when both P29 seed 271000 jobs earned four perfect rewards. Apply the same projection to matched numbers of 2- and 3-USER histories. Shared schedule, no additional rollouts, no reward change.",
        "secondary": "Compare natural 4+ counts and 748 split pairs, flat all-wrong and mixed-count groups by count and by last 40 steps. Compare with P29 descriptively. Do not pool cold replays or P29 outcomes.",
        "inputs_sha": sha(OUT / "inputs.json"),
        "scripts": scripts,
    }


def lock():
    verify_raw()
    p = protocol()
    assert (
        os.environ["CUDA_VISIBLE_DEVICES"] == GPUS
        and Path(os.environ["MODEL"]).name == p["model"]
    )
    assert (
        version() == p["verl"]
        and sha(checkpoint("initial", 0) / "adapter_model.safetensors") == p["adapter"]
    )
    freeze(OUT / "protocol.json", p)


if __name__ == "__main__":
    lock()
