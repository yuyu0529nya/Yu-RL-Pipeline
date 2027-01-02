"""Fixed-shard validation, run twice from cold engines in opposite order."""

import json
import os
import subprocess
import sys

from experiments.p27_task import CAP, N, compact, digest, fields, tokenizer
from experiments.p211_plan import BASE, adapter
from experiments.p211_queue import run
from experiments.p421_plan import DEVICES, FORMAL, LOG, OUT, REPORT, read, seal, sha
from experiments.p421_queue import exclusive
from experiments.p421_stats import save


def schedule(mode):
    assert mode in ("quality", "reverse")
    return [(job, 24) for job in (FORMAL if mode == "quality" else FORMAL[::-1])]


def worker(mode, rank):
    from experiments import p29_eval, p29_plan

    assert os.environ["CUDA_VISIBLE_DEVICES"] == DEVICES.split(",")[rank]
    p29_eval.ROOT = OUT
    p29_eval.schedule = schedule
    p29_plan.checkpoint = lambda job, k: adapter(job, k, OUT)
    p29_eval.worker(mode, rank)


def launch(mode):
    target = OUT / mode
    target.mkdir(exist_ok=True)
    workers = []
    for rank, gpu in enumerate(DEVICES.split(",")):
        with (target / f"{rank}.log").open("a") as out:
            workers.append(
                subprocess.Popen(
                    [sys.executable, "-um", "experiments.p421_eval", mode, str(rank)],
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    env=dict(
                        os.environ,
                        CUDA_VISIBLE_DEVICES=gpu,
                        VLLM_PORT=str(36200 + rank * 100),
                    ),
                )
            )
    codes = [p.wait() for p in workers]
    assert not any(codes), codes
    for rank in range(6):
        assert len((target / f"{rank}.jsonl").read_text().splitlines()) == len(FORMAL)


def extract(root=OUT, logs=LOG, dest=REPORT, tasklist=schedule, jobs=FORMAL):
    bank = read(BASE)
    assert len(bank) - N == 770
    rows = []
    t = tokenizer()
    for mode in ("quality", "reverse"):
        assert (logs / f"{mode}.exit").read_text().strip() == "0"
        for rank in range(6):
            with (root / mode / f"{rank}.jsonl").open() as f:
                for expected, line in zip(tasklist(mode), f, strict=True):
                    name, k, fp, batch = json.loads(line)
                    assert (name, k) == expected
                    if name not in jobs:
                        continue
                    assert fp == sha(
                        adapter(name, k, root) / "adapter_model.safetensors"
                    )
                    assert [r[0] for r in batch] == list(range(N, len(bank)))[rank::6]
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
                        rows.append(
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
    assert len(rows) == len(jobs) * 770 * 2
    save("eval", rows, dest)
    return rows


def finish():
    from experiments.p421_audit import audit
    from experiments.p421_replay import verify

    with exclusive():
        for name in FORMAL:
            assert (LOG / f"{name}.exit").read_text().strip() == "0"
            assert (
                adapter(name, 24, OUT) / "adapter_model.safetensors"
            ).stat().st_size > 4000000
        audit()
        for mode in ("quality", "reverse"):
            run(
                LOG,
                mode,
                [
                    sys.executable,
                    "experiments/guard.py",
                    sys.executable,
                    "-um",
                    "experiments.p421_eval",
                    mode,
                    "launch",
                ],
                DEVICES,
            )
        extract()
        verdict = verify(REPORT, write=True)
        seal(REPORT / "complete.json", verdict)
        print("VERIFIED", verdict, flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        finish()
    elif sys.argv[2] == "launch":
        launch(sys.argv[1])
    else:
        worker(sys.argv[1], int(sys.argv[2]))
