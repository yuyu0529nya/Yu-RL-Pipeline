"""Read-only with respect to the training run. Only count fully audited seed pairs."""

import os

from experiments.p27_task import tokenizer
from experiments.p421_audit import training_block
from experiments.p421_plan import FORMAL, LOG, REPORT, SEEDS, Config, read, sha
from experiments.p421_stats import compare, save, summary_formal


def locked():
    obj = read(REPORT / "winner.json")
    for file, digest in obj["signatures"].items():
        assert sha(REPORT / file) == digest
    return Config(**obj["config"])


def current():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from experiments.p421_plan import seal

    cfg = locked()
    dest = REPORT / "partial"
    dest.mkdir(exist_ok=True)
    jobs = {}
    token = None
    for name in FORMAL:
        rc = LOG / f"{name}.exit"
        if not rc.exists() or not rc.read_text().strip():
            break
        assert int(rc.read_text()) == 0
        record = dest / (name + ".json")
        if record.exists():
            jobs[name] = read(record)
        else:
            if token is None:
                token = tokenizer()
            seed = SEEDS["abc".index(name[-1])]
            jobs[name] = training_block(name, cfg, seed, 24, token)
            seal(record, jobs[name])
        print(name, round(summary_formal([jobs[name]])["job_tps"], 1), flush=True)
    if jobs:
        save(
            "finished",
            [dict(job=k, **summary_formal([v])) for k, v in jobs.items()],
            dest,
        )
    paired = []
    for k in "abc":
        names = ["verl_" + k, "fast_" + k]
        if not all(n in jobs for n in names):
            continue
        row = compare(*[summary_formal([jobs[n]]) for n in names])
        paired.append(dict(seed=SEEDS["abc".index(k)], **row))
        print(k, "paired job ratio", round(row["job_ratio"], 4))
    if paired:
        save("matched", paired, dest)
    if len(jobs) == 6 and (REPORT / "complete.json").exists():
        for name, data in jobs.items():
            assert data == read(REPORT / (name + "_audit.json"))


if __name__ == "__main__":
    current()
