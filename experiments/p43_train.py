"""Long, on-policy matched runs. Re-use the veRL winner, never tune on test outputs."""

import os
import sys
from pathlib import Path

from experiments.p27_task import N, tokenizer
from experiments.p211_plan import BASE
from experiments.p211_queue import run
from experiments.p421_audit import performance, training_block
from experiments.p421_live import locked
from experiments.p421_plan import DEVICES, FORMAL, SEEDS, command, read, seal, sha
from experiments.p421_plan import REPORT as PREV
from experiments.p421_queue import exclusive
from experiments.p421_search import FLASH_SHA

LOG = Path("long/p43")
OUT = Path("results/p43")
REPORT = OUT / "report"
STEPS = 200
CHECKS = tuple(range(20, STEPS + 1, 20))
TARGET = {"joint": 0.50, "call": 0.80}
MARGIN_PP = 2.0


def argv(name, config):
    assert name in FORMAL
    seed = SEEDS["abc".index(name[-1])]
    runner = command(name, config, seed, 24)
    runner[2] = str(OUT / name)
    if name.startswith("fast_"):
        runner[1] = "experiments/p43_yu.sh"
        runner[4] = str(STEPS)
    else:
        runner[5] = str(STEPS)
    return runner


def plan():
    LOG.mkdir(exist_ok=True, parents=True)
    REPORT.mkdir(exist_ok=True, parents=True)
    cfg = locked()
    spec = read(PREV / "protocol.json")
    for path, digest in spec["files"].items():
        assert sha(path) == digest, path
    if cfg.packed:
        assert sha("long/p421/fa.verified.whl") == FLASH_SHA
    held = read(BASE)[N:]
    mix = read("long/p211/mix.json")
    assert len(held) == 770 and len(mix) == 4800
    for key in ("task", "history"):
        assert {r[key] for r in mix}.isdisjoint(r[key] for r in held)
    assert len({r["task"] for r in mix}) == 23 and len({r["task"] for r in held}) == 19
    assert Path("experiments/p43_yu.sh").read_text() == Path(
        "experiments/p34_job.sh"
    ).read_text().replace("^(2|24)$", "^200$")
    for seed in SEEDS:
        order = read(f"long/p211/{seed}.order")
        assert len(order) == STEPS * 24
        assert [mix[i] for i in order] == read(f"long/p211/{seed}.json")["train"]
    protocol = dict(
        devices=DEVICES,
        steps=STEPS,
        seeds=list(SEEDS),
        checks=list(CHECKS),
        jobs=list(FORMAL),
        prompts=24,
        replies=4,
        cap=1280,
        heldout=sha(BASE),
        historical_cases=770,
        config=cfg.record(),
        winner=sha(PREV / "winner.json"),
        source=sha(PREV / "protocol.json"),
        commands={k: argv(k, cfg) for k in FORMAL},
        margin_pp=MARGIN_PP,
        target=TARGET,
        consecutive=2,
        quality="paired seeds x 19 tasks, both lower 95% bounds above -2pp at step 200",
        cost="sum of training step seconds to second successive hit, all three pairs required",
        final_cost="six GPUs from launch through process teardown, per paired job",
        inputs="23 training tasks and 19 evaluation tasks, previously inspected evaluation prefixes",
    )
    seal(REPORT / "protocol.json", protocol)
    return cfg


def train():
    chain = read("results/p423/report/complete.json")
    assert chain["framework"] == "areal" and chain["repeat_count"] == 2310
    with exclusive():
        config = plan()
        base = os.environ["PYTHONPATH"]
        t = tokenizer()
        jobs = {}
        for name in FORMAL:
            seed = SEEDS["abc".index(name[-1])]
            args = argv(name, config)
            try:
                if config.packed and name.startswith("verl_"):
                    os.environ["PYTHONPATH"] = (
                        str(Path("long/p421/fa").resolve()) + ":" + base
                    )
                run(LOG, name, args, DEVICES)
            finally:
                os.environ["PYTHONPATH"] = base
            data = training_block(name, config, seed, STEPS, t, OUT, LOG)
            seal(REPORT / (name + "_audit.json"), data)
            print("AUDITED", name, STEPS, data["wall"], flush=True)
            jobs[name] = data
        result = performance(jobs, REPORT)
        seal(REPORT / "trained.json", result)
        print("P43_PERFORMANCE", result, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["plan"]:
        print(plan())
    elif not sys.argv[1:]:
        train()
    else:
        raise SystemExit("Use plan or no arguments")
