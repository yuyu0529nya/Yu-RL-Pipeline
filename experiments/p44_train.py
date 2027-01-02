"""Run GSM8K on the same six cards, keeping P4-2.1's winning system settings."""

import json
import math
import os
import sys
from pathlib import Path

from experiments.p27_task import tokenizer
from experiments.p44_task import LOG, OUT, REPORT, fields, prepare, reward
from experiments.p211_plan import adapter
from experiments.p211_queue import run
from experiments.p211_route import rate
from experiments.p421_audit import validate_config
from experiments.p421_live import locked
from experiments.p421_plan import DEVICES, FORMAL, SEEDS, command, read, seal, sha
from experiments.p421_queue import exclusive
from experiments.p421_stats import compare, native_raw, number, save, summary, telemetry

PLUGIN = "experiments/p44_data.py"


def args_for(name, seed, n, cfg):
    if name.startswith("fast_"):
        return ["bash", "experiments/p44_job.sh", str(OUT / name), str(seed), str(n)]
    assert name.startswith("verl_")
    args = command(name, cfg, seed, 24)
    args[2] = str(OUT / name)
    args[3] = str(LOG / f"{seed}.json")
    args[5] = str(n)
    return args + [
        f"{k}={Path(PLUGIN).resolve()}"
        for k in ("data.custom_cls.path", "custom_reward_function.path")
    ]


def count(row, stats):
    values = [reward(s) for s in stats]
    assert len(values) == 96
    row.update(
        correct=int(sum(values)),
        parsed=sum(s["parsed"] for s in stats),
        mixed=sum(len(set(values[i : i + 4])) > 1 for i in range(0, 96, 4)),
    )


def audit(name, seed, n, cfg, t):
    source = LOG / f"{seed}.json"
    rows = read(source)["train"]
    folder = OUT / name
    if name.startswith("verl_"):
        validate_config(folder, cfg, source, seed - 271000, n, plugin=PLUGIN)
        data = native_raw(folder, n)
        lines = (folder / "steps.txt").read_text().splitlines()
        with (folder / "scores.jsonl").open() as f:
            for j, line in enumerate(lines):
                stats = []
                for index in range(96):
                    slot, s, text = json.loads(next(f))
                    assert slot == j * 24 + index // 4
                    assert s == fields(text, rows[slot]["gold"])
                    stats.append(s)
                count(data[j], stats)
                assert math.isclose(
                    number(line, "critic/score/mean"),
                    data[j]["correct"] / 96,
                    abs_tol=1e-6,
                )
                assert math.isclose(number(line, "actor/lr"), rate(j, n), rel_tol=1e-6)
                assert round(number(line, "prompt_length/mean") * 24) == sum(
                    len(row["x"]) for row in rows[j * 24 : j * 24 + 24]
                )
    else:
        conf = read(folder / "config.json")
        assert (
            conf["seed"] == seed
            and conf["steps"] == n
            and conf["inputs"] == sha(source)
        )
        assert conf["initial"] == sha("long/adapter/adapter_model.safetensors")
        assert conf["sampler"] == "compact" and conf["order"] == list(range(n * 24))
        data = []
        with (folder / "steps.jsonl").open() as f:
            for j, line in enumerate(f):
                record = json.loads(line)
                assert (
                    record["step"] == j + 1
                    and len(record["samples"]) == 24
                    and not record["canceled"]
                )
                assert math.isfinite(record["grad"]) and record["lr"] == rate(j, n)
                tokens = 0
                stats = []
                for i, (slot, values, answers, _) in enumerate(record["samples"]):
                    assert slot == 24 * j + i and len(answers) == len(values) == 4
                    for score, ids in zip(values, answers, strict=True):
                        assert 0 < len(ids) <= 1280 and (
                            len(ids) == 1280 or ids[-1] in (151643, 151645)
                        )
                        s = fields(
                            t.decode(ids, skip_special_tokens=True), rows[slot]["gold"]
                        )
                        assert score == reward(s)
                        tokens += len(ids)
                        stats.append(s)
                row = dict(
                    step=j + 1,
                    tokens=tokens,
                    seconds=record["seconds"],
                    gen=record["gen"],
                    old="",
                    update="",
                )
                count(row, stats)
                assert len(record["routes"]) == row["mixed"]
                data.append(row)
    assert len(data) == n
    file = adapter(name, n, OUT) / "adapter_model.safetensors"
    assert file.stat().st_size > 4000000
    rec = dict(
        name=name,
        seed=seed,
        steps=data,
        checkpoint=sha(file),
        **telemetry(name, OUT, LOG),
    )
    seal(REPORT / (name + "_audit.json"), rec)
    return rec


def stats(blocks):
    combined = summary(blocks)
    mixed = sum(r["mixed"] for b in blocks for r in b["steps"])
    return dict(
        **combined,
        effective=mixed / (combined["steps"] * 24),
        effective_s=mixed / combined["loop_s"],
    )


def train(tag):
    assert tag.isidentifier() and tag.startswith("smoke")
    assert read("results/p43/report/complete.json")["steps_per_seed"] == 200
    with exclusive():
        prepare()
        cfg = locked()
        t = tokenizer()
        runner = os.environ["PYTHONPATH"]

        def arm(name, seed, n):
            argv = args_for(name, seed, n, cfg)
            seal(
                REPORT / (name + "_plan.json"),
                dict(argv=argv, seed=seed, steps=n, inputs=sha(REPORT / "inputs.json")),
            )
            try:
                if name.startswith("verl_") and cfg.packed:
                    os.environ["PYTHONPATH"] = (
                        str(Path("long/p421/fa").resolve()) + ":" + runner
                    )
                run(LOG, name, argv, DEVICES)
            finally:
                os.environ["PYTHONPATH"] = runner
            return audit(name, seed, n, cfg, t)

        for prefix in ("verl_", "fast_"):
            print(
                "P44 SMOKE", prefix, stats([arm(prefix + tag, SEEDS[0], 2)]), flush=True
            )
        jobs = {}
        for name in FORMAL:
            jobs[name] = arm(name, SEEDS["abc".index(name[-1])], 24)
            print("P44 AUDITED", name, stats([jobs[name]]), flush=True)
        data = []
        pairs = []
        for tail in ["a", "b", "c", "all"]:
            for a in ("verl", "fast"):
                blocks = [jobs[a + "_" + i] for i in ("abc" if tail == "all" else tail)]
                data.append(dict(job=a + "_" + tail, **stats(blocks)))
            pairs.append(dict(pair=tail, **compare(data[-2], data[-1])))
        save("performance", data, REPORT)
        save("pairs", pairs, REPORT)
        seal(REPORT / "trained.json", pairs[-1])


if __name__ == "__main__":
    train(sys.argv[1])
