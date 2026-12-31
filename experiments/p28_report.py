"""Re-score raw online generations and checkpoints before exporting portable evidence."""

import csv
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from experiments.p23_plan import sha
from experiments.p25_plan import check_codes
from experiments.p26_plan import JOBS, version
from experiments.p26_report import monitor
from experiments.p27_diagnostics import evidence_error
from experiments.p27_metrics import signal, totals
from experiments.p27_task import (
    CAP,
    CHECKS,
    GPUS,
    STEPS,
    WIDTH,
    N,
    compact,
    digest,
    fields,
    read,
    reward,
    tokenizer,
)
from experiments.p28_data import LOG, OUT, ROOT
from experiments.p28_metrics import cost, curves, paired, user_counts, verdict
from experiments.p28_plan import MIN, PEAK, checkpoint, policies, rate
from experiments.r2_stats import save


def native(d, seed, order, bank, t):
    overrides = {}
    for line in (d / "overrides.yaml").read_text().splitlines():
        k, _, v = line.removeprefix("- ").lstrip("+").partition("=")
        overrides[k] = v
    cfg = {
        "trainer.total_training_steps": STEPS,
        "trainer.save_freq": 20,
        "trainer.n_gpus_per_node": 6,
        "trainer.balance_batch": "false",
        "trainer.resume_mode": "disable",
        "algorithm.adv_estimator": "grpo",
        "data.train_batch_size": 24,
        "data.shuffle": "false",
        "data.max_prompt_length": WIDTH,
        "data.max_response_length": CAP,
        "data.train_files": str((LOG / f"{seed}.json").resolve()),
        "custom_reward_function.path": str(Path("experiments/p27_data.py").resolve()),
    }
    pref = "actor_rollout_ref."
    for k, v in {
        "model.path": os.environ["MODEL"],
        "model.lora_rank": 8,
        "model.lora_alpha": 16,
        "model.lora_adapter_path": str(Path("long/adapter").resolve()),
        "actor.loss_agg_mode": "seq-mean-token-mean",
        "actor.optim.lr": "8e-5",
        "actor.optim.lr_scheduler_type": "cosine",
        "actor.optim.min_lr_ratio": 0.25,
        "actor.optim.weight_decay": 0,
        "actor.fsdp_config.fsdp_size": 3,
        "actor.ppo_micro_batch_size_per_gpu": 4,
        "rollout.n": 4,
        "rollout.tensor_model_parallel_size": 1,
        "rollout.temperature": 1.0,
        "rollout.enforce_eager": "false",
        "rollout.ignore_eos": "false",
        "rollout.gpu_memory_utilization": 0.42,
    }.items():
        cfg[pref + k] = v
    for k, v in cfg.items():
        assert overrides[k] == str(v), (k, v, overrides[k])
    assert pref + "model.external_lib" not in overrides
    assert int(overrides.get(pref + "rollout.seed", 0)) == seed - 271000
    assert read(LOG / f"{seed}.json")["train"] == [bank[i] for i in order]
    with (d / "scores.jsonl").open() as stream:
        for j, line in enumerate((d / "steps.txt").read_text().splitlines()):

            def val(k, line=line):
                return float(
                    re.search(re.escape(k) + r":(?:np.float64\()?([0-9.eE+-]+)", line)[
                        1
                    ]
                )

            assert val("training/global_step") == j + 1 and math.isclose(
                val("actor/lr"), rate(j)
            )
            stats = []
            for i in range(96):
                slot, f, text = json.loads(next(stream))
                assert slot == j * 24 + i // 4
                a = fields(text, bank[order[slot]]["gold"], t)
                assert a == f
                stats.append(a)
            assert math.isclose(
                sum(reward(a) for a in stats) / 96,
                val("critic/score/mean"),
                abs_tol=1e-6,
            )
            assert sum(len(bank[i]["x"]) for i in order[j * 24 : j * 24 + 24]) == round(
                val("prompt_length/mean") * 24
            )
            yield {
                "step": j + 1,
                "lr": val("actor/lr"),
                "seconds": val("timing_s/step"),
                "gen": val("timing_s/gen"),
                "tokens": round(val("response_length/mean") * 96),
                "capped": round(val("response_length/clip_ratio") * 96),
                "old": val("timing_s/old_log_prob"),
                "update": val("timing_s/update_actor"),
                "tail": "",
                "grad": val("actor/grad_norm"),
                "splits": 0,
                **signal(stats),
            }
        assert next(stream, None) is None


def yu(d, seed, order, bank, t):
    cfg = read(d / "config.json")
    assert (
        cfg["order"] == order
        and cfg["steps"] == STEPS
        and cfg["world"] == 6
        and cfg["seed"] == seed
        and cfg["engine_seed"] == seed - 271000
    )
    assert (
        cfg["gpu_fraction"] == 0.42
        and cfg["response_limit"] == CAP
        and cfg["width"] == WIDTH
        and cfg["lr"] == PEAK
        and cfg["minimum"] == MIN
        and cfg["schedule"] == "cosine"
        and cfg["engine_rng"]
        and not cfg["single_split"]
        and cfg["shrink"] == "vllm"
        and cfg["hf_checkpoint"] == os.environ["MODEL"]
    )
    assert cfg["inputs"] == sha(LOG / "bank.json") and cfg["initial"] == sha(
        Path("long/adapter/adapter_model.safetensors")
    )
    for state in ["start", "end"]:
        links = read(d / f"shared_{state}.json")
        assert len(links) == 6 and all(
            r["views"] == 84 and r["extra_views"] == 114 for r in links
        )
    with (d / "steps.jsonl").open() as stream:
        for j, line in enumerate(stream):
            r = json.loads(line)
            assert math.isclose(r["lr"], rate(j))
            assert r["step"] == j + 1 and len(r["samples"]) == 24 and not r["canceled"]
            mixed = []
            stats = []
            sizes = []
            for i, (idx, h, ys, stamp) in enumerate(r["samples"]):
                assert (
                    idx == order[24 * j + i]
                    and len(h) == len(ys) == 4
                    and stamp <= r["gen"]
                )
                for a, y in zip(h, ys, strict=True):
                    assert 0 < len(y) <= CAP and (
                        len(y) == CAP or y[-1] in (151643, 151645)
                    )
                    s = fields(
                        t.decode(y, skip_special_tokens=True), bank[idx]["gold"], t
                    )
                    assert reward(s) == a
                    stats.append(s)
                    sizes.append(len(y))
                if len(set(h)) > 1:
                    mixed.append(i)
            assert sorted(i for i, _ in r["routes"]) == mixed
            assert sum(b[2] for b in r["backwards"]) == len(mixed)
            assert math.isclose(
                r["seconds"], sum(r[k] for k in ("gen", "tail", "reduce", "publish"))
            )
            yield {
                "step": j + 1,
                "seconds": r["seconds"],
                "lr": r["lr"],
                "gen": r["gen"],
                "tokens": sum(sizes),
                "capped": sizes.count(CAP),
                "old": "",
                "update": "",
                "tail": r["tail"],
                "grad": r["grad"],
                "splits": len(r["splits"]),
                **signal(stats),
            }


def training(bank, t):
    p = read(OUT / "protocol.json")
    check_codes(p["scripts"])
    assert p["verl"] == version() and all(
        sha(LOG / k) == v for k, v in p["inputs"].items()
    )
    jobs = []
    steps = []
    windows = []
    files = []
    saves = []
    streams = []
    for arm, seed in JOBS:
        name = f"{arm}_{seed}"
        d = ROOT / name
        assert (LOG / f"{name}.exit").read_text().strip() == "0"
        order = read(LOG / f"{seed}.order")
        key = {"arm": arm, "seed": seed}
        block = [
            {**key, **s}
            for s in (native if arm == "verl" else yu)(d, seed, order, bank, t)
        ]
        assert len(block) == STEPS
        for s in block:
            assert 0 <= s["grad"] < math.inf and 0 < s["gen"] <= s["seconds"]
        steps.extend(block)
        mon = monitor(d)
        stats = totals(block)
        jobs.append(
            {**key, **stats, **mon, "job_tok_s": stats["tokens"] / mon["monitor_s"]}
        )
        print(name, stats["tok_s"], stats["effective"], stats["joint"], flush=True)
        for j in range(0, STEPS, 20):
            windows.append({**key, "end": j + 20, **totals(block[j : j + 20])})
        start = (
            datetime.fromisoformat(mon["first"])
            .replace(tzinfo=timezone.utc)
            .timestamp()
        )
        for k in CHECKS:
            path = checkpoint(name, k) / "adapter_model.safetensors"
            saves.append(
                {
                    **key,
                    "step": k,
                    "adapter": sha(path),
                    "job_h_at_save": (path.stat().st_mtime - start) / 600,
                }
            )
        inputs = (
            ["scores.jsonl", "overrides.yaml", "steps.txt"]
            if arm == "verl"
            else ["config.json", "steps.jsonl", "shared_end.json"]
        )
        if arm == "yu":
            for gpu in GPUS.split(","):
                f = f"draws_{gpu}.jsonl"
                inputs.append(f)
                stream = [json.loads(l) for l in (d / f).read_text().splitlines()]
                assert len(stream) == STEPS
                for i, (step, before, after) in enumerate(stream):
                    assert step == i + 1 and before != after
                    assert not i or before == stream[i - 1][2]
                    assert int.from_bytes(bytes(before[:8]), "little") == seed - 271000
                    streams.append(
                        {
                            "seed": seed,
                            "gpu": gpu,
                            "step": step,
                            "start": int.from_bytes(bytes(before[8:]), "little"),
                            "end": int.from_bytes(bytes(after[8:]), "little"),
                        }
                    )
        for f in [*inputs, "gpu.csv", "console.log"]:
            files.append({"name": name, "file": f, "sha": sha(d / f)})
    for name, rows in [
        ("steps", steps),
        ("training", jobs),
        ("windows", windows),
        ("hashes", files),
        ("snapshots", saves),
        ("streams", streams),
    ]:
        save(OUT / f"{name}.csv", rows)
    save(
        OUT / "pooled.csv",
        [
            {"arm": a, **totals([s for s in steps if s["arm"] == a])}
            for a in ("verl", "yu")
        ],
    )
    return steps


def evaluation(bank, t):
    from safetensors.torch import load_file

    table = []
    initial = load_file("long/adapter/adapter_model.safetensors")
    states = {}
    for name, k in policies():
        f = checkpoint(name, k) / "adapter_model.safetensors"
        state = load_file(f)
        assert state.keys() == initial.keys()
        if name.startswith("prior_"):
            assert sha(f) == read(OUT / "protocol.json")["prior"][name + "_" + str(k)]
        delta = math.sqrt(
            sum(
                float((state[key].double() - v.double()).square().sum())
                for key, v in initial.items()
            )
        )
        assert math.isfinite(delta) and (delta == 0) == (k == 0)
        states[name, k] = {"name": name, "step": k, "adapter": sha(f), "delta": delta}
    save(OUT / "checkpoints.csv", list(states.values()))
    for rank in range(6):
        with (ROOT / "heldout" / f"{rank}.jsonl").open() as f:
            for (key, step), line in zip(policies(), f, strict=True):
                name, k, fp, rows = json.loads(line)
                assert (name, k) == (key, step) and fp == states[name, k]["adapter"]
                assert [v[0] for v in rows] == list(range(N, len(bank)))[rank::6]
                arm, _, seed = name.removeprefix("prior_").partition("_")
                version = (
                    "initial"
                    if not k
                    else "p27"
                    if name.startswith("prior_")
                    else "p28"
                )
                for i, s, y in rows:
                    assert 0 < len(y) <= CAP and (
                        len(y) == CAP or y[-1] in (151643, 151645)
                    )
                    text = t.decode(y, skip_special_tokens=True)
                    assert fields(text, bank[i]["gold"], t) == s
                    error = evidence_error(text, bank[i]["gold"]["evidence"])
                    assert (error == "ok") == bool(s["facts"])
                    table.append(
                        {
                            "version": version,
                            "split": "old" if i < 437 else "new",
                            "arm": arm,
                            "seed": int(seed or 0),
                            "step": k,
                            "case": i,
                            "task": bank[i]["task"],
                            "tokens": len(y),
                            "history_check": error,
                            **s,
                            "sha": digest(compact(y)),
                        }
                    )
    save(OUT / "eval.csv", table)
    return table


def summarize(steps, evals):
    with (OUT / "training.csv").open() as f:
        jobs = list(csv.DictReader(f))
    summary, blocks = paired(evals)
    hours = cost(jobs)
    for key, records in [
        ("curve", curves(evals, steps)),
        ("intervals", summary),
        ("paired_tasks", blocks),
        ("cost", hours),
        ("history", user_counts(evals)),
    ]:
        save(OUT / f"{key}.csv", records)
    decision = verdict(summary, hours)
    (OUT / "verdict.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(decision)


def main():
    import sys

    from experiments.p28_bias import first_batch, probes

    def load(name):
        with (OUT / f"{name}.csv").open() as f:
            return list(csv.DictReader(f))

    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    assert mode in {"all", "train", "eval", "probe", "summary"}
    if mode != "summary":
        t = tokenizer()
        bank = read(LOG / "bank.json")
        if mode in ("probe", "all"):
            probes(t)
        if mode in ("train", "all"):
            training(bank, t)
            first_batch(t)
        if mode in ("eval", "all"):
            evaluation(bank, t)
    if mode in {"summary", "eval", "all"}:
        summarize(load("steps"), load("eval"))


if __name__ == "__main__":
    main()
