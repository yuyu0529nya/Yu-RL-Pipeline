"""Re-score raw online generations and checkpoints before exporting portable evidence."""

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
from experiments.p27_eval import checkpoint, policies
from experiments.p27_metrics import costs, curves, intervals, signal, totals
from experiments.p27_task import (
    CAP,
    CHECKS,
    LOG,
    LR,
    OUT,
    ROOT,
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
        "actor.optim.lr": "5e-5",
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
                val("actor/lr"), LR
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
        and cfg["lr"] == LR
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


def pilots(t, bank):
    out = []
    for rank in range(6):
        for name, k, fp, rows in map(
            json.loads, (ROOT / f"pilot/{rank}.jsonl").read_text().splitlines()
        ):
            assert k == 0 and fp == sha(Path("long/adapter/adapter_model.safetensors"))
            for i, (case, s, y) in enumerate(rows):
                assert case == rank + 6 * (i // 4)
                assert (
                    fields(t.decode(y, skip_special_tokens=True), bank[case]["gold"], t)
                    == s
                )
                out.append(
                    {
                        "prompt": name,
                        "case": case,
                        "sample": i % 4,
                        "tokens": len(y),
                        **s,
                    }
                )
    assert len(out) == 768
    save(OUT / "pilot.csv", out)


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
        for f in [*inputs, "gpu.csv", "console.log"]:
            files.append({"name": name, "file": f, "sha": sha(d / f)})
    for name, rows in [
        ("steps", steps),
        ("training", jobs),
        ("windows", windows),
        ("hashes", files),
        ("snapshots", saves),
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
                arm, _, seed = name.partition("_")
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


def summarize(steps, rows):
    import csv

    from experiments.p27_diagnostics import (
        absolute_targets,
        endpoint,
        history_by_task,
        measured_costs,
        near_final,
        sampling,
    )

    groups, coverage = sampling(steps)
    with (OUT / "snapshots.csv").open() as f:
        snapshots = list(csv.DictReader(f))
    with (OUT / "cases.csv").open() as f:
        cases = list(csv.DictReader(f))
    curve, gates = curves(steps, rows)
    for name, data in [
        ("curve", curve),
        ("gates", gates),
        ("costs", costs(gates)),
        ("job_costs", measured_costs(gates, snapshots)),
        ("sampling", groups),
        ("coverage", coverage),
        ("near_final", near_final(curve)),
        ("absolute_targets", absolute_targets(curve)),
        ("endpoint", endpoint(rows, cases)),
        ("history", history_by_task(rows)),
        ("intervals", intervals(rows)),
    ]:
        save(OUT / f"{name}.csv", data)


def main():
    bank = read(LOG / "bank.json")
    t = tokenizer()
    pilots(t, bank)
    steps = training(bank, t)
    scores = evaluation(bank, t)
    summarize(steps, scores)


if __name__ == "__main__":
    main()
