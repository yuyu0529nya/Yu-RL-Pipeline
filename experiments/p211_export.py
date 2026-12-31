"""CPU-only audit of raw P2-11 and P3-1. Export anonymous scores and hashes."""

import csv
import json
import math
import os
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from experiments.p23_plan import sha
from experiments.p27_diagnostics import evidence_error
from experiments.p27_task import CAP, N, compact, digest, fields, read, tokenizer
from experiments.p28_counts import predicted
from experiments.p29_training import check_values, native_steps, stream_rows, yu_steps
from experiments.p31_devices import mapping
from experiments.p210_training import count_signal
from experiments.p211_plan import (
    BASE,
    EVALS,
    JOBS,
    LOG,
    OUT,
    ROOT,
    adapter,
    check,
    schedule,
)
from experiments.p211_queue import SCALE, SCALING, SLOG
from experiments.p211_route import rate
from experiments.p211_sampler import verify
from experiments.r2_stats import save


def monitor(path, ids):
    with (path / "gpu.csv").open() as f:
        data = [r for r in csv.reader(f) if len(r) == 5]
    assert {int(r[1]) for r in data} == set(ids)
    first, last = [
        datetime.strptime(r[0], "%Y/%m/%d %H:%M:%S.%f") for r in (data[0], data[-1])
    ]
    return {
        "first": first.isoformat(),
        "last": last.isoformat(),
        "monitor_s": (last - first).total_seconds(),
        "peak_gib": max(int(r[3]) for r in data) / 1024,
        "job_busy": statistics.mean(int(r[2]) for r in data),
    }


def settings(path, a, s, n, w, order, ids):
    if a == "verl":
        overrides = {}
        for line in (path / "overrides.yaml").read_text().splitlines():
            k, _, v = line.removeprefix("- ").lstrip("+").partition("=")
            overrides[k] = v
        expected = {
            "trainer.total_training_steps": n,
            "trainer.n_gpus_per_node": w,
            "trainer.save_freq": 20,
            "trainer.balance_batch": "false",
            "trainer.resume_mode": "disable",
            "algorithm.adv_estimator": "grpo",
            "data.train_batch_size": 24,
            "data.shuffle": "false",
            "data.max_prompt_length": 1536,
            "data.max_response_length": 1280,
            "data.train_files": str((LOG / f"{s}.json").resolve()),
            "custom_reward_function.path": str(
                Path("experiments/p27_data.py").resolve()
            ),
            "data.custom_cls.path": str(Path("experiments/p27_data.py").resolve()),
        }
        for k, v in {
            "model.path": os.environ["MODEL"],
            "model.lora_rank": 8,
            "model.lora_alpha": 16,
            "model.lora_adapter_path": str(Path("long/adapter").resolve()),
            "actor.loss_agg_mode": "seq-mean-token-mean",
            "actor.optim.lr": "8e-5",
            "actor.optim.lr_scheduler_type": "cosine",
            "actor.optim.min_lr_ratio": 0.25,
            "actor.fsdp_config.fsdp_size": w // 2 if w in (6, 8) else w,
            "actor.ppo_micro_batch_size_per_gpu": 4,
            "actor.ppo_mini_batch_size": 24,
            "rollout.name": "vllm",
            "rollout.n": 4,
            "rollout.temperature": 1.0,
            "rollout.tensor_model_parallel_size": 1,
            "rollout.gpu_memory_utilization": 0.42,
            "rollout.ignore_eos": "false",
            "rollout.enforce_eager": "false",
            "rollout.enable_chunked_prefill": "true",
            "rollout.enable_prefix_caching": "true",
        }.items():
            expected["actor_rollout_ref." + k] = v
        check_values(overrides, {k: str(v) for k, v in expected.items()})
        assert int(overrides.get("actor_rollout_ref.rollout.seed", 0)) == s - 271000
        return ["overrides.yaml", "steps.txt", "scores.jsonl"]
    check_values(
        read(path / "config.json"),
        {
            "world": w,
            "arm": a,
            "order": order,
            "backend": "p211",
            "steps": n,
            "seed": s,
            "engine_seed": s - 271000,
            "width": 1536,
            "response_limit": 1280,
            "ordered": True,
            "drain_first": True,
            "cancel_uniform": False,
            "share_mlp": True,
            "gpu_fraction": 0.42,
            "hf_checkpoint": os.environ["MODEL"],
            "inputs": sha(LOG / "mix.json"),
            "initial": sha(Path("long/adapter/adapter_model.safetensors")),
            "lr": 8e-5,
            "minimum": 0.25,
            "schedule": "cosine",
            "sampler": "stratified" if a == "yu" else "compact",
        },
    )
    files = ["config.json", "steps.jsonl", "shared_start.json", "shared_end.json"]
    for state in ("start", "end"):
        links = read(path / f"shared_{state}.json")
        assert len(links) == w and all(
            z["views"] == 84 and z["extra_views"] == 114 for z in links
        )
    for i in ids:
        cfg = read(path / f"sampler_{i}.json")
        assert cfg["arm"] == a and cfg["calls"] > 0 and cfg["mode"] == "fast"
        assert cfg["module"] == (
            "experiments.p211_sampler" if a == "yu" else "experiments.p28_sample"
        )
        with (path / f"draws_{i}.jsonl").open() as f:
            assert len(list(stream_rows(f, s))) == n
        files += [f"draws_{i}.jsonl", f"sampler_{i}.json"]
        if a == "yu":
            files.append(f"strata_{i}.jsonl")
    return files


def traces(path, ids, s, n):
    # Ray indices need not equal the ordinal of the physical device.
    by_start = {}
    for g in ids:
        with (path / f"strata_{g}.jsonl").open() as f:
            data = [json.loads(l) for l in f]
        assert len(data) == n
        for r in data:
            k = (r["step"], r["indices"][0])
            assert k not in by_start
            by_start[k] = r
    width = 24 // len(ids)
    with (path / "steps.jsonl").open() as f:
        for j, l in enumerate(f):
            ex = json.loads(l)["samples"]
            total = Counter()
            for i in range(0, 24, width):
                idx = [r[0] for r in ex[i : i + width]]
                b = by_start.pop((j + 1, idx[0]))
                verify(b, [r[2] for r in ex[i : i + width]], s - 271000, j, idx)
                total.update(
                    {
                        k: b[k]
                        for k in (
                            "requests",
                            "applied",
                            "full_groups",
                            "digits",
                            "changed",
                        )
                    }
                )
            assert total["requests"] == 96
            yield dict(step=j + 1, **total)
    assert not by_start


def audit(path, a, s, n, w, t, src):
    order = read(LOG / f"{s}.order")[: 24 * n]
    batch = [src[i] for i in order]
    ids = mapping(w) if n == 24 else tuple(range(w))
    files = ["gpu.csv", "console.log", *settings(path, a, s, n, w, order, ids)]
    preds = []

    def score(step, slot, text):
        gold = batch[step * 24 + slot]["gold"]
        preds.append(predicted(text, gold["evidence"]))
        return fields(text, gold, t)

    if a == "verl":
        assert read(LOG / f"{s}.json")["train"][: 24 * n] == batch
        rec = native_steps(
            path, [batch[j : j + 24] for j in range(0, len(batch), 24)], score
        )
    else:
        rec = yu_steps(path, order, score, t)
    key = {"arm": a, "seed": s, "world": w}
    steps = [{**key, **r} for r in rec]
    assert len(steps) == n and len(preds) == 96 * n
    groups = []
    for j, r in enumerate(steps):
        assert math.isclose(r["lr"], rate(j, n), rel_tol=1e-6), (j, r["lr"], rate(j, n))
        for slot in range(24):
            pos = j * 24 + slot
            ys = preds[pos * 4 : pos * 4 + 4]
            actual = batch[pos]["gold"]["evidence"]["user_turns"]
            rewards = r["rewards"][slot * 4 : slot * 4 + 4]
            groups.append(
                dict(
                    **key,
                    step=j + 1,
                    idx=order[pos],
                    slot=slot,
                    actual=actual,
                    rewards=rewards,
                    **{f"p{i}": v for i, v in enumerate(ys)},
                    **count_signal(actual, ys, rewards),
                )
            )
    info = monitor(path, ids)
    if n == 24:
        start, end = [
            int((SLOG / f"{path.name}.{suffix}").read_text())
            for suffix in ("start", "end")
        ]
        info.update(devices=",".join(map(str, ids)), start=start, end=end)
        assert -1 < end - start - info["monitor_s"] < 20
    assert info["monitor_s"] >= sum(r["seconds"] for r in steps)
    snaps = []
    for k in sorted({*range(20, n + 1, 20), n}):
        p = adapter(path.name, k, path.parent) / "adapter_model.safetensors"
        assert p.stat().st_size > 4_000_000
        snaps.append(dict(**key, step=k, adapter=sha(p)))
    return {
        "steps": steps,
        "train_groups": groups,
        "monitors": [dict(**key, **info)],
        "snapshots": snaps,
        "strata": [{**key, **v} for v in traces(path, ids, s, n)] if a == "yu" else [],
        "hashes": [dict(**key, file=name, sha=sha(path / name)) for name in files],
    }


def training(scale=False, only=None):
    root, log = (SCALE, SLOG) if scale else (ROOT, LOG)
    plan = (
        [(f"{a}_{w}", a, 271000, 24, w) for a, w in SCALING]
        if scale
        else [(f"{a}_{s}", a, s, 200, 8) for a, s in JOBS]
    )
    src = read(LOG / "mix.json")
    results = defaultdict(list)
    t = tokenizer()
    for name, a, s, n, w in plan:
        if only and only != name:
            continue
        if (
            not (log / f"{name}.exit").exists()
            or (log / f"{name}.exit").read_text().strip() != "0"
        ):
            assert scale and not only, name
            print("NO COMPLETE RUN", name, flush=True)
            continue
        block = audit(root / name, a, s, n, w, t, src)
        print(
            "AUDITED",
            name,
            len(block["steps"]),
            sum(r["tokens"] for r in block["steps"]),
            block["monitors"][0]["monitor_s"],
            sum(r["effective"] for r in block["train_groups"]),
            flush=True,
        )
        for key, part in block.items():
            results[key].extend(part)
    if only:
        assert results
        return
    for key, data in results.items():
        if data:
            save(root / "report" / f"{key}.csv", data)


def evaluation():
    bank = read(BASE)
    stress = {r["original"]: r for r in read(LOG / "stress.json")}
    t = tokenizer()
    assert len(bank) == 962 and len(stress) == 748
    outputs = defaultdict(list)
    for mode in EVALS:
        assert (LOG / f"{mode}.exit").read_text().strip() == "0"
        key = {
            "primary": "eval",
            "primary_cold": "repeat",
            "curve": "eval",
            "primary_stress": "stress_eval",
            "prior": "prior",
        }[mode]
        expected = {
            (name, k): sha(adapter(name, k) / "adapter_model.safetensors")
            for name, k in schedule(mode)
        }
        for rank in range(8):
            p = ROOT / mode / f"{rank}.jsonl"
            outputs["eval_hashes"].append({"mode": mode, "rank": rank, "sha": sha(p)})
            with p.open() as f:
                for spec, line in zip(schedule(mode), f, strict=True):
                    name, k, fp, batch = json.loads(line)
                    assert (name, k) == spec and expected[spec] == fp
                    a, s = name.removeprefix("previous_").split("_")
                    assert [b[0] for b in batch] == list(range(N, len(bank)))[rank::8]
                    for i, stats, y in batch:
                        assert 0 < len(y) <= CAP and (
                            len(y) == CAP or y[-1] in (151643, 151645)
                        )
                        z = (
                            stress.get(i, bank[i])
                            if mode == "primary_stress"
                            else bank[i]
                        )
                        gold = z["gold"]
                        text = t.decode(y, skip_special_tokens=True)
                        assert fields(text, gold, t) == stats
                        outputs[key].append(
                            dict(
                                mode=mode,
                                arm=a,
                                seed=s,
                                step=k,
                                case=i,
                                task=z["task"],
                                split="old" if i < 437 else "new",
                                adapter=fp,
                                tokens=len(y),
                                turns=gold["evidence"]["user_turns"],
                                prediction=predicted(text, gold["evidence"]),
                                history_check=evidence_error(text, gold["evidence"]),
                                sha=digest(compact(y)),
                                **{"pass": 1},
                                **stats,
                            )
                        )
        print("EVAL", mode, len(expected) * 770, flush=True)
    for key, data in outputs.items():
        save(OUT / f"{key}.csv", data)


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    assert __debug__
    check()
    mode = sys.argv[1]
    if mode == "eval":
        evaluation()
    else:
        assert mode in ("train", "scale")
        training(mode == "scale", *sys.argv[2:])
