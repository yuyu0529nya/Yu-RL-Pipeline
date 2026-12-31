"""CPU re-scoring of P2-9 online runs and integrity-checked per-job caches.

Run with one completed job name to audit it, 'merge' to validate all caches and
export the report, or 'all' to also audit any jobs without a cache. A named job
is always rescored, so a damaged cache can be replaced without touching the run.
"""

import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from experiments.p26_report import monitor
from experiments.p27_metrics import signal, totals
from experiments.p27_task import (
    CAP,
    CHECKS,
    GPUS,
    LR,
    SEEDS,
    STEPS,
    WIDTH,
    N,
    fields,
    read,
    reward,
    tokenizer,
)
from experiments.p28_counts import predicted
from experiments.p28_plan import MIN, PEAK, rate
from experiments.p29_data import BASE
from experiments.p29_eval import LOG, OUT, ROOT
from experiments.r2_inputs import make
from experiments.r2_stats import save

ARMS = ("verl", "yu", "data", "lr", "stock")
INITIAL = Path("long/adapter/adapter_model.safetensors")


def sha(path):
    """Hash without reading large console/trace files into RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sources(arm, seed, checkpoint):
    name = f"{arm}_{seed}"
    d = ROOT / name
    done = LOG / f"{name}.exit"
    assert done.read_text().strip() == "0", name
    bank = BASE if arm == "data" else LOG / "mix.json"
    raw = ["console.log", "gpu.csv"]
    if arm == "verl":
        raw += ["scores.jsonl", "overrides.yaml", "steps.txt"]
    else:
        raw += ["config.json", "steps.jsonl", "shared_start.json", "shared_end.json"]
        for gpu in GPUS.split(","):
            raw += [f"draws_{gpu}.jsonl", f"sampler_{gpu}.json"]
    inputs = [bank, bank.parent / f"{seed}.order", INITIAL, done]
    if arm == "verl":
        inputs.append(LOG / f"{seed}.json")
    adapters = {}
    for k in CHECKS:
        path = checkpoint(name, k) / "adapter_model.safetensors"
        assert path.stat().st_size > 4_000_000
        adapters[str(k)] = {"sha": sha(path), "mtime": path.stat().st_mtime}
    return {
        "name": name,
        "model": os.environ["MODEL"],
        "audit": sha(Path(__file__)),
        "inputs": {str(p): sha(p) for p in inputs},
        "raw": {f: sha(d / f) for f in raw},
        "adapters": adapters,
    }


def check_values(observed, expected):
    for key, value in expected.items():
        assert observed[key] == value, (key, observed[key], value)


def settings(arm):
    return {
        "lr": LR if arm == "lr" else PEAK,
        "schedule": "constant" if arm == "lr" else "cosine",
        "minimum": 1.0 if arm == "lr" else MIN,
        "sampler": "stock" if arm in ("stock", "verl") else "compact",
    }


def validate_native(path, seed):
    overrides = {}
    for line in (path / "overrides.yaml").read_text().splitlines():
        k, _, v = line.removeprefix("- ").lstrip("+").partition("=")
        overrides[k] = v
    plugin = str(Path("experiments/p27_data.py").resolve())
    expected = {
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
        "custom_reward_function.path": plugin,
        "data.custom_cls.path": plugin,
    }
    prefix = "actor_rollout_ref."
    for k, v in {
        "model.path": os.environ["MODEL"],
        "model.lora_rank": 8,
        "model.lora_alpha": 16,
        "model.lora_adapter_path": str(INITIAL.parent.resolve()),
        "actor.loss_agg_mode": "seq-mean-token-mean",
        "actor.optim.lr": "8e-5",
        "actor.optim.lr_scheduler_type": "cosine",
        "actor.optim.min_lr_ratio": MIN,
        "actor.optim.weight_decay": 0,
        "actor.fsdp_config.fsdp_size": 3,
        "actor.ppo_micro_batch_size_per_gpu": 4,
        "actor.ppo_mini_batch_size": 24,
        "rollout.n": 4,
        "rollout.name": "vllm",
        "rollout.mode": "sync",
        "rollout.tensor_model_parallel_size": 1,
        "rollout.temperature": 1.0,
        "rollout.enforce_eager": "false",
        "rollout.ignore_eos": "false",
        "rollout.gpu_memory_utilization": 0.42,
        "rollout.enable_chunked_prefill": "true",
        "rollout.enable_prefix_caching": "true",
        "rollout.max_num_batched_tokens": 8192,
    }.items():
        expected[prefix + k] = v
    check_values(overrides, {k: str(v) for k, v in expected.items()})
    assert prefix + "model.external_lib" not in overrides
    assert int(overrides.get(prefix + "rollout.seed", 0)) == seed - SEEDS[0]


def validate_yu(path, arm, seed, order, hashes):
    bank = BASE if arm == "data" else LOG / "mix.json"
    check_values(
        read(path / "config.json"),
        {
            "arm": arm,
            "backend": "p29",
            "order": order,
            "steps": STEPS,
            "world": 6,
            "seed": seed,
            "engine_seed": seed - SEEDS[0],
            "gpu_fraction": 0.42,
            "response_limit": CAP,
            "width": WIDTH,
            "engine_rng": True,
            "stream": "v0_continuous",
            "graphs": True,
            "ordered": True,
            "cancel_uniform": False,
            "drain_first": True,
            "rank_only": True,
            "share_mlp": True,
            "single_split": False,
            "shrink": "vllm",
            "hf_checkpoint": os.environ["MODEL"],
            "inputs": hashes[str(bank)],
            "initial": hashes[str(INITIAL)],
            **settings(arm),
        },
    )
    for state in ("start", "end"):
        links = read(path / f"shared_{state}.json")
        assert len(links) == 6 and all(
            r["views"] == 84 and r["extra_views"] == 114 for r in links
        )


def stream_rows(stream, seed):
    prev = None
    for step, line in enumerate(stream, 1):
        k, before, after = json.loads(line)
        assert step == k and (prev is None or before == prev)
        for state in (before, after):
            assert int.from_bytes(bytes(state[:8]), "little") == seed - SEEDS[0]
        a, b = (int.from_bytes(bytes(state[8:]), "little") for state in (before, after))
        assert a < b
        yield {"step": step, "start": a, "end": b}
        prev = after


def sampler_rows(path, arm, seed):
    key = {"arm": arm, "seed": seed}
    cfg = settings(arm)
    if arm == "verl":
        return [{**key, "gpu": "all", **cfg, "mode": "vllm", "calls": ""}], []
    samplers = []
    streams = []
    for gpu in GPUS.split(","):
        entry = read(path / f"sampler_{gpu}.json")
        mode = "expand" if arm == "stock" else "fast"
        check_values(entry, {"arm": arm, "mode": mode})
        calls = entry["calls"]
        assert type(calls) is int and (calls == 0 if arm == "stock" else calls > 0)
        key = {"arm": arm, "seed": seed, "gpu": gpu}
        samplers.append({**key, **cfg, "mode": mode, "calls": calls})
        with (path / f"draws_{gpu}.jsonl").open() as f:
            part = list(stream_rows(f, seed))
        assert len(part) == STEPS
        streams.extend({**key, **row} for row in part)
    return samplers, streams


def native_steps(path, batches, score):
    lines = (path / "steps.txt").read_text().splitlines()
    assert len(lines) == len(batches)
    with (path / "scores.jsonl").open() as stream:
        for j, line in enumerate(lines):

            def val(k, line=line):
                m = re.search(re.escape(k) + r":(?:np.float64\()?([0-9.eE+-]+)", line)
                assert m, k
                return float(m[1])

            assert val("training/global_step") == j + 1
            stats = []
            for i in range(96):
                slot, logged, text = json.loads(next(stream))
                assert slot == j * 24 + i // 4
                a = score(j, i // 4, text)
                assert a == logged
                stats.append(a)
            assert math.isclose(
                sum(reward(a) for a in stats) / 96,
                val("critic/score/mean"),
                abs_tol=1e-6,
            )
            assert sum(len(r["x"]) for r in batches[j]) == round(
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


def yu_steps(path, order, score, t):
    with (path / "steps.jsonl").open() as stream:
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
                    and 0 <= stamp <= r["gen"]
                )
                for a, y in zip(h, ys):
                    assert 0 < len(y) <= CAP and (
                        len(y) == CAP or y[-1] in (151643, 151645)
                    )
                    s = score(j, i, t.decode(y, skip_special_tokens=True))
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
                "lr": r["lr"],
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


@lru_cache(maxsize=1)
def scorer_tokenizer():
    return tokenizer()


def audit(arm, seed, manifest):
    key = {"arm": arm, "seed": seed}
    name = manifest["name"]
    path = ROOT / name
    source = BASE if arm == "data" else LOG / "mix.json"
    bank = read(source)
    order = read(source.parent / f"{seed}.order")
    seq = make(STEPS, seed)
    if arm == "data":
        bank = bank[:N]
        assert order == seq
    else:
        assert order == [idx + j // N * N for j, idx in enumerate(seq)]
        assert len(bank) == len(order)
    rows = [bank[i] for i in order]
    assert all(0 < len(r["x"]) <= WIDTH and r["split"] == "train" for r in rows)
    batches = [rows[i : i + 24] for i in range(0, len(rows), 24)]
    turns = Counter()
    t = scorer_tokenizer()

    def score(j, slot, text):
        gold = batches[j][slot]["gold"]
        ev = gold["evidence"]
        turns[20 * (j // 20 + 1), ev["user_turns"], predicted(text, ev)] += 1
        return fields(text, gold, t)

    if arm == "verl":
        validate_native(path, seed)
        assert read(LOG / f"{seed}.json")["train"] == rows
        records = native_steps(path, batches, score)
    else:
        validate_yu(path, arm, seed, order, manifest["inputs"])
        records = yu_steps(path, order, score, t)
    block = [{**key, **s} for s in records]
    assert len(block) == STEPS and sum(turns.values()) == STEPS * 96
    for j, r in enumerate(block):
        assert 0 <= r["grad"] < math.inf and 0 < r["gen"] <= r["seconds"] < math.inf
        assert 96 <= r["tokens"] <= 96 * CAP and 0 <= r["capped"] <= 96
        assert math.isclose(r["lr"], LR if arm == "lr" else rate(j))
    mon = monitor(path)
    stats = totals(block)
    assert mon["monitor_s"] >= stats["seconds"] and 0 < mon["peak_gib"] < 48
    samplers, streams = sampler_rows(path, arm, seed)
    start = (
        datetime.fromisoformat(mon["first"]).replace(tzinfo=timezone.utc).timestamp()
    )
    return {
        "steps": block,
        "training": [
            {**key, **stats, **mon, "job_tok_s": stats["tokens"] / mon["monitor_s"]}
        ],
        "windows": [
            {**key, "end": j + 20, **totals(block[j : j + 20])}
            for j in range(0, STEPS, 20)
        ],
        "hashes": [
            {"name": name, "file": f, "sha": h} for f, h in manifest["raw"].items()
        ],
        "snapshots": [
            {
                **key,
                "step": int(k),
                "adapter": rec["sha"],
                "job_h_at_save": (rec["mtime"] - start) / 600,
            }
            for k, rec in manifest["adapters"].items()
        ],
        "streams": streams,
        "samplers": samplers,
        "train_counts": [
            {**key, "end": k, "actual": actual, "prediction": prediction, "n": n}
            for (k, actual, prediction), n in sorted(turns.items())
        ],
    }


def cache_path(arm, seed):
    return LOG / f"{arm}_{seed}_audit" / "cache.json"


def checksum(data):
    return hashlib.sha256(
        json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def cache_job(arm, seed, checkpoint):
    source = sources(arm, seed, checkpoint)
    data = audit(arm, seed, source)
    path = cache_path(arm, seed)
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(
            {"source": source, "data": data, "checksum": checksum(data)},
            allow_nan=False,
        )
    )
    tmp.replace(path)
    print(
        "Audited", source["name"], data["training"][0]["tok_s"], "tokens/s", flush=True
    )


def load_job(arm, seed, checkpoint):
    cached = read(cache_path(arm, seed))
    assert cached["source"] == sources(arm, seed, checkpoint), (
        arm,
        seed,
        "raw evidence changed",
    )
    assert cached["checksum"] == checksum(cached["data"]), (
        arm,
        seed,
        "audit cache changed",
    )
    return cached["data"]


def merge(jobs, checkpoint):
    assert len(jobs) == len(ARMS) * len(SEEDS) and set(jobs) == {
        (a, s) for a in ARMS for s in SEEDS
    }
    tables = defaultdict(list)
    for arm, seed in jobs:
        for name, records in load_job(arm, seed, checkpoint).items():
            tables[name].extend(records)
    tables["pooled"] = [
        {"arm": a, **totals([r for r in tables["steps"] if r["arm"] == a])}
        for a in ARMS
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    for name, records in tables.items():
        save(OUT / f"{name}.csv", records)
    print(
        "Verified",
        len(jobs),
        "runs and",
        len(tables["steps"]) * 96,
        "online answers",
        flush=True,
    )


def main():
    from experiments.p29_plan import JOBS, checkpoint

    assert __debug__ and len(sys.argv) == 2
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    mode = sys.argv[1]
    if mode in ("merge", "all"):
        if mode == "all":
            for arm, seed in JOBS:
                if not cache_path(arm, seed).exists():
                    cache_job(arm, seed, checkpoint)
        merge(JOBS, checkpoint)
    else:
        arm, seed = mode.split("_")
        assert (arm, int(seed)) in JOBS
        cache_job(arm, int(seed), checkpoint)


if __name__ == "__main__":
    main()
