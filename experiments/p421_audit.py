"""Re-score both arms from raw training records, export no prompts or model tensors."""

import json
import math
import os
from pathlib import Path

from experiments.p27_task import fields, tokenizer
from experiments.p29_training import check_values, native_steps, yu_steps
from experiments.p211_export import settings
from experiments.p211_plan import adapter
from experiments.p211_route import rate
from experiments.p421_plan import (
    DEVICES,
    FORMAL,
    LOG,
    OUT,
    REPORT,
    SEEDS,
    Config,
    read,
    sha,
)
from experiments.p421_stats import compare, native_raw, save, summary_formal, telemetry


def validate_config(path, spec, dataset, engine, n, plugin="experiments/p27_data.py"):
    prefix = "actor_rollout_ref."
    observed = {}
    for line in (path / "overrides.yaml").read_text().splitlines():
        k, v = line.removeprefix("- ").lstrip("+").split("=", 1)
        observed[k] = v
    wanted = {
        "algorithm.adv_estimator": "grpo",
        "algorithm.use_kl_in_reward": "false",
        "trainer.n_gpus_per_node": "6",
        "trainer.nnodes": "1",
        "trainer.balance_batch": "false",
        "trainer.total_training_steps": str(n),
        "trainer.save_freq": "20",
        "trainer.resume_mode": "disable",
        "data.train_files": str(dataset.resolve()),
        "data.train_batch_size": "24",
        "data.shuffle": "false",
        "data.max_prompt_length": "1536",
        "data.max_response_length": "1280",
        "data.custom_cls.path": str(Path(plugin).resolve()),
        "custom_reward_function.path": str(Path(plugin).resolve()),
    }
    wanted.update(
        {
            prefix + k: v
            for k, v in {
                "actor.optim.lr": "8e-5",
                "actor.optim.min_lr_ratio": "0.25",
                "actor.optim.lr_scheduler_type": "cosine",
                "actor.optim.weight_decay": "0",
                "actor.ppo_mini_batch_size": "24",
                "actor.loss_agg_mode": "seq-mean-token-mean",
                "actor.use_kl_loss": "false",
                "actor.entropy_coeff": "0",
                "actor.fsdp_config.model_dtype": "bf16",
                "rollout.name": "vllm",
                "rollout.n": "4",
                "rollout.mode": "sync",
                "rollout.temperature": "1.0",
                "rollout.ignore_eos": "false",
                "rollout.enforce_eager": "false",
                "rollout.tensor_model_parallel_size": "1",
                "rollout.enable_prefix_caching": "true",
                "rollout.enable_chunked_prefill": "true",
                "model.lora_rank": "8",
                "model.lora_alpha": "16",
                "model.path": os.environ["MODEL"],
                "model.lora_adapter_path": str(Path("long/adapter").resolve()),
                "model.override_config.attn_implementation": "sdpa",
            }.items()
        }
    )
    wanted.update(dict(x.split("=", 1) for x in spec.overrides()))
    for key in (
        "actor.entropy_from_logits_with_chunking",
        "actor.fsdp_config.forward_prefetch",
        "model.use_fused_kernels",
    ):
        if prefix + key not in observed and wanted[prefix + key] == "false":
            del wanted[prefix + key]
    check_values(observed, wanted)
    assert int(observed.get(prefix + "rollout.seed", "0")) == engine
    assert prefix + "model.external_lib" not in observed
    if spec.packed:
        log = (path / "console.log").read_text(errors="replace")
        assert "use_remove_padding=True" in log
        if spec.fused:
            assert "use_fused_kernels=True" in log


def training_block(name, config, seed, n, t, root=OUT, log=LOG):
    path = root / name
    dataset = Path("long/p211") / f"{seed}.json"
    order = read(dataset.with_suffix(".order"))[: 24 * n]
    bank = read(dataset.parent / "mix.json")
    batch = [bank[i] for i in order]
    assert len(batch) == 24 * n and read(dataset)["train"][: 24 * n] == batch

    def score(step, slot, text):
        return fields(text, batch[step * 24 + slot]["gold"], t)

    ids = tuple(int(i) for i in DEVICES.split(","))
    if name.startswith("verl_"):
        validate_config(path, config, dataset, seed - 271000, n)
        native_raw(path, n)
        steps = list(
            native_steps(
                path, [batch[j : j + 24] for j in range(0, len(batch), 24)], score
            )
        )
        files = ["overrides.yaml", "steps.txt", "scores.jsonl"]
    else:
        files = settings(path, "yu", seed, n, 6, order, ids)
        assert read(path / "variant.json") == {
            "comm": "dense",
            "decode": "gate+vocab+final",
            "train": "shared+head",
        }
        check_values(
            read(path / "config.json"),
            dict(scheduler="pool", projection="native", stream="v0_continuous"),
        )
        steps = list(yu_steps(path, order, score, t))
        files = files + ["variant.json"]
    assert len(steps) == n
    for i, r in enumerate(steps):
        assert math.isclose(r["lr"], rate(i, n), rel_tol=1e-6)
        assert math.isfinite(r["grad"]) and r["grad"] >= 0 and r["seconds"] > 0
    hashes = {k: sha(path / k) for k in [*files, "console.log", "gpu.csv"]}
    for k in sorted({*range(20, n + 1, 20), n}):
        fp = adapter(name, k, root) / "adapter_model.safetensors"
        assert fp.stat().st_size > 4000000
        hashes["checkpoint_" + str(k)] = sha(fp)
    return dict(
        name=name, seed=seed, steps=steps, hashes=hashes, **telemetry(name, root, log)
    )


def performance(records, dest=REPORT):
    assert set(records) == set(FORMAL)
    data = []
    pairs = []
    for a in ["a", "b", "c", "all"]:
        left, right = [], []
        for arm, blocks in [("verl", left), ("fast", right)]:
            blocks.extend(records[f"{arm}_{k}"] for k in ("abc" if a == "all" else a))
            data.append(dict(job=arm + "_" + a, **summary_formal(blocks)))
        pairs.append(dict(pair=a, **compare(data[-2], data[-1])))
    save("performance", data, dest)
    save("pairs", pairs, dest)
    return pairs[-1]


def audit(root=OUT, log=LOG, dest=REPORT, config=None):
    if config is None:
        config = Config(**read(dest / "winner.json")["config"])
    t = tokenizer()
    data = {}
    for name in FORMAL:
        seed = SEEDS["abc".index(name[-1])]
        block = training_block(name, config, seed, 24, t, root, log)
        (dest / (name + "_audit.json")).write_text(
            json.dumps(block, indent=2, allow_nan=False) + "\n"
        )
        print("AUDITED", name, round(summary_formal([block])["job_tps"], 3), flush=True)
        data[name] = block
    res = performance(data, dest)
    print("RESULT", res, flush=True)


if __name__ == "__main__":
    audit()
