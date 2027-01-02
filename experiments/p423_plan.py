"""Generate the AReaL 0.5.1 colocated-host, disjoint-GPU LoRA experiment config."""

import os
import sys
from pathlib import Path

from experiments.p421_plan import SEEDS, read, sha

ROOT = Path("long/p423")
SOURCE = ROOT / "src051"
EXAMPLE = SOURCE / "examples/lora/gsm8k_grpo_lora.yaml"


def build(example, seed, n, folder, model):
    assert seed in SEEDS and n in (2, 24)
    cfg = example
    cfg.update(
        experiment_name="yu-airline",
        trial_name=folder.name,
        seed=seed - 271000,
        total_train_epochs=1,
        enable_offload=False,
        allocation_mode="sglang:d3p1t1+d3p1t1",
    )
    cfg["cluster"].update(n_nodes=1, n_gpus_per_node=6, fileroot=str(folder))
    cfg["cluster"]["name_resolve"]["nfs_record_root"] = str(folder / "names")
    cfg["rollout"].update(
        max_head_offpolicyness=0, max_concurrent_rollouts=24, consumer_batch_size=24
    )
    cfg["gconfig"].update(
        n_samples=4,
        max_new_tokens=1280,
        min_new_tokens=0,
        greedy=False,
        temperature=1.0,
    )
    cfg["actor"].update(
        path=model,
        attn_impl="flash_attention_2",
        use_decoupled_loss=False,
        recompute_logprob=True,
        eps_clip=0.2,
        kl_ctl=0.0,
        ppo_n_minibatches=1,
        adv_norm=None,
        reward_scaling=1.0,
        reward_bias=0.0,
        mask_no_eos_with_zero=False,
        lora_rank=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        gradient_checkpointing=True,
        mb_spec=dict(max_tokens_per_mb=4096),
    )
    cfg["actor"]["optimizer"].update(
        type="adam",
        lr=8e-5,
        weight_decay=0.0,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        gradient_clipping=1.0,
        lr_scheduler_type="constant",
        warmup_steps_proportion=0.0,
    )
    cfg["sglang"].update(
        max_running_requests=32,
        context_length=2816,
        mem_fraction_static=0.58,
        attention_backend="triton",
        sampling_backend="pytorch",
        chunked_prefill_size=4096,
        max_prefill_tokens=8192,
        cuda_graph_bs=[1, 2, 4, 8, 16, 24, 32],
    )
    for field in ["train_dataset", "valid_dataset"]:
        cfg[field].update(
            path=os.fspath(Path(f"long/p211/{seed}.json").resolve()),
            batch_size=24,
            num_workers=0,
            max_length=1536,
        )
    return cfg


def prepare(name, seed, n):
    import yaml
    from areal.api.alloc_mode import AllocationMode
    from areal.api.cli_args import GRPOConfig, load_expr_config

    assert name.isidentifier() and EXAMPLE.is_file()
    folder = (ROOT / "jobs" / name).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    cfg = build(
        yaml.safe_load(EXAMPLE.read_text()), seed, n, folder, os.environ["MODEL"]
    )
    path = folder / "run.yaml"
    text = yaml.safe_dump(cfg, sort_keys=False)
    if path.exists():
        assert path.read_text() == text
    else:
        path.write_text(text)
    settings, _ = load_expr_config(["--config", str(path)], GRPOConfig)
    allocation = AllocationMode.from_str(settings.allocation_mode)
    assert allocation.train.world_size == allocation.gen.world_size == 3
    assert settings.actor.group_size == settings.gconfig.n_samples == 4
    assert settings.actor.temperature == 1 and settings.actor.max_new_tokens == 1280
    assert settings.actor.use_lora and settings.actor.lora_rank == 8
    assert settings.actor.optimizer.lr == 8e-5
    assert settings.rollout.max_head_offpolicyness == 0
    assert settings.sglang.enable_lora and set(settings.sglang.lora_target_modules) == {
        "q_proj",
        "v_proj",
    }
    data = Path(settings.train_dataset.path)
    assert sha(data) == read("results/p422/report/inputs.json")[str(seed)]["source"]
    print("AReaL config validated", settings.allocation_mode, sha(path), flush=True)


if __name__ == "__main__":
    prepare(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
