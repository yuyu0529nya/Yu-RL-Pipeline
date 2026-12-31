"""Process-local Q/V-only vLLM V0 optimizations for the six-GPU GRPO workload."""

import json
from pathlib import Path

MODES = ("base", "trim", "expand", "fast", "sample", "trim_sample")


def validate_targets(cfg, keys):
    expected = {
        f"base_model.model.model.layers.{i}.self_attn.{p}_proj.lora_{ab}.weight"
        for i in range(28)
        for p in ("q", "v")
        for ab in ("A", "B")
    }
    if (
        set(cfg.get("target_modules", [])) != {"q_proj", "v_proj"}
        or cfg.get("r") != 8
        or cfg.get("bias") != "none"
        or cfg.get("modules_to_save")
        or cfg.get("use_dora")
        or cfg.get("rank_pattern")
        or set(keys) != expected
    ):
        raise ValueError("Expected the 28-layer Q/V-only rank-8 adapter")


def check_adapter(path):
    from safetensors import safe_open

    folder = Path(path)
    cfg = json.loads((folder / "adapter_config.json").read_text())
    with safe_open(
        folder / "adapter_model.safetensors", framework="pt", device="cpu"
    ) as f:
        validate_targets(cfg, f.keys())


def restrict_lora():
    from vllm.lora import models
    from vllm.lora.worker_manager import WorkerLoRAManager

    original_modules = models.get_supported_lora_modules
    original_load = WorkerLoRAManager._load_adapter

    def supported(model):
        if (
            model.config.model_type != "qwen2"
            or model.config.hidden_size != 3584
            or model.config.num_hidden_layers != 28
            or "qkv_proj" not in original_modules(model)
            or list(model.packed_modules_mapping["qkv_proj"])
            != ["q_proj", "k_proj", "v_proj"]
        ):
            raise ValueError("Unsupported packed attention layout")
        # Do not create zero-valued adapter paths on MLP and O layers.
        return ["qkv_proj"]

    def load(self, lora_request):
        check_adapter(lora_request.lora_path)
        return original_load(self, lora_request)

    models.get_supported_lora_modules = supported
    WorkerLoRAManager._load_adapter = load


def eligible(group, i):
    p = group.sampling_params
    return (
        not group.is_prompt
        and group.do_sample
        and len(group.seq_ids) == 1
        and group.sample_indices == [i]
        and group.generator is not None
        and p.n == 1
        and p.seed is not None
        and p.logprobs == 0
        and p.prompt_logprobs is None
        and p.temperature == 1.0
        and p.top_p == 1.0
        and p.top_k == -1
        and p.min_p == 0.0
        and p.min_tokens == 0
        and p.repetition_penalty == 1.0
        and p.frequency_penalty == 0.0
        and p.presence_penalty == 0.0
        and not p.logits_processors
    )


def fast_sample():
    import torch
    from vllm.model_executor.layers import sampler

    original = sampler.Sampler.forward

    def forward(self, logits, sampling_metadata):
        sm = sampling_metadata
        groups = sm.seq_groups
        if (
            not groups
            or self.include_gpu_probs_tensor
            or sm.skip_sampler_cpu_output
            or logits.ndim != 2
            or logits.size(0) != len(groups)
            or logits.size(1) >= 2**24
            or not all(eligible(g, i) for i, g in enumerate(groups))
        ):
            return original(self, logits, sampling_metadata)
        # Same per-request exponential streams and FP32 normalizations. Never
        # send sample IDs to the host and then copy them back to compute ranks.
        self.p23_calls = getattr(self, "p23_calls", 0) + 1
        x = logits.float()
        probs = torch.softmax(x, dim=-1)
        lp = torch.log_softmax(x, dim=-1)
        ids = sampler._multinomial(probs, 1, groups)
        values = lp.gather(1, ids)
        ranks = (lp > values).sum(1, keepdim=True, dtype=torch.int32) + 1
        compact = torch.cat([ids.float(), values, ranks.float()], dim=1).tolist()
        results = []
        logs = []
        for token, value, rank in compact:
            k = int(token)
            results.append(([k], [0]))
            logs.append([{k: sampler.Logprob(value, int(rank))}])
        return sampler._build_sampler_output(
            results, sm, [None] * len(groups), logs, None
        )

    sampler.Sampler.forward = forward


def install(mode):
    import vllm

    if mode not in MODES or vllm.__version__ != "0.10.1.1":
        raise ValueError((mode, vllm.__version__))
    if mode in ("trim", "expand", "fast", "trim_sample"):
        restrict_lora()
    if mode in ("expand", "fast"):
        from experiments.p23_expand import enable

        enable()
    if mode in ("sample", "fast", "trim_sample"):
        fast_sample()
    print("P23_INSTALLED", mode, flush=True)
