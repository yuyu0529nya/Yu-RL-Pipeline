"""HF model interface for a task with an existing Q/V LoRA, used by stock slime.

Stock slime 0.2.0 calls model.state_dict() to publish dense weights to SGLang.
This task model freezes the same backbone and exposes only Q/V LoRA to AdamW.
It is a model adaptation. Label runs with it explicitly, never as built-in LoRA.
"""

import json
import math
import os
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from transformers import Qwen2ForCausalLM


class QVLinear(nn.Module):
    def __init__(self, base, a, b):
        super().__init__()
        assert a.shape == (8, base.in_features) and b.shape == (base.out_features, 8)
        assert not base.weight.requires_grad
        self.weight = base.weight
        self.bias = base.bias
        self.lora_A = nn.Parameter(a.to(device=base.weight.device, dtype=torch.float32))
        self.lora_B = nn.Parameter(b.to(device=base.weight.device, dtype=torch.float32))

    def forward(self, x):
        result = F.linear(x, self.weight, self.bias)
        delta = F.linear(F.linear(x.to(self.lora_A.dtype), self.lora_A), self.lora_B)
        return result + delta.to(result.dtype) * 2


def schedule(ordinal, total):
    assert total > 0 and 0 <= ordinal < total
    return 8e-5 * (0.625 + 0.375 * math.cos(math.pi * (ordinal / total)))


def install_schedule(model):
    """The upstream FSDP backend has no scheduler. Keep its actual AdamW.step."""
    from torch.optim.optimizer import register_optimizer_step_pre_hook

    model.qv_step = 0
    model.qv_lrs = []
    model.qv_exported = -1
    total = int(os.environ["P422_STEPS"])

    def configure(optimizer, args, kwargs):
        if not isinstance(optimizer, torch.optim.AdamW):
            return
        assert len(optimizer.param_groups) == 1
        group = optimizer.param_groups[0]
        trainable = {id(p) for p in group["params"] if p.requires_grad}
        assert trainable == {id(p) for p in model.parameters() if p.requires_grad}
        assert len(trainable) == 112 and group["weight_decay"] == 0
        assert tuple(group["betas"]) == (0.9, 0.999) and group["eps"] == 1e-8
        assert all(p.grad is not None for p in group["params"] if p.requires_grad)
        group["lr"] = schedule(model.qv_step, total)
        model.qv_lrs.append(group["lr"])
        model.qv_step += 1

    model.qv_handle = register_optimizer_step_pre_hook(configure)


def folded(weight, a, b, snapshot=None, prefix=None):
    """Materialize just two small adapter tensors, retain the weight's DP shard."""
    from torch.distributed.tensor import DTensor, Shard

    if not isinstance(weight, DTensor):
        assert snapshot is None
        return (weight.float() + 2 * b.float() @ a.float()).to(weight.dtype)
    assert len(weight.placements) == 1 and isinstance(weight.placements[0], Shard)
    assert weight.placements[0].dim == 0
    mesh = weight.device_mesh
    # Native FSDP2 can offload between training and rollout.
    a = a.cuda().full_tensor().float()
    b = b.cuda().full_tensor().float()
    if snapshot is not None:
        snapshot[prefix + ".lora_A.weight"] = a
        snapshot[prefix + ".lora_B.weight"] = b
    base = weight.to_local().cuda()
    local_b = b.chunk(mesh.size(), dim=0)[mesh.get_local_rank()]
    assert local_b.size(0) == base.size(0)
    value = (base.float() + 2 * local_b @ a).to(base.dtype)
    return DTensor.from_local(
        value,
        mesh,
        weight.placements,
        run_check=False,
        shape=weight.shape,
        stride=weight.stride(),
    )


class Qwen2WithQVAdapter(Qwen2ForCausalLM):
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        model = super().from_pretrained(*args, **kwargs)
        model.requires_grad_(False)
        home = Path(os.environ["P422_ADAPTER"])
        cfg = json.loads((home / "adapter_config.json").read_text())
        assert (cfg["r"], cfg["lora_alpha"], cfg["lora_dropout"]) == (8, 16, 0)
        assert set(cfg["target_modules"]) == {"q_proj", "v_proj"}
        values = load_file(str(home / "adapter_model.safetensors"), device="cpu")
        for i, layer in enumerate(model.model.layers):
            for suffix in ("q_proj", "v_proj"):
                key = f"base_model.model.model.layers.{i}.self_attn.{suffix}"
                base = getattr(layer.self_attn, suffix)
                proj = QVLinear(
                    base,
                    values.pop(key + ".lora_A.weight"),
                    values.pop(key + ".lora_B.weight"),
                )
                setattr(layer.self_attn, suffix, proj)
        assert not values
        count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert count == 2523136
        model.enable_input_require_grads()
        model.export_dense_qv = True
        if os.environ.get("P422_STEPS"):
            install_schedule(model)
        print("P422_TRAINABLE", count, flush=True)
        return model

    @torch.no_grad()
    def state_dict(self, *args, **kwargs):
        values = super().state_dict(*args, **kwargs)
        if not getattr(self, "export_dense_qv", False):
            return values
        keys = [k.removesuffix(".lora_A") for k in values if k.endswith(".lora_A")]
        assert len(keys) == 56
        live = hasattr(self, "qv_step") and self.qv_step != self.qv_exported
        snapshot = None
        if live:
            import torch.distributed as dist

            assert dist.is_initialized() and dist.get_world_size() == 6
            assert self.qv_step == self.qv_exported + 1
            if dist.get_rank() == 0:
                snapshot = {}
        for key in keys:
            a = values.pop(key + ".lora_A")
            b = values.pop(key + ".lora_B")
            values[key + ".weight"] = folded(
                values[key + ".weight"], a, b, snapshot, "base_model.model." + key
            )
        if live:
            self.qv_exported = self.qv_step
            if snapshot is not None:
                out = Path(os.environ["P422_RUN"])
                assert len(snapshot) == 112
                final = int(os.environ["P422_STEPS"])
                # Same save points as the long veRL run. In smoke tests check the initial state too.
                if self.qv_step in (0, 20, final):
                    folder = out / f"v{self.qv_step}"
                    folder.mkdir()
                    save_file(
                        {k: v.contiguous().cpu() for k, v in snapshot.items()},
                        str(folder / "adapter_model.safetensors"),
                    )
                    (folder / "adapter_config.json").write_bytes(
                        (
                            Path(os.environ["P422_ADAPTER"]) / "adapter_config.json"
                        ).read_bytes()
                    )
                with (out / "publish.jsonl").open("a") as log:
                    print(
                        json.dumps(
                            [self.qv_step, time.monotonic_ns(), self.qv_lrs[-1:]]
                        ),
                        file=log,
                    )
                print("P422_EXPORT", self.qv_step, flush=True)
        assert not any("lora_" in k for k in values)
        return values
