"""Intra-device, read-only CUDA IPC for Qwen2.5 MLP base weights (vLLM V0 TP=1).

The vLLM owner outlives the training replica. Never export the handles outside
the two co-located Ray actors. No mutable LoRA or KV tensor is shared.
"""

import gc
import json
import os
from pathlib import Path

import torch
from torch.multiprocessing.reductions import rebuild_cuda_tensor, reduce_tensor


def split_mlp(pair, down):
    if (
        pair.ndim != 2
        or down.ndim != 2
        or pair.shape != (2 * down.shape[1], down.shape[0])
    ):
        raise ValueError("Expected fused gate/up and transposed geometry for down")
    if pair.dtype != torch.bfloat16 or down.dtype != pair.dtype:
        raise ValueError("Only unquantized BF16 weights supported")
    gate, up = pair.chunk(2, dim=0)
    return gate, up, down


def device_key():
    assert torch.cuda.device_count() == 1
    return os.environ["CUDA_VISIBLE_DEVICES"], str(
        torch.cuda.get_device_properties(0).uuid
    )


def export_mlp(llm):
    worker = llm.llm_engine.model_executor.driver_worker
    model = worker.model_runner.get_model()
    assert len(model.model.layers) == 28
    torch.cuda.synchronize()
    out = []
    for layer in model.model.layers:
        handles = []
        for name in ("gate_up_proj", "down_proj"):
            mod = getattr(layer.mlp, name)
            param = getattr(mod, "base_layer", mod).weight.detach()
            assert (
                param.is_cuda
                and param.is_contiguous()
                and param.dtype == torch.bfloat16
            )
            fn, desc = reduce_tensor(param)
            assert fn is rebuild_cuda_tensor
            handles.append(desc)
        out.append(handles)
    return device_key(), out


@torch.no_grad()
def bind(peft, payload):
    key, packed = payload
    if key != device_key():
        raise RuntimeError("IPC owner and consumer on different devices")
    base = peft.get_base_model()
    refs = []
    shared_bytes = 0
    for index, (layer, parts) in enumerate(zip(base.model.layers, packed, strict=True)):
        pair, down = (rebuild_cuda_tensor(*args) for args in parts)
        for name, source in zip(
            ("gate_proj", "up_proj", "down_proj"), split_mlp(pair, down), strict=True
        ):
            module = getattr(layer.mlp, name)
            if module.weight.requires_grad or hasattr(module, "lora_A"):
                raise ValueError("MLP is not frozen")
            original = module.weight
            if original.dtype != source.dtype or not torch.equal(
                original.cpu(), source.cpu()
            ):
                raise RuntimeError(f"MLP mismatch at {index}/{name}")
            module.weight = torch.nn.Parameter(source, requires_grad=False)
            shared_bytes += source.numel() * source.element_size()
            refs.append((module, source.data_ptr(), module.weight._version))
    return refs, shared_bytes


def validate_links(rep):
    assert len(rep.shared_refs) == 84
    for module, addr, version in rep.shared_refs:
        assert module.weight.data_ptr() == addr and module.weight._version == version
        assert not module.weight.requires_grad and module.weight.grad is None
    return {
        "gpu": device_key()[0],
        "shared_bytes": rep.shared_bytes,
        "views": len(rep.shared_refs),
        "allocated": torch.cuda.memory_allocated(),
        "peak_allocated": torch.cuda.max_memory_allocated(),
        "peak_reserved": torch.cuda.max_memory_reserved(),
    }


def close(rep):
    import torch.distributed as dist

    info = validate_links(rep)
    torch.cuda.synchronize()
    dist.barrier()
    dist.destroy_process_group()
    del rep.shared_refs, rep.model, rep.optim, rep.params
    gc.collect()
    torch.cuda.empty_cache()
    return info


def gradient_checks(rep):
    """After all timed work, use exactly the native first 24 pre-step states."""
    import torch.distributed as dist

    from experiments import p0_shards as shards
    from experiments.long_report import records
    from experiments.p0_grad import compare

    shards.DUMP = Path("long/r2/A-shards")
    samples = records(Path("results/r2/A/scores.jsonl"))
    names = {
        n.replace(".default.", "."): p
        for n, p in rep.model.named_parameters()
        if p.requires_grad
    }
    keys = sorted(names)
    out = []
    for k in range(1, 25):
        pre, g, batch = shards.join(k, "pre")
        assert names.keys() == pre.keys()
        with torch.no_grad():
            for name, p in names.items():
                p.copy_(pre[name])
        groups = []
        for j in range(4 * rep.rank, 4 * rep.rank + 4):
            off = 96 * (k - 1) + 4 * j
            h = [row[1] for row in samples[off : off + 4]]
            if not 0 < sum(h) < 4:
                continue
            sizes = batch["response_mask"][4 * j : 4 * j + 4].sum(1).tolist()
            ids = [
                batch["input_ids"][4 * j + t, : 768 + n].tolist()
                for t, n in enumerate(sizes)
            ]
            groups.append((ids, h))
        rep.backward(rep.version, groups)
        flat = torch.cat(
            [
                (p.grad if p.grad is not None else torch.zeros_like(p)).flatten()
                for p in (names[n] for n in keys)
            ]
        )
        dist.all_reduce(flat)
        flat.div_(6)
        if rep.rank == 0:
            ref = torch.cat([g[n].flatten() for n in keys])
            assert 0 < ref.double().norm() < 1
            out.append({"step": k, **compare(ref, flat.cpu())})
            print("SHARED_CHECK", k, out[-1]["cos"], flush=True)
    if not rep.rank:
        (rep.out / "probes.json").write_text(json.dumps(out, indent=2))
    return True
