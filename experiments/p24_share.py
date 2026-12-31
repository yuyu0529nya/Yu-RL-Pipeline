"""Fund the read cache by sharing other frozen BF16 tensors within a GPU.

Preserve P1's MLP checks, record additional views independently, and always
validate source slices against the unmodified checkpoint before binding.
"""

import torch
from torch.multiprocessing.reductions import rebuild_cuda_tensor, reduce_tensor

from experiments.p1_share import device_key

EXTRA_BYTES = 3824156672


def export_extra(llm):
    model = llm.llm_engine.model_executor.driver_worker.model_runner.get_model()
    parts = [model.model.embed_tokens, model.lm_head]
    for layer in model.model.layers:
        attn = layer.self_attn
        parts.extend((attn.qkv_proj, attn.o_proj))
    handles = []
    for module in parts:
        base = getattr(module, "base_layer", module)
        w = base.weight.detach()
        if not (w.is_cuda and w.is_contiguous() and w.dtype == torch.bfloat16):
            raise ValueError("Expected dense frozen BF16")
        fn, params = reduce_tensor(w)
        assert fn is rebuild_cuda_tensor
        handles.append(params)
    torch.cuda.synchronize()
    return device_key(), handles


@torch.no_grad()
def bind_extra(model, payload):
    key, handles = payload
    assert key == device_key() and len(handles) == 58
    base = model.get_base_model()
    links = []

    def bind_tensor(module, w):
        target = getattr(module, "base_layer", module)
        old = target.weight
        if (
            old.requires_grad
            or w.requires_grad
            or w.dtype != old.dtype
            or w.shape != old.shape
            or not w.is_contiguous()
            or not torch.equal(old.cpu(), w.cpu())
        ):
            raise RuntimeError("Refusing to alias an incompatible tensor")
        target.weight = torch.nn.Parameter(w, requires_grad=False)
        links.append((target, w.data_ptr(), target.weight._version))

    for module, handle in zip(
        (base.model.embed_tokens, base.lm_head), handles[:2], strict=True
    ):
        w = rebuild_cuda_tensor(*handle)
        bind_tensor(module, w[: module.weight.shape[0]])
    for i, layer in enumerate(base.model.layers):
        attn = layer.self_attn
        qkv = rebuild_cuda_tensor(*handles[2 + 2 * i])
        for m, w in zip(
            (attn.q_proj, attn.k_proj, attn.v_proj),
            qkv.split((3584, 512, 512)),
            strict=True,
        ):
            bind_tensor(m, w)
        bind_tensor(attn.o_proj, rebuild_cuda_tensor(*handles[3 + 2 * i]))
    verify_extra(links)
    return links


def verify_extra(links):
    assert len(links) == 114
    for mod, address, version in links:
        w = mod.weight
        assert w.data_ptr() == address and w._version == version
        assert not w.requires_grad and w.grad is None
    count = sum(m.weight.nbytes for m, _, _ in links)
    assert count == EXTRA_BYTES
    return {"extra_views": len(links), "extra_bytes": count}
