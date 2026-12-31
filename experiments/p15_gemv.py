"""BF16 LoRA A for small decode batches. One program owns one FP32 output."""

import triton
import triton.language as tl


@triton.jit
def _project(
    X,
    A,
    Y,
    mapping,
    M,
    S: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    scale,
):
    lane = tl.program_id(0)
    token = lane // N
    rank = lane % N
    part = tl.program_id(1)
    adapter = tl.load(mapping + token)
    if adapter < 0:
        return
    if S == 1:
        weights = A
    else:
        weights = tl.load(A + part).to(tl.pointer_type(X.dtype.element_ty))
    i = tl.arange(0, BLOCK)
    x = tl.load(X + token * K + i, mask=i < K, other=0.0).to(tl.float32)
    w = tl.load(weights + (adapter * N + rank) * K + i, mask=i < K, other=0.0).to(
        tl.float32
    )
    result = tl.sum(x * w, axis=0) * scale
    tl.store(Y + (part * M + token) * N + rank, result)


def project(x, weights, y, mapping, indices, counts, starts, ids, no_lora, scale):
    from vllm.lora.ops.triton_ops.utils import _get_lora_a_ptr

    from experiments.p15_shrink import single_split

    m, k = x.shape
    if m > 32 or k != 3584:
        return single_split(
            x, weights, y, mapping, indices, counts, starts, ids, no_lora, scale
        )
    if no_lora.item():
        return
    ptr, d0, d1, d2 = _get_lora_a_ptr(weights, x.device)
    n = weights[0].size(-2)
    assert x.is_contiguous() and y.is_contiguous() and mapping.is_contiguous()
    assert (
        mapping.numel() == m
        and y.shape == (len(weights), m, n)
        and (d0, d1, d2) == (n * k, k, 1)
    )
    _project[(m * n, len(weights))](
        x,
        ptr,
        y,
        mapping,
        m,
        len(weights),
        n,
        k,
        triton.next_power_of_2(k),
        scale,
        num_warps=4,
    )
