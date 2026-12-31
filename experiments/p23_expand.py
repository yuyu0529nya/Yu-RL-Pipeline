"""Small-M BF16 LoRA-B expansion. K is frozen, so only Q and V are updated."""

import torch
import triton
import triton.language as tl


@triton.jit
def _qv(X, Q, V, Y, Mapping, M: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    tile = tl.program_id(0)
    rows = tl.arange(0, BM)
    cols = tl.arange(0, BN)
    k = tl.arange(0, 16)
    live = tl.load(Mapping + rows, rows < M, other=-1) == 0
    # The key projection occupies the 512 columns between Q and V.
    if tile < 3584 // BN:
        start = tile * BN
        w = Q + start * 8
        a = X
        y = Y + start
    else:
        start = tile * BN - 3584
        w = V + start * 8
        a = X + 2 * M * 8
        y = Y + 4096 + start
    inputs = tl.load(
        a + rows[:, None] * 8 + k[None, :],
        mask=(rows[:, None] < M) & (k[None, :] < 8),
        other=0.0,
    ).to(tl.bfloat16)
    weights = tl.load(
        w + k[:, None] + cols[None, :] * 8, mask=k[:, None] < 8, other=0.0
    )
    # Match Punica: round the MMA result to BF16 before adding the base output.
    delta = tl.dot(inputs, weights, out_dtype=tl.float32).to(tl.bfloat16)
    output = y + rows[:, None] * 4608 + cols[None, :]
    current = tl.load(output, mask=live[:, None], other=0.0)
    tl.store(output, current + delta, mask=live[:, None])


def expand(x, weights, y, mapping, bn=64):
    m = x.size(1)
    _qv[(4096 // bn,)](
        x, weights[0], weights[2], y, mapping, m, 16 if m <= 16 else 32, bn, num_warps=2
    )


def enable():
    from vllm.lora.punica_wrapper import punica_gpu

    original = punica_gpu.lora_expand

    def route(
        x,
        weights,
        y,
        mapping,
        indices,
        counts,
        starts,
        ids,
        no_lora,
        offset_start=0,
        add_inputs=False,
    ):
        m = x.size(1)
        if (
            0 < m <= 32
            and x.shape == (3, m, 8)
            and y.shape == (m, 4608)
            and x.dtype == torch.float32
            and y.dtype == torch.bfloat16
            and y.is_contiguous()
            and x.is_contiguous()
            and len(weights) == 3
            and offset_start == 0
            and add_inputs
            and mapping.numel() == m
            and mapping.is_contiguous()
            and all(
                w.dtype == torch.bfloat16
                and w.is_contiguous()
                and w.shape[0] == 1
                and w.shape[-2:] == (d, 8)
                and w.numel() == d * 8
                for w, d in zip(weights, (3584, 512, 512))
            )
        ):
            if not no_lora.item():
                expand(x, weights, y, mapping)
            return
        return original(
            x,
            weights,
            y,
            mapping,
            indices,
            counts,
            starts,
            ids,
            no_lora,
            offset_start=offset_start,
            add_inputs=add_inputs,
        )

    punica_gpu.lora_expand = route
